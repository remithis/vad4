import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import numpy as np
import random
from functools import partial

from model import CLIPVAD
from ucf_test import test
from utils.dataset import UCFDataset
from utils.tools import get_prompt_text, get_batch_label
import ucf_option


class MPPLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_triplet = [5, 20]

    def forward(self, anchors, variances, select_normals, select_abnormals):
        losses_triplet = []

        def mahalanobis_distance(mu, x, var):
            return torch.sqrt(torch.sum((x - mu)**2 / var, dim=-1))
        
        for anchor, var, pos, neg, wt in zip(anchors, variances, select_normals, select_abnormals, self.w_triplet):
            triplet_loss = nn.TripletMarginWithDistanceLoss(margin=1, distance_function=partial(mahalanobis_distance, var=var))
            
            B, C, k = pos.shape
            pos = pos.permute(0, 2, 1).reshape(B*k, -1)
            neg = neg.permute(0, 2, 1).reshape(B*k, -1)
            loss_triplet = triplet_loss(anchor[None, ...].repeat(B*k, 1), pos, neg)
            losses_triplet.append(loss_triplet * wt)
        
        return sum(losses_triplet)
    
def CLASM(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = labels / torch.sum(labels, dim=1, keepdim=True)
    labels = labels.to(device)

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True, dim=0)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)

    milloss = -torch.mean(torch.sum(labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)
    return milloss

def CLAS2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = 1 - labels[:, 0].reshape(labels.shape[0])
    labels = labels.to(device)
    logits = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True)
        tmp = torch.mean(tmp).view(1)
        instance_logits = torch.cat([instance_logits, tmp], dim=0)

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss

def pos_neg_select(feats, distance, ratio_sample=0.2, ratio_batch=0.4):
    """
    SBS 逻辑
    feats: [B, C, T]
    distance: [B, T] (马氏距离)
    """
    bs, c, t = feats.shape
    n_nor = bs // 2  # 假设 Batch 前半部分是正常视频
    n_abn = bs - n_nor

    # 1. 计算选择数量
    select_num_sample = int(t * ratio_sample)        # SLS 每个视频选多少
    # select_num_batch = int(n_nor * t * ratio_batch)  # BLS 整个 Batch 选多少
    abn_total_fragments = n_abn * t
    select_num_batch = int(abn_total_fragments * ratio_batch)

    # 2. 分离正常和异常
    # 异常视频特征与距离
    abn_distance = distance[n_nor:]        # [B/2, T]
    abn_feats = feats[n_nor:].permute(0, 2, 1) # [B/2, T, C]
    
    # 正常视频特征与距离
    nor_distance = distance[:n_nor]        # [B/2, T]
    nor_feats = feats[:n_nor].permute(0, 2, 1) # [B/2, T, C]

    # 展平异常数据用于 BLS
    abn_distance_flatten = abn_distance.reshape(-1)
    abn_feats_flatten = abn_feats.reshape(-1, c)

    # -------- 步骤 A: 样本级选择 (SLS) --------
    mask_abnormal_sample = torch.zeros_like(abn_distance, dtype=torch.bool)
    topk_indices_sample = torch.topk(abn_distance, select_num_sample, dim=-1)[1]
    mask_abnormal_sample.scatter_(1, topk_indices_sample, True)

    # -------- 步骤 B: 批次级选择 (BLS) --------
    mask_abnormal_batch = torch.zeros_like(abn_distance_flatten, dtype=torch.bool)
    topk_indices_batch = torch.topk(abn_distance_flatten, select_num_batch, dim=-1)[1]
    mask_abnormal_batch.scatter_(0, topk_indices_batch, True)

    # -------- 步骤 C: SBS (并集) --------
    # 将 SLS 的 mask 展平并与 BLS 的 mask 取并集
    mask_select_abnormal = mask_abnormal_batch | mask_abnormal_sample.reshape(-1)
    select_abn_feats = abn_feats_flatten[mask_select_abnormal] # 选中的异常特征 [N, C]
    
    num_selected = select_abn_feats.shape[0]

    # -------- 步骤 D: 在正常视频中选取等量样本 --------
    # 计算每个正常视频平均分摊多少个样本
    k_nor = int(num_selected / n_nor) + 1
    topk_normal_indices = torch.topk(nor_distance, k_nor, dim=-1)[1]
    
    # 提取正常特征
    select_nor_feats = torch.gather(nor_feats, 1, topk_normal_indices[..., None].expand(-1, -1, c))
    select_nor_feats = select_nor_feats.permute(1, 0, 2).reshape(-1, c)
    select_nor_feats = select_nor_feats[:num_selected] # 截断，保证正负样本 1:1

    # 转换形状适配 MPPLoss: [1, C, num_selected] (MPPLoss 期望 B,C,K)
    # 因为这里已经打散了 batch 维度，我们把选出来的所有点看作一个大的伪 batch
    return select_nor_feats.T.unsqueeze(0), select_abn_feats.T.unsqueeze(0)


# new MPPLoss
def compute_mpp_loss(mpp_loss_module, model, xhs, distances):
    """
    负责调度 SBS 选择并调用 MPPLoss
    """
    s_normals, s_abnormals = [], []
    for feat, dist in zip(xhs, distances):
        # 使用你定义的 SBS 逻辑函数
        sn, sa = pos_neg_select(feat, dist, ratio_sample=0.2, ratio_batch=0.4)
        s_normals.append(sn)
        s_abnormals.append(sa)

    # 从 model 内部提取统计量
    anchors = [bn.running_mean for bn in model.normal_head.bns]
    variances = [bn.running_var for bn in model.normal_head.bns]
    
    return mpp_loss_module(anchors, variances, s_normals, s_abnormals)


def train(model, normal_loader, anomaly_loader, testloader, args, label_map, device):
    model.to(device)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    ap_best = 0
    epoch = 0

    if args.use_checkpoint == True:
        checkpoint = torch.load(args.checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        ap_best = checkpoint['ap']
        print("checkpoint info:")
        print("epoch:", epoch+1, " ap:", ap_best)

    mpp_loss_module = MPPLoss().to(device)

    for e in range(args.max_epoch):
        model.train()
        loss_total1 = 0
        loss_total2 = 0
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            step = 0
            normal_features, normal_label, normal_lengths = next(normal_iter)
            anomaly_features, anomaly_label, anomaly_lengths = next(anomaly_iter)

            visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            text_labels = list(normal_label) + list(anomaly_label)
            feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)
            text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            text_features, logits1, logits2,  xhs, distances = model(visual_features, None, prompt_text, feat_lengths) 
            #loss1
            loss1 = CLAS2(logits1, text_labels, feat_lengths, device) 
            loss_total1 += loss1.item()
            #loss2
            loss2 = CLASM(logits2, text_labels, feat_lengths, device)
            loss_total2 += loss2.item()
            #loss3
            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)
            loss3 = loss3 / 13 * 1e-1

            # 若要启用 MPP Loss，请取消下面两行的注释
            # loss_mpp = compute_mpp_loss(mpp_loss_module, model, xhs, distances)
            # loss = loss1 + loss2 + loss3 + (0.1 * loss_mpp)

            loss = loss1 + loss2 + loss3  # 当前状态未包含 loss_mpp

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += i * normal_loader.batch_size * 2
            if step % 1280 == 0 and step != 0:
                print('epoch: ', e+1, '| step: ', step, '| loss1: ', loss_total1 / (i+1), '| loss2: ', loss_total2 / (i+1), '| loss3: ', loss3.item())
                
                # --- 修改开始：自适应返回值解包 ---
                eval_res = test(model, testloader, args.visual_length, prompt_text, gt, gtsegments, gtlabels, device)
                
                # 判断 eval_res 是 tuple 还是单个 float
                if isinstance(eval_res, tuple) or isinstance(eval_res, list):
                    # 如果返回多个值，假设第一个是 AUC/AP 用于比较
                    AP = eval_res[0] 
                else:
                    # 如果返回单个值
                    AP = eval_res
                # --- 修改结束 ---

                if AP > ap_best:
                    ap_best = AP 
                    checkpoint = {
                        'epoch': e,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'ap': ap_best}
                    torch.save(checkpoint, args.checkpoint_path)
                
        scheduler.step()
        
        torch.save(model.state_dict(), 'model/model_cur.pth')
        checkpoint = torch.load(args.checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])

    checkpoint = torch.load(args.checkpoint_path)
    torch.save(checkpoint['model_state_dict'], args.model_path)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    #torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = ucf_option.parser.parse_args()
    setup_seed(args.seed)

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})

    normal_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    anomaly_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    test_dataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)

    train(model, normal_loader, anomaly_loader, test_loader, args, label_map, device)