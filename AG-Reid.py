import os
import re
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from scipy.io import loadmat

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


# =====================
# 0. 一些配置
# =====================

DATA_ROOT = r"C:\Users\Administrator\Downloads\AG-ReID.v1\AG-ReID"  # TODO: 改成你的路径
BATCH_SIZE = 32
NUM_WORKERS = 4
NUM_ATTRS = 88   # qut_attribute_v4_88_attributes.mat
NUM_EPOCHS = 50
LR = 3.5e-4
MARGIN = 0.3
LAMBDA_DISTILL = 0.5
LAMBDA_ATTR = 1.0


# =====================
# 1. 工具函数：从文件名解析 pid / camid
# =====================

_pid_cam_pattern = re.compile(
    r"^P(\d+)T(\d+)A(\d+)C(\d+)F(\d+)\.jpg$"
)


def parse_pid_cam(filename: str) -> Tuple[int, int]:
    """
    从形如 P0001T04041A0C0F31.jpg 的文件名里解析 pid 和 camid
    """
    name = os.path.basename(filename)
    m = _pid_cam_pattern.match(name)
    if m is None:
        raise ValueError(f"Unexpected filename format: {name}")

    pid = int(m.group(1))   # P0001 -> 1
    camid = int(m.group(4)) # C0/C3 -> 0/3
    return pid, camid


# =====================
# 2. 从 .mat 读取属性
# =====================

def load_attributes(mat_path: str) -> Dict[int, np.ndarray]:
    """
    读取 qut_attribute_v4_88_attributes.mat

    顶层:
        mat["qut_attribute"] -> struct, fields = ('train', 'test')

    每个 split (train/test) 里有很多字段:
        - 88 个属性字段: gendermale, genderfemale, ..., bagunknown
        - 1 个 'image_index' 字段: 表示行人 ID (PersonID)

    我们把每个 split 的属性拼成 (N_id, 88) 的矩阵，
    用 image_index 作为 key，构建:
        attr_dict[pid(int)] = (88,) numpy array
    """
    mat = loadmat(mat_path)
    if "qut_attribute" not in mat:
        raise KeyError(f"'qut_attribute' not found in {mat_path}, keys={list(mat.keys())}")

    q = mat["qut_attribute"]  # 一般是 shape (1,1) 的 struct
    top_fields = q.dtype.names
    print("qut_attribute fields:", top_fields)  # ('train', 'test')

    attr_dict: Dict[int, np.ndarray] = {}

    for split_name in top_fields:  # 遍历 'train' 和 'test'
        subset = q[split_name][0, 0]   # 取出这个 split 的 struct
        sub_fields = subset.dtype.names
        print(f"[{split_name}] fields:", sub_fields)

        if sub_fields is None:
            continue

        # 所有字段里，除了 image_index，其余都是属性
        attr_fields = [f for f in sub_fields if f.lower() != "image_index"]
        if "image_index" not in sub_fields:
            raise KeyError(f"'image_index' not found in split '{split_name}' fields={sub_fields}")

        # 取出 image_index，reshape 成 (N,)
        img_idx_arr = subset["image_index"]
        # 可能是 (1,1) 包了一层，再取 [0,0]
        if isinstance(img_idx_arr, np.ndarray) and img_idx_arr.dtype == "O":
            img_idx_arr = img_idx_arr[0, 0]
        img_idx = np.squeeze(img_idx_arr).astype(int)  # (N,)

        # 依次取每个属性字段，拼成 (N, num_attrs)
        attr_cols = []
        for f in attr_fields:
            arr = subset[f]
            if isinstance(arr, np.ndarray) and arr.dtype == "O":
                arr = arr[0, 0]
            arr = np.squeeze(arr).astype(np.float32)  # (N,)
            attr_cols.append(arr)

        # attrs: (N, num_attrs)
        attrs = np.stack(attr_cols, axis=1)
        print(f"Split '{split_name}': attrs shape = {attrs.shape}, unique image_index={np.unique(img_idx).shape[0]}")

        # 写入 attr_dict，key=pid (image_index)
        for pid_int, vec in zip(img_idx, attrs):
            pid_int = int(pid_int)
            attr_dict[pid_int] = vec.astype(np.float32)

    # 检查维度个数
    any_vec = next(iter(attr_dict.values()))
    print(f"Loaded {len(attr_dict)} identities' attributes, dim={any_vec.shape[0]}")

    return attr_dict




# =====================
# 3. Dataset 定义
# =====================

class AGReIDDataset(Dataset):
    """
    用于 train / query / gallery 的通用 Dataset
    attr_dict: dict[int pid] -> (num_attrs,) numpy array
    """
    def __init__(self, img_dir: str, attr_dict: Dict[int, np.ndarray],
                 transform=None, relabel: bool = False):
        self.img_dir = img_dir
        self.transform = transform
        self.attr_dict = attr_dict

        self.img_paths = []
        pids = []
        camids = []

        for fname in os.listdir(img_dir):
            if not fname.lower().endswith(".jpg"):
                continue
            pid, camid = parse_pid_cam(fname)  # 这里的 pid 就是文件名里的 P0001 -> 1
            self.img_paths.append(os.path.join(img_dir, fname))
            pids.append(pid)
            camids.append(camid)

        self.orig_pids = np.array(pids, dtype=np.int32)   # 保留原始 pid（用于查属性）
        self.camids = np.array(camids, dtype=np.int32)

        # 训练集通常要把 pid 从 0 开始重排，用于分类
        if relabel:
            unique_pids = np.unique(self.orig_pids)
            pid2label = {pid: i for i, pid in enumerate(unique_pids)}
            self.pids = np.array([pid2label[p] for p in self.orig_pids], dtype=np.int32)
            self.num_classes = len(unique_pids)
        else:
            # 测试/评估时一般保持原 pid
            self.pids = self.orig_pids.copy()
            self.num_classes = len(np.unique(self.pids))

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        pid_label = int(self.pids[idx])        # 训练用 label（可能已重排）
        pid_orig = int(self.orig_pids[idx])    # 原始身份 ID（== image_index）
        camid = int(self.camids[idx])

        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        # 从 attr_dict 里按 pid_orig 查属性
        if pid_orig in self.attr_dict:
            attrs = self.attr_dict[pid_orig]
        else:
            # 如果某个 pid 没有属性（极少数情况），用 0 向量
            attrs = np.zeros((NUM_ATTRS,), dtype=np.float32)
        attrs = torch.from_numpy(attrs)

        return img, pid_label, camid, attrs


# =====================
# 4. GeM 池化
# =====================

class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        # x: (B, C, H, W)
        x = x.clamp(min=self.eps).pow(self.p)
        x = F.avg_pool2d(x, kernel_size=(x.size(-2), x.size(-1)))
        x = x.pow(1.0 / self.p)
        return x.view(x.size(0), -1)  # (B, C)


# =====================
# 5. Backbone（ResNet-50，可换成 ViT）
# =====================

class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool
        )
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.out_channels = 2048  # ResNet-50 layer4 输出通道

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x  # (B, 2048, H, W)


# =====================
# 6. Stream 1：ReID Head（类似 BOT/SBS）
# =====================

class ReIDHead(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.pool = GeM()
        self.bnneck = nn.BatchNorm1d(in_dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(in_dim, num_classes, bias=False)

    def forward(self, feat_map):
        # feat_map: (B, C, H, W)
        global_feat = self.pool(feat_map)          # (B, C)
        bn_feat = self.bnneck(global_feat)         # (B, C)
        logits = self.classifier(bn_feat)          # (B, num_classes)
        return global_feat, bn_feat, logits


# =====================
# 7. Stream 2：ADH + AAM + 属性特征
# =====================

class ADH(nn.Module):
    def __init__(self, in_channels, num_attrs, K=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, num_attrs, kernel_size=1)
        self.K = K

    def delta(self, x):
        # 论文里的分段函数 δ(x)，这里给一个近似
        pos = self.K * (x + 1)
        neg = self.K * torch.exp(x)
        return torch.where(x > 0, pos, neg)

    def forward(self, feat_map):
        # feat_map: (B, C, H, W)
        x = self.conv1(feat_map)            # (B, C, H, W)
        raw_attr_maps = self.conv2(x)       # (B, M, H, W)
        aams = self.delta(raw_attr_maps)    # Attribute Attention Maps (B, M, H, W)
        return raw_attr_maps, aams


class ExplainableHead(nn.Module):
    def __init__(self, in_channels, num_attrs):
        super().__init__()
        self.adh = ADH(in_channels, num_attrs)
        self.pool_feat = GeM()   # 用于属性引导特征
        # 用 GAP 对 raw_attr_maps 做 global pooling，得到属性 logits
        self.pool_attr = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, feat_map):
        """
        返回:
          attr_logits: (B, M)       属性预测
          aams:        (B, M, H, W) 属性注意力图
          attr_vec:    (B, M, C)    属性引导特征（用于 metric distillation）
        """
        raw_attr_maps, aams = self.adh(feat_map)  # (B,M,H,W)

        B, M, H, W = aams.shape
        C = feat_map.size(1)

        # 属性 logits
        pooled = self.pool_attr(raw_attr_maps).view(B, M)   # (B, M)

        # 属性引导特征：F_i^k = F_i * A_i^k
        feat_map_exp = feat_map.unsqueeze(1)   # (B,1,C,H,W)
        aams_exp = aams.unsqueeze(2)           # (B,M,1,H,W)
        attr_feat_maps = feat_map_exp * aams_exp  # (B,M,C,H,W)
        attr_feat_maps_flat = attr_feat_maps.view(B * M, C, H, W)
        attr_vec_flat = self.pool_feat(attr_feat_maps_flat)  # (B*M, C)
        attr_vec = attr_vec_flat.view(B, M, C)               # (B,M,C)

        return pooled, aams, attr_vec


# =====================
# 8. Two-Stream 总模型
# =====================

class TwoStreamAGReID(nn.Module):
    def __init__(self, num_classes, num_attrs=NUM_ATTRS):
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=True)
        self.reid_head = ReIDHead(self.backbone.out_channels, num_classes)
        self.explain_head = ExplainableHead(self.backbone.out_channels, num_attrs)

    def forward(self, x):
        feat_map = self.backbone(x)
        global_feat, bn_feat, logits = self.reid_head(feat_map)
        attr_logits, aams, attr_vec = self.explain_head(feat_map)
        return {
            "feat_map": feat_map,        # (B,C,H,W)
            "global_feat": global_feat,  # (B,C)
            "bn_feat": bn_feat,          # (B,C)
            "logits": logits,            # (B,num_classes)
            "attr_logits": attr_logits,  # (B,M)
            "aams": aams,                # (B,M,H,W)
            "attr_vec": attr_vec         # (B,M,C)
        }


# =====================
# 9. Triplet Loss（batch-hard 简化版）
# =====================

class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, feats, labels):
        # feats: (B,C), labels: (B,)
        B = feats.size(0)
        # 计算 pairwise 距离
        dist = torch.cdist(feats, feats)  # (B,B)
        # 正样本 / 负样本 mask
        labels = labels.view(B, 1)
        mask_pos = labels.eq(labels.t())
        mask_neg = ~mask_pos

        # 对于每个样本 i， hardest positive: 最大的正样本距离
        dist_pos = dist * mask_pos.float()
        dist_pos[dist_pos == 0] = -1e9
        hardest_pos, _ = dist_pos.max(dim=1)

        # hardest negative: 最小的负样本距离
        dist_neg = dist.clone()
        dist_neg[~mask_neg] = 1e9
        hardest_neg, _ = dist_neg.min(dim=1)

        y = hardest_neg.new_ones(hardest_neg.size())
        loss = self.ranking_loss(hardest_neg, hardest_pos, y)
        return loss


# =====================
# 10. metric distillation loss
# =====================

def metric_distillation_loss(global_feat, attr_vec):
    """
    简化版：
      - global_feat: (B,C)
      - attr_vec:    (B,M,C)
    思路：对 batch 里的样本随机打乱成一一配对 (i, j)，
          让 sum_k d_attr^k(i,j) 逼近 d_global(i,j)
    """
    B, M, C = attr_vec.shape
    device = global_feat.device

    perm = torch.randperm(B, device=device)
    gf_i = global_feat
    gf_j = global_feat[perm]

    d_global = F.pairwise_distance(gf_i, gf_j, p=2)  # (B,)

    attr_i = attr_vec
    attr_j = attr_vec[perm]          # (B,M,C)

    attr_i_flat = attr_i.view(B*M, C)
    attr_j_flat = attr_j.view(B*M, C)
    d_attr_flat = F.pairwise_distance(attr_i_flat, attr_j_flat, p=2)  # (B*M,)
    d_attr = d_attr_flat.view(B, M).sum(dim=1)  # (B,)

    loss = torch.mean(torch.abs(d_attr - d_global))
    return loss


# =====================
# 11. 构建 dataloader
# =====================

def build_dataloaders():
    attr_dict = load_attributes(os.path.join(DATA_ROOT, "qut_attribute_v4_88_attributes.mat"))

    train_tf = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.Pad(10),
        transforms.RandomCrop((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std =[0.229,0.224,0.225])
    ])

    test_tf = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std =[0.229,0.224,0.225])
    ])

    train_dir = os.path.join(DATA_ROOT, "bounding_box_train")
    query_c0_dir = os.path.join(DATA_ROOT, "query_all_c0")
    query_c3_dir = os.path.join(DATA_ROOT, "query_all_c3")
    gallery_c0_dir = os.path.join(DATA_ROOT, "bounding_box_test_all_c0")
    gallery_c3_dir = os.path.join(DATA_ROOT, "bounding_box_test_all_c3")

    train_set = AGReIDDataset(train_dir, attr_dict, transform=train_tf, relabel=True)
    query_c0_set = AGReIDDataset(query_c0_dir, attr_dict, transform=test_tf, relabel=False)
    query_c3_set = AGReIDDataset(query_c3_dir, attr_dict, transform=test_tf, relabel=False)
    gallery_c0_set = AGReIDDataset(gallery_c0_dir, attr_dict, transform=test_tf, relabel=False)
    gallery_c3_set = AGReIDDataset(gallery_c3_dir, attr_dict, transform=test_tf, relabel=False)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS, drop_last=True)

    # 评估时你可以选择 (query_all_c0 vs bounding_box_test_all_c3) 或反过来
    query_loader = DataLoader(query_c0_set, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS)
    gallery_loader = DataLoader(gallery_c3_set, batch_size=BATCH_SIZE,
                                shuffle=False, num_workers=NUM_WORKERS)

    return train_loader, query_loader, gallery_loader, train_set.num_classes


# =====================
# 12. 训练 & 简单评估
# =====================

def extract_features(model, loader, device):
    model.eval()
    feats = []
    pids = []
    camids = []
    with torch.no_grad():
        for imgs, pid, camid, attrs in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            feat = out["global_feat"]   # 用 Stream1 的 embedding
            feats.append(feat.cpu())
            pids.append(pid)
            camids.append(camid)
    feats = torch.cat(feats, dim=0)
    pids = torch.cat(pids, dim=0)
    camids = torch.cat(camids, dim=0)
    return feats, pids, camids


def evaluate(feat_q, pid_q, cam_q, feat_g, pid_g, cam_g):
    """
    简易版 mAP / CMC 计算，你可以之后换成更标准的 Re-ID 评测代码。
    """
    feat_q = F.normalize(feat_q, p=2, dim=1)
    feat_g = F.normalize(feat_g, p=2, dim=1)

    distmat = torch.cdist(feat_q, feat_g)  # (num_q, num_g)
    distmat = distmat.numpy()
    pid_q = pid_q.numpy()
    cam_q = cam_q.numpy()
    pid_g = pid_g.numpy()
    cam_g = cam_g.numpy()

    num_q, num_g = distmat.shape
    indices = np.argsort(distmat, axis=1)  # 从小到大

    matches = (pid_g[indices] == pid_q[:, None])

    all_cmc = []
    all_AP = []
    num_valid_q = 0.

    for q_idx in range(num_q):
        q_pid = pid_q[q_idx]
        q_cam = cam_q[q_idx]

        order = indices[q_idx]
        remove = (pid_g[order] == q_pid) & (cam_g[order] == q_cam)
        keep = ~remove

        raw_cmc = matches[q_idx][keep]
        if not np.any(raw_cmc):
            continue

        cmc = raw_cmc.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc)

        # AP
        num_rel = raw_cmc.sum()
        tmp_cmc = raw_cmc.cumsum()
        precision = tmp_cmc / (np.arange(len(tmp_cmc)) + 1)
        AP = (precision * raw_cmc).sum() / num_rel
        all_AP.append(AP)
        num_valid_q += 1.

    assert num_valid_q > 0
    all_cmc = np.asarray(all_cmc).astype(np.float32)
    cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)

    return cmc, mAP


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, query_loader, gallery_loader, num_classes = build_dataloaders()

    model = TwoStreamAGReID(num_classes=num_classes, num_attrs=NUM_ATTRS).to(device)

    id_criterion = nn.CrossEntropyLoss()
    triplet_criterion = BatchHardTripletLoss(margin=MARGIN)
    attr_criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=5e-4)

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0

        for imgs, pid, camid, attrs in train_loader:
            imgs = imgs.to(device)
            pid = pid.to(device)
            attrs = attrs.to(device)

            out = model(imgs)
            global_feat = out["global_feat"]
            bn_feat = out["bn_feat"]
            logits = out["logits"]
            attr_logits = out["attr_logits"]
            attr_vec = out["attr_vec"]

            # Re-ID: ID loss + Triplet loss
            loss_id = id_criterion(logits, pid)
            loss_tri = triplet_criterion(global_feat, pid)

            # 属性预测 loss
            loss_attr = attr_criterion(attr_logits, attrs)

            # metric distillation
            loss_distill = metric_distillation_loss(global_feat, attr_vec)

            loss = loss_id + loss_tri + LAMBDA_ATTR * loss_attr + LAMBDA_DISTILL * loss_distill

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}]  Loss: {avg_loss:.4f}")

        # 每隔几轮做一次评估
        if (epoch + 1) % 5 == 0:
            feat_q, pid_q, cam_q = extract_features(model, query_loader, device)
            feat_g, pid_g, cam_g = extract_features(model, gallery_loader, device)
            cmc, mAP = evaluate(feat_q, pid_q, cam_q, feat_g, pid_g, cam_g)
            print(f"Eval@epoch {epoch+1}: mAP={mAP:.4f}, Rank-1={cmc[0]:.4f}, Rank-5={cmc[4]:.4f}, Rank-10={cmc[9]:.4f}")


if __name__ == "__main__":
    main()
