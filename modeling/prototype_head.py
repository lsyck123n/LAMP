import torch
import torch.nn as nn
import torch.nn.functional as F

class ContrastivePrototypeHead(nn.Module):
    """
    改进版基于对比学习的原型头（InfoNCE 风格）
    - 修复了零向量归一化/索引问题
    - 支持可选的负样本队列
    - 原型在更新后做 L2 归一化
    """
    def __init__(self, num_classes, feat_dim, temperature=0.05, momentum=0.8, queue_size=4096):
        super().__init__()
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)
        self.temperature = float(temperature)
        self.momentum = float(momentum)

        # 原型（float），初始为 0（首次出现时会被赋值）
        self.register_buffer('prototypes', torch.zeros(self.num_classes, self.feat_dim))
        # 用 float 计数，便于做加权平均（可选）
        self.register_buffer('proto_counts', torch.zeros(self.num_classes, dtype=torch.float))

        # 可选队列（作为额外 negatives）
        self.queue_size = int(queue_size)
        if self.queue_size > 0:
            self.register_buffer('feature_queue', torch.zeros(self.queue_size, self.feat_dim))
            self.register_buffer('label_queue', torch.zeros(self.queue_size, dtype=torch.long))
            self.register_buffer('queue_ptr', torch.tensor(0, dtype=torch.long))
        else:
            # 占位避免 AttributeError
            self.feature_queue = None
            self.label_queue = None
            self.queue_ptr = None

    @torch.no_grad()
    def _enqueue_dequeue(self, features, labels):
        """简单循环队列入队（features: [N, D]）"""
        if self.queue_size <= 0:
            return
        b = features.shape[0]
        ptr = int(self.queue_ptr.item())
        space = self.queue_size
        # 如果 batch 大于队列，保留最新 queue_size 的
        if b >= space:
            self.feature_queue.copy_(features[-space:])
            self.label_queue.copy_(labels[-space:])
            ptr = 0
        else:
            end = ptr + b
            if end <= space:
                self.feature_queue[ptr:end].copy_(features)
                self.label_queue[ptr:end].copy_(labels)
                ptr = end % space
            else:
                # wrap-around
                first_len = space - ptr
                self.feature_queue[ptr:].copy_(features[:first_len])
                self.label_queue[ptr:].copy_(labels[:first_len])
                rest = b - first_len
                self.feature_queue[:rest].copy_(features[first_len:])
                self.label_queue[:rest].copy_(labels[first_len:])
                ptr = rest
        self.queue_ptr.fill_(ptr)

    @torch.no_grad()
    def update_prototypes(self, features, labels):
        """
        动量更新原型（支持批内多个样本/类）
        features: 未归一化或已归一化都可以（内部会归一化使用均值）
        labels: long tensor
        """
        if features.numel() == 0:
            return
        features = F.normalize(features, dim=1)  # [B, D]

        unique_labels = torch.unique(labels)
        for lab in unique_labels:
            lab_item = int(lab.item())
            if lab_item < 0 or lab_item >= self.num_classes:
                continue
            mask = (labels == lab)
            n = int(mask.sum().item())
            if n == 0:
                continue
            class_feat = features[mask]  # [n, D]
            current_mean = class_feat.mean(dim=0)  # [D]

            if self.proto_counts[lab_item] == 0:
                # 首次出现：直接赋值（然后归一化）
                self.prototypes[lab_item].copy_(current_mean)
            else:
                # EMA 更新
                updated = self.momentum * self.prototypes[lab_item] + (1.0 - self.momentum) * current_mean
                self.prototypes[lab_item].copy_(updated)
            # 更新计数（用于统计/可选的基于计数的策略）
            self.proto_counts[lab_item] += float(n)

            # 归一化该原型行（防止后续 NaN）
            p = self.prototypes[lab_item]
            norm = p.norm(p=2).clamp_min(1e-8)
            self.prototypes[lab_item].div_(norm)

        # 可选：把本批特征加入队列（作为 negatives）
        if self.queue_size > 0:
            self._enqueue_dequeue(features.detach(), labels.detach())

    def forward(self, features, labels=None, use_queue=True):
        """
        features: [B, D]
        labels: [B] 或 None
        use_queue: 是否在 logits 中包含队列 negatives（默认 True）
        返回:
          - if labels provided: (loss, logits)
          - else: (None, logits)
        logits shape: [B, C + queue_len_if_used]
        """
        features_norm = F.normalize(features, dim=1)  # [B, D]

        # 防止 prototypes 全零导致归一化 NaN：在归一化时加小 eps
        # 但我们在 update_prototypes 中已归一化已出现类的原型；这里全体加 eps 保底
        prototypes_safe = self.prototypes + 1e-8
        prototypes_norm = F.normalize(prototypes_safe, dim=1)  # [C, D]

        # logits against prototypes: [B, C]
        logits_proto = torch.matmul(features_norm, prototypes_norm.t()) / (self.temperature)

        if use_queue and self.queue_size > 0 and self.feature_queue is not None:
            # 使用队列 negatives（注意：队列中的特征应该也被归一化）
            q_feats = F.normalize(self.feature_queue, dim=1)  # [Q, D]
            logits_queue = torch.matmul(features_norm, q_feats.t()) / (self.temperature)  # [B, Q]
            # 合并 logits：原型在前，队列在后
            logits = torch.cat([logits_proto, logits_queue], dim=1)
        else:
            logits = logits_proto

        if labels is None:
            return None, logits

        # labels 仍然指向 prototypes 前 C 列
        # 如果使用 queue，则 labels 在 logits 中的 index 不会更改（仍为 0..C-1）
        loss = F.cross_entropy(logits, labels)

        if self.training:
            # 使用原始 features（非归一化也可以），注意 detach 避免反向传入更新
            self.update_prototypes(features.detach(), labels.detach())

        return loss, logits
