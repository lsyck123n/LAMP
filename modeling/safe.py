"""
适配RGB特征的Visual-Linguistic Verification模块
基于VLTVG论文实现，适配您的输入输出维度要求

输入:
- RGB_cash: [B, 512, 128]  # 视觉特征，feat_dim=512, patches=128
- RGB_t_feas: [B, 77, 512]  # 文本特征，77个token，每个512维
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)

class MLP(nn.Module):
    """简单的多层感知机"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.1):
        super().__init__()
        layers = []
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:  # 不在最后一层添加激活函数
                layers.append(QuickGELU())
                layers.append(nn.Dropout(dropout))
        
        self.layers = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.layers(x)


class MultiHeadCrossAttention(nn.Module):
    """多头交叉注意力机制"""
    def __init__(self, d_model=512, nhead=12, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        assert self.head_dim * nhead == d_model, "d_model must be divisible by nhead"
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key, value, key_padding_mask=None):
        """
        Args:
            query: [B, N, C] 视觉特征
            key: [B, L, C] 文本特征
            value: [B, L, C] 文本特征
            key_padding_mask: [B, L] 文本掩码
        """
        B, N, C = query.shape
        _, L, _ = key.shape
        
        # 线性投影
        q = self.q_proj(query).view(B, N, self.nhead, self.head_dim).transpose(1, 2)  # [B, nhead, N, head_dim]
        k = self.k_proj(key).view(B, L, self.nhead, self.head_dim).transpose(1, 2)    # [B, nhead, L, head_dim]
        v = self.v_proj(value).view(B, L, self.nhead, self.head_dim).transpose(1, 2)   # [B, nhead, L, head_dim]
        
        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, nhead, N, L]
        
        # 应用掩码
        if key_padding_mask is not None:
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
            attn_scores = attn_scores.masked_fill(mask, float('-inf'))
        
        # Softmax归一化
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 加权求和
        out = torch.matmul(attn_weights, v)  # [B, nhead, N, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, N, C)  # [B, N, C]
        
        # 输出投影
        out = self.out_proj(out)
        
        return out, attn_weights


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制（带相对位置编码）"""
    def __init__(self, d_model=512, nhead=8, dropout=0.1, rel_pos_bins=32):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.rel_pos_bins = rel_pos_bins
        
        assert self.head_dim * nhead == d_model, "d_model must be divisible by nhead"
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # 相对位置偏置
        if rel_pos_bins > 0:
            self.rel_pos_bias = nn.Parameter(torch.zeros(self.nhead, rel_pos_bins))
            nn.init.normal_(self.rel_pos_bias, std=0.01)
        
    def _get_rel_pos_idx(self, N):
        """计算相对位置索引"""
        idx = torch.arange(N).unsqueeze(0) - torch.arange(N).unsqueeze(1)  # [N, N]
        idx = idx.abs().clamp(max=self.rel_pos_bins - 1).long()
        return idx
    
    def forward(self, x, key_padding_mask=None):
        """
        Args:
            x: [B, N, C] 输入特征
            key_padding_mask: [B, N] 掩码
        """
        B, N, C = x.shape
        
        # 线性投影
        q = self.q_proj(x).view(B, N, self.nhead, self.head_dim).transpose(1, 2)  # [B, nhead, N, head_dim]
        k = self.k_proj(x).view(B, N, self.nhead, self.head_dim).transpose(1, 2)  # [B, nhead, N, head_dim]
        v = self.v_proj(x).view(B, N, self.nhead, self.head_dim).transpose(1, 2)  # [B, nhead, N, head_dim]
        
        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, nhead, N, N]
        
        # 添加相对位置偏置
        if self.rel_pos_bins > 0:
            rel_pos_idx = self._get_rel_pos_idx(N).to(x.device)  # [N, N]
            rel_pos_bias = self.rel_pos_bias[:, rel_pos_idx]  # [nhead, N, N]
            attn_scores = attn_scores + rel_pos_bias.unsqueeze(0)  # [B, nhead, N, N]
        
        # 应用掩码
        if key_padding_mask is not None:
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
            attn_scores = attn_scores.masked_fill(mask, float('-inf'))
        
        # Softmax归一化
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 加权求和
        out = torch.matmul(attn_weights, v)  # [B, nhead, N, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, N, C)  # [B, N, C]
        
        # 输出投影
        out = self.out_proj(out)
        
        return out, attn_weights


class SemanticAssistedFeatureEncoder(nn.Module):
    """
    Refine one modality's visual tokens with its text representation.

    The same encoder structure is instantiated independently for RGB, NIR, and
    TIR inputs. Module attributes in ``LAMP`` retain their historical names so
    existing state-dict checkpoint keys remain compatible.
    """
    
    def __init__(self, 
                 feat_dim=512,
                 text_dim=512,
                 nhead=8,
                 dropout=0.1,
                 rel_pos_bins=32,
                 init_alpha=1.0,
                 init_sigma=0.5,cfg=None):
        super().__init__()
        
        self.feat_dim = feat_dim
        self.text_dim = text_dim
        
        # Visual-linguistic verification module - 第一个cross-attention
        self.img2text_attn = MultiHeadCrossAttention(feat_dim, nhead, dropout)
        # Language-guided context encoder - 第二个cross-attention
        self.img2textcond_attn = MultiHeadCrossAttention(feat_dim, nhead, dropout)
        self.context_self_attn = MultiHeadSelfAttention(feat_dim, nhead, dropout, rel_pos_bins)
        
        # 投影层用于验证分数计算
        self.visual_proj = MLP(feat_dim, feat_dim, feat_dim, num_layers=1)
        self.semantic_proj = MLP(feat_dim, feat_dim, feat_dim, num_layers=1)
        
        # 归一化层
        self.norm1 = nn.LayerNorm(feat_dim)
        self.norm2 = nn.LayerNorm(feat_dim)
        self.norm3 = nn.LayerNorm(feat_dim)
         # 自适应缩放层
        # 可学习参数
        self.alpha = nn.Parameter(torch.tensor(init_alpha))
        self.sigma = nn.Parameter(torch.tensor(init_sigma))
        self.ff = nn.Sequential(nn.Linear(self.feat_dim, self.feat_dim*2),
                        QuickGELU(),
                        nn.Dropout(0.1),
                        nn.Linear(self.feat_dim*2, self.feat_dim))
        # CLS特征投影
        self.cls_proj = nn.Linear(feat_dim, feat_dim)

    def forward(self, RGB_global, RGB_cash, RGB_t_global, RGB_t_feas,
                text_mask=None):
        """
        前向传播
        
        Args:
            RGB_cash: [B, 512, 128] 视觉特征
            RGB_t_feas: [B, 77, 512] 文本特征
            text_mask: [B, 77] 文本掩码（可选）
        """
        # 自动检测 RGB_cash 的格式并转换
        _, dim1, dim2 = RGB_cash.shape
        
        # 判断格式：[B, feat_dim, patches] 还是 [B, patches, feat_dim]
        if dim1 == self.feat_dim and dim2 != self.feat_dim:
            # [B, feat_dim, patches] 格式，需要转换
            visual_feat = RGB_cash.permute(0, 2, 1).contiguous()  # [B, patches, feat_dim]
        elif dim2 == self.feat_dim and dim1 != self.feat_dim:
            # [B, patches, feat_dim] 格式，直接使用
            visual_feat = RGB_cash  # [B, patches, feat_dim]
        else:
            raise ValueError(f"无法确定 RGB_cash 的格式: {RGB_cash.shape}, feat_dim={self.feat_dim}")

        visual_norm = F.normalize(RGB_global, p=2, dim=-1)
        text_norm = F.normalize(RGB_t_global, p=2, dim=-1)
        similarity = torch.bmm(
        visual_norm.unsqueeze(1),  # [B, 1, 512]
        text_norm.unsqueeze(2)     # [B, 512, 1]
        ).squeeze()  # [B]
        text_info, _ = self.img2text_attn(
            query=visual_feat,      # [B, patches, feat_dim]
            key=RGB_t_feas,         # [B, 77, feat_dim]
            value=RGB_t_feas,       # [B, 77, feat_dim]
            key_padding_mask=text_mask
        )
        visual_feat = text_info + visual_feat
        additional_info = {'similarity': similarity}
        return visual_feat, additional_info
