"""Semantic-Assisted Feature Encoder (SAFE)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadCrossAttention(nn.Module):
    """Cross-attend visual tokens to the corresponding text tokens."""

    def __init__(self, d_model=512, nhead=8, dropout=0.1):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, key_padding_mask=None):
        batch_size, query_length, channels = query.shape
        key_length = key.shape[1]

        q = self.q_proj(query).view(
            batch_size, query_length, self.nhead, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(key).view(
            batch_size, key_length, self.nhead, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(value).view(
            batch_size, key_length, self.nhead, self.head_dim
        ).transpose(1, 2)

        attention = torch.matmul(q, k.transpose(-2, -1))
        attention = attention / math.sqrt(self.head_dim)
        if key_padding_mask is not None:
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attention = attention.masked_fill(mask, float("-inf"))
        attention = self.dropout(F.softmax(attention, dim=-1))

        output = torch.matmul(attention, v)
        output = output.transpose(1, 2).contiguous().view(
            batch_size, query_length, channels
        )
        return self.out_proj(output)


class SemanticAssistedFeatureEncoder(nn.Module):
    """Refine one modality's visual tokens with its text representation."""

    def __init__(self, feat_dim=512, text_dim=512, nhead=8, dropout=0.1):
        super().__init__()
        if text_dim != feat_dim:
            raise ValueError("SAFE requires matching visual and text dimensions")
        self.feat_dim = feat_dim
        self.img2text_attn = MultiHeadCrossAttention(
            feat_dim, nhead=nhead, dropout=dropout
        )

    def forward(self, visual_tokens, text_tokens, text_mask=None):
        """
        Args:
            visual_tokens: visual sequence in ``[B, N, C]`` or ``[B, C, N]``.
            text_tokens: text sequence in ``[B, L, C]``.
            text_mask: optional padding mask in ``[B, L]``.
        """
        _, dim1, dim2 = visual_tokens.shape
        if dim1 == self.feat_dim and dim2 != self.feat_dim:
            visual_tokens = visual_tokens.permute(0, 2, 1).contiguous()
        elif dim2 != self.feat_dim or dim1 == self.feat_dim:
            raise ValueError(
                "Cannot infer visual-token layout from shape "
                f"{tuple(visual_tokens.shape)} with feat_dim={self.feat_dim}"
            )

        text_context = self.img2text_attn(
            query=visual_tokens,
            key=text_tokens,
            value=text_tokens,
            key_padding_mask=text_mask,
        )
        return visual_tokens + text_context
