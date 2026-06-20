#!/usr/bin/env python3
"""
Multimodal Classifier: text + visual features → sparsity level.

Unlike the text-only classifier, this model takes BOTH the question text
embedding AND visual features from the VLM's vision encoder. This allows
the classifier to assess image complexity directly — complex images need
more tokens, simple images can be heavily pruned.

Architecture:
    Question → LLM Embed → Mean Pool ─┐
                                       ├─ Concat → MLP → 5-class logits
    Image → Vision Encoder → Pool ────┘

Training uses pre-filtered data with max_passing_level labels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from config import (
    NUM_SPARSITY_LEVELS, CLASSIFIER_HIDDEN_DIMS, CLASSIFIER_DROPOUT,
    QUESTION_POOLING, SPARSITY_RATIOS, RETAIN_TOKN_VALUES,
)


class MultimodalClassifier(nn.Module):
    """
    Multimodal sparsity classifier using text + vision features.

    Text path:  question → LLM embed → pool → text_feat (4096-dim)
    Vision path: image → vision encoder → pool → vis_feat (projected)
    Fusion:     concat(text_feat, vis_feat) → MLP → 5-class logits
    """

    def __init__(
        self,
        embed_tokens: nn.Embedding,
        vision_tower,
        embed_dim: int = 4096,
        vision_dim: int = 576,          # vision encoder output dim per token
        vision_proj_dim: int = 512,      # projected vision feature dim
        hidden_dims: Optional[list] = None,
        num_levels: int = NUM_SPARSITY_LEVELS,
        dropout: float = CLASSIFIER_DROPOUT,
        pooling: str = QUESTION_POOLING,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = CLASSIFIER_HIDDEN_DIMS

        # ── Text encoder ──
        self.embed_tokens = embed_tokens
        for p in self.embed_tokens.parameters():
            p.requires_grad = False
        self.pooling = pooling
        self.embed_dim = embed_dim

        # ── Vision encoder ──
        self.vision_tower = vision_tower
        for p in self.vision_tower.parameters():
            p.requires_grad = False

        # Vision feature projector: [B, N_vis, vision_dim] → [B, vision_proj_dim]
        self.vision_proj = nn.Sequential(
            nn.Linear(vision_dim, vision_proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Fusion MLP ──
        fusion_dim = embed_dim + vision_proj_dim
        layers = []
        in_dim = fusion_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, num_levels))
        self.mlp = nn.Sequential(*layers)

        self.num_levels = num_levels
        self.sparsity_ratios = SPARSITY_RATIOS
        self.retain_tokn_values = RETAIN_TOKN_VALUES
        self._init_weights()
        self._log_param_count()

    def _init_weights(self):
        for i, m in enumerate(self.mlp):
            if isinstance(m, nn.Linear):
                if i == 0:
                    nn.init.normal_(m.weight, std=0.01)
                else:
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.vision_proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _log_param_count(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[MultiModalClassifier] Trainable: {trainable:,} / Total: {total:,}")

    def embed_question(self, input_ids, attention_mask=None) -> torch.Tensor:
        """Embed question text → pooled vector."""
        with torch.no_grad():
            embeddings = self.embed_tokens(input_ids).float()
        if attention_mask is not None and self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).float()
            embeddings = embeddings * mask
            return embeddings.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        if self.pooling == "mean":
            return embeddings.mean(dim=1)
        elif self.pooling == "cls":
            return embeddings[:, 0, :]
        else:
            return embeddings[:, -1, :]

    def embed_vision(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """Encode image → pooled vision features."""
        with torch.no_grad():
            vis_features = self.vision_tower(image_tensor)  # [B, N_vis, D]
        # Mean pool over visual tokens
        vis_pooled = vis_features.mean(dim=1)  # [B, D]
        return self.vision_proj(vis_pooled.float())  # [B, vision_proj_dim]

    def forward(self, text_emb: torch.Tensor, vis_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse text and vision → predict sparsity level."""
        fused = torch.cat([text_emb, vis_emb], dim=-1)
        logits = self.mlp(fused)
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        probs = F.softmax(logits, dim=-1)
        if torch.isnan(probs).any():
            probs = torch.ones_like(probs) / self.num_levels
        return logits, probs

    def select_action(self, probs, deterministic=False):
        probs = torch.nan_to_num(probs, nan=1.0 / self.num_levels).clamp(min=0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        if deterministic:
            return probs.argmax(dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    def get_log_prob(self, probs, actions):
        if actions.dim() == 0:
            actions = actions.unsqueeze(0)
        selected = probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        lp = torch.log(selected + 1e-8)
        return lp.squeeze() if lp.numel() == 1 else lp

    def get_retain_tokn(self, level):
        return self.retain_tokn_values[level]

    def get_sparsity_ratio(self, level):
        return self.sparsity_ratios[level]
