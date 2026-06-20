"""
Question-to-Sparsity Classifier for QA-SparseVLM.

A lightweight MLP (~1M parameters) that maps a question text embedding to
a categorical distribution over K discrete sparsity levels. The classifier
uses the frozen LLM's embedding layer to tokenize and embed the question,
then pools the embeddings and feeds them through a small MLP.

Architecture:
    Question text -> LLM Embedding Layer -> Token embeddings
    -> Mean Pooling -> MLP(2048 -> 1024 -> 512 -> K) -> Softmax -> Sparsity distribution
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from config import (
    NUM_SPARSITY_LEVELS,
    CLASSIFIER_HIDDEN_DIMS,
    CLASSIFIER_DROPOUT,
    QUESTION_POOLING,
    SPARSITY_RATIOS,
    RETAIN_TOKN_VALUES,
)


class QuestionToSparsityClassifier(nn.Module):
    """
    Lightweight classifier that predicts sparsity level from question text.

    Uses a frozen embedding layer (shared with the VLM's LLM) followed by
    pooling and a small MLP to produce a distribution over K sparsity levels.

    Args:
        embed_tokens: The frozen embedding layer from the LLM (nn.Embedding).
        embed_dim: Dimension of the token embeddings (e.g., 4096 for Vicuna-7B).
        hidden_dims: List of hidden layer sizes for the MLP.
        num_levels: Number of discrete sparsity levels (K).
        dropout: Dropout probability applied between MLP layers.
        pooling: Pooling method for question tokens ("mean" | "cls" | "last").
    """

    def __init__(
        self,
        embed_tokens: nn.Embedding,
        embed_dim: int = 4096,
        hidden_dims: Optional[list] = None,
        num_levels: int = NUM_SPARSITY_LEVELS,
        dropout: float = CLASSIFIER_DROPOUT,
        pooling: str = QUESTION_POOLING,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = CLASSIFIER_HIDDEN_DIMS

        # Frozen embedding layer (shared with VLM, not trained)
        self.embed_tokens = embed_tokens
        for param in self.embed_tokens.parameters():
            param.requires_grad = False

        self.embed_dim = embed_dim
        self.num_levels = num_levels
        self.pooling = pooling

        # Build MLP layers
        # Simple architecture: Linear -> GELU -> Dropout -> Linear -> GELU -> Dropout -> Linear
        # Avoids LayerNorm which has numerical issues with VLM's float16 embeddings
        layers = []
        in_dim = embed_dim
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim

        # Output layer: projects to K sparsity levels
        layers.append(nn.Linear(in_dim, num_levels))

        self.mlp = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

        # Store sparsity mapping for reference
        self.sparsity_ratios = SPARSITY_RATIOS
        self.retain_tokn_values = RETAIN_TOKN_VALUES

        # Count parameters
        self._log_param_count()

    def _init_weights(self):
        """Initialize MLP weights with proper scaling.

        First linear layer (4096-dim input) uses smaller init to prevent
        saturation. Other layers use standard Xavier uniform.
        """
        linear_layers = [m for m in self.mlp if isinstance(m, nn.Linear)]
        for i, module in enumerate(linear_layers):
            if i == 0:
                # First layer: small init for 4096-dim input
                nn.init.normal_(module.weight, std=0.01)
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _log_param_count(self):
        """Log the number of trainable parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[Classifier] Trainable params: {trainable:,} / Total: {total:,}")

    def _pool_embeddings(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Pool token embeddings into a single vector per question.

        Args:
            token_embeddings: (B, L, D) tensor of token embeddings.

        Returns:
            (B, D) pooled representation.
        """
        if self.pooling == "mean":
            return token_embeddings.mean(dim=1)
        elif self.pooling == "cls":
            return token_embeddings[:, 0, :]
        elif self.pooling == "last":
            return token_embeddings[:, -1, :]
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")

    def embed_question(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Embed question tokens and pool into a single vector.

        Args:
            input_ids: (B, L) tokenized question input IDs.
            attention_mask: (B, L) attention mask (1 for real tokens, 0 for pad).

        Returns:
            (B, D) pooled question embedding in float32.
        """
        with torch.no_grad():
            embeddings = self.embed_tokens(input_ids).float()  # (B, L, D), force float32

        if attention_mask is not None and self.pooling == "mean":
            # Masked mean: only average over real tokens
            mask = attention_mask.unsqueeze(-1).float()  # (B, L, 1)
            embeddings = embeddings * mask
            pooled = embeddings.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return pooled

        return self._pool_embeddings(embeddings)

    def forward(self, question_embedding: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: compute sparsity distribution from question embedding.

        Args:
            question_embedding: (B, D) pooled question representation.

        Returns:
            logits: (B, K) raw logits (clamped for stability).
            probs: (B, K) softmax probabilities over K sparsity levels.
        """
        logits = self.mlp(question_embedding)  # (B, K)
        # Clamp logits to prevent softmax overflow
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        probs = F.softmax(logits, dim=-1)
        # Safety: if any NaN, use uniform distribution
        if torch.isnan(probs).any():
            probs = torch.ones_like(probs) / self.num_levels
        return logits, probs

    def forward_from_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass from tokenized question IDs.

        Args:
            input_ids: (B, L) tokenized question.
            attention_mask: (B, L) attention mask.

        Returns:
            logits: (B, K) raw logits.
            probs: (B, K) softmax probabilities.
            embeddings: (B, D) pooled question embeddings (for inspection).
        """
        embeddings = self.embed_question(input_ids, attention_mask)
        logits, probs = self.forward(embeddings)
        return logits, probs, embeddings

    def select_action(self, probs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """
        Select a sparsity level from the distribution.

        Args:
            probs: (B, K) probability distribution over sparsity levels.
            deterministic: If True, use argmax; if False, sample from distribution.

        Returns:
            (B,) tensor of selected sparsity level indices.
        """
        # Safety: ensure valid probs
        probs = torch.nan_to_num(probs, nan=1.0 / self.num_levels)
        probs = probs.clamp(min=0.0)
        sums = probs.sum(dim=-1, keepdim=True)
        probs = probs / sums.clamp(min=1e-8)

        if deterministic:
            return probs.argmax(dim=-1)
        else:
            return torch.multinomial(probs, num_samples=1).squeeze(-1)

    def get_log_prob(self, probs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Get log-probability of selected actions for policy gradient.

        Args:
            probs: (B, K) probability distribution.
            actions: (B,) selected action indices (or scalar for single sample).

        Returns:
            Scalar tensor with log probability of the selected action.
            (Returns (B,) tensor if batch has multiple samples.)
        """
        # Ensure actions is at least 1D
        if actions.dim() == 0:
            actions = actions.unsqueeze(0)
        selected_probs = probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        log_prob = torch.log(selected_probs + 1e-8)
        # Return scalar for single sample, vector for batch
        if log_prob.numel() == 1:
            return log_prob.squeeze()
        return log_prob

    def get_retain_tokn(self, level: int) -> int:
        """
        Get the RETAIN_TOKN value for a given sparsity level.

        Args:
            level: Integer in [0, K-1] indexing the sparsity level.

        Returns:
            RETAIN_TOKN value for the SparseVLM environment variable.
        """
        return self.retain_tokn_values[level]

    def get_sparsity_ratio(self, level: int) -> float:
        """
        Get the sparsity ratio for a given level.

        Args:
            level: Integer in [0, K-1].

        Returns:
            Sparsity ratio (fraction of tokens pruned).
        """
        return self.sparsity_ratios[level]
