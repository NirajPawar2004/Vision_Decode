"""ResNet-18 Writer Embedding Neural Network with L2-normalized metric space and Cosine Head."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class WriterEmbeddingNet(nn.Module):
    """Transfer-learned ResNet-18 backbone producing 256-D L2-normalized writer embeddings."""

    def __init__(
        self,
        num_writers: int,
        embedding_dim: int = 256,
        *,
        pretrained_weights_path: Optional[Path] = None,
        cosine_scale: float = 16.0,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.cosine_scale = cosine_scale

        if pretrained_weights_path is not None and pretrained_weights_path.exists():
            backbone = resnet18(weights=None)
            state = torch.load(pretrained_weights_path, map_location="cpu", weights_only=True)
            backbone.load_state_dict(state)
        else:
            # In offline packaged mode weights_path is bundled; fallback to random init only if missing
            try:
                backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            except Exception:
                backbone = resnet18(weights=None)

        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.projection = nn.Sequential(
            nn.Linear(in_features, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(embedding_dim, embedding_dim),
        )

        # Learnable normalized class prototypes for Cosine Similarity classification
        self.prototypes = nn.Parameter(torch.randn(num_writers, embedding_dim))
        nn.init.xavier_uniform_(self.prototypes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized writer style embedding vectors (B, embedding_dim)."""
        feats = self.backbone(x)
        emb = self.projection(feats)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.encode(x)
        norm_protos = F.normalize(self.prototypes, p=2, dim=1)
        cosine_sim = torch.matmul(embeddings, norm_protos.t())
        logits = cosine_sim * self.cosine_scale
        return logits, embeddings


def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.25) -> torch.Tensor:
    """Compute semi-hard/hard triplet margin loss in cosine distance space within a mini-batch."""
    if embeddings.size(0) < 4 or torch.unique(labels).numel() < 2:
        return embeddings.new_tensor(0.0)

    # Cosine distance = 1 - cosine_similarity for L2-normalized vectors
    sim_matrix = torch.matmul(embeddings, embeddings.t())
    dist_matrix = torch.clamp(1.0 - sim_matrix, min=0.0, max=2.0)

    labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    same_mask = labels_eq.clone()
    same_mask.fill_diagonal_(False)
    diff_mask = ~labels_eq

    # Hardest positive for each anchor
    pos_dists = dist_matrix.masked_fill(~same_mask, -1.0)
    hardest_pos, has_pos = pos_dists.max(dim=1)

    # Hardest negative for each anchor
    neg_dists = dist_matrix.masked_fill(~diff_mask, 10.0)
    hardest_neg, _ = neg_dists.min(dim=1)

    valid = has_pos >= 0
    if not torch.any(valid):
        return embeddings.new_tensor(0.0)

    losses = F.relu(hardest_pos[valid] - hardest_neg[valid] + margin)
    return losses.mean()
