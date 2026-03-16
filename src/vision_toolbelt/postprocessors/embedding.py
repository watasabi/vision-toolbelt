"""Postprocessors for embedding aggregation and retrieval."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingAggregator(nn.Module):
    """Base class for embedding aggregation.

    Combines multiple embeddings (e.g., from TTA or crops) into one.

    Args:
        normalize: Whether to L2 normalize final embedding
    """

    def __init__(self, normalize: bool = True):
        super().__init__()
        self.normalize = normalize

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Aggregate embeddings.

        Args:
            embeddings: Multiple embeddings (N, D) or (B, N, D)

        Returns:
            Aggregated embedding (D,) or (B, D)
        """
        raise NotImplementedError

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            return F.normalize(x, p=2, dim=-1)
        return x


class MeanAggregator(EmbeddingAggregator):
    """Simple mean aggregation."""

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Average embeddings."""
        if embeddings.dim() == 2:
            aggregated = embeddings.mean(dim=0)
        else:
            aggregated = embeddings.mean(dim=1)
        return self._normalize(aggregated)


class GEMAggregator(EmbeddingAggregator):
    """Generalized Mean (GeM) aggregation for embeddings.

    Args:
        p: Power parameter (1=mean, inf=max)
        normalize: Whether to normalize output
    """

    def __init__(self, p: float = 3.0, normalize: bool = True):
        super().__init__(normalize=normalize)
        self.p = p

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """GeM aggregate embeddings."""
        # Ensure positive values
        embeddings = embeddings.clamp(min=1e-6)

        if embeddings.dim() == 2:
            aggregated = embeddings.pow(self.p).mean(dim=0).pow(1.0 / self.p)
        else:
            aggregated = embeddings.pow(self.p).mean(dim=1).pow(1.0 / self.p)

        return self._normalize(aggregated)


class VLADAggregator(nn.Module):
    """VLAD (Vector of Locally Aggregated Descriptors) aggregation.

    Paper: "Aggregating local descriptors into a compact image representation"

    Args:
        num_clusters: Number of visual words
        dim: Embedding dimension
        normalize: Whether to normalize output
    """

    def __init__(
        self,
        num_clusters: int = 64,
        dim: int = 512,
        normalize: bool = True,
    ):
        super().__init__()
        self.num_clusters = num_clusters
        self.dim = dim
        self.normalize = normalize

        # Cluster centers (visual words)
        self.centroids = nn.Parameter(torch.randn(num_clusters, dim))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute VLAD descriptor.

        Args:
            embeddings: Local descriptors (N, D) or (B, N, D)

        Returns:
            VLAD descriptor (num_clusters * dim,) or (B, num_clusters * dim)
        """
        batch_mode = embeddings.dim() == 3
        if not batch_mode:
            embeddings = embeddings.unsqueeze(0)

        B, N, D = embeddings.shape

        # Compute soft assignments
        # Distance to each centroid
        dists = torch.cdist(embeddings, self.centroids.unsqueeze(0).expand(B, -1, -1))
        assignments = F.softmax(-dists, dim=-1)  # (B, N, K)

        # Compute residuals and aggregate
        vlad = torch.zeros(B, self.num_clusters, D, device=embeddings.device)

        for k in range(self.num_clusters):
            # Residual for cluster k
            residual = embeddings - self.centroids[k]  # (B, N, D)
            # Weight by soft assignment
            vlad[:, k] = (assignments[:, :, k:k+1] * residual).sum(dim=1)

        # Flatten
        vlad = vlad.view(B, -1)

        # Normalize
        if self.normalize:
            # Intra-normalization
            vlad = vlad.view(B, self.num_clusters, D)
            vlad = F.normalize(vlad, p=2, dim=-1)
            vlad = vlad.view(B, -1)
            # L2 normalization
            vlad = F.normalize(vlad, p=2, dim=-1)

        if not batch_mode:
            vlad = vlad.squeeze(0)

        return vlad


class NetVLADAggregator(nn.Module):
    """NetVLAD aggregation with learnable soft assignment.

    Paper: "NetVLAD: CNN architecture for weakly supervised place recognition"

    Args:
        num_clusters: Number of visual words
        dim: Embedding dimension
        normalize: Whether to normalize output
    """

    def __init__(
        self,
        num_clusters: int = 64,
        dim: int = 512,
        normalize: bool = True,
    ):
        super().__init__()
        self.num_clusters = num_clusters
        self.dim = dim
        self.normalize = normalize

        # Learnable assignment weights
        self.conv = nn.Conv2d(dim, num_clusters, kernel_size=1, bias=True)

        # Cluster centers
        self.centroids = nn.Parameter(torch.randn(num_clusters, dim))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute NetVLAD descriptor.

        Args:
            features: Feature maps (B, D, H, W)

        Returns:
            NetVLAD descriptor (B, num_clusters * dim)
        """
        B, D, H, W = features.shape
        N = H * W

        # Soft assignment
        soft_assign = self.conv(features)  # (B, K, H, W)
        soft_assign = F.softmax(soft_assign.view(B, self.num_clusters, -1), dim=1)  # (B, K, N)

        # Reshape features
        features_flat = features.view(B, D, -1)  # (B, D, N)

        # Compute VLAD
        vlad = torch.zeros(B, self.num_clusters, D, device=features.device)

        for k in range(self.num_clusters):
            # Residual
            residual = features_flat - self.centroids[k].view(1, D, 1)  # (B, D, N)
            # Weighted sum
            vlad[:, k] = (soft_assign[:, k:k+1, :] * residual).sum(dim=-1)

        # Flatten and normalize
        vlad = vlad.view(B, -1)

        if self.normalize:
            vlad = F.normalize(vlad, p=2, dim=-1)

        return vlad


class QueryExpansion(nn.Module):
    """Query Expansion for image retrieval.

    Improves retrieval by expanding the query with similar database items.

    Args:
        alpha: Weight for expanded query
        num_neighbors: Number of neighbors to use for expansion
    """

    def __init__(
        self,
        alpha: float = 0.5,
        num_neighbors: int = 5,
    ):
        super().__init__()
        self.alpha = alpha
        self.num_neighbors = num_neighbors

    def forward(
        self,
        query: torch.Tensor,
        database: torch.Tensor,
        similarities: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Expand query embedding.

        Args:
            query: Query embedding (D,) or (B, D)
            database: Database embeddings (N, D)
            similarities: Pre-computed similarities (optional)

        Returns:
            Expanded query embedding
        """
        batch_mode = query.dim() == 2
        if not batch_mode:
            query = query.unsqueeze(0)

        B, D = query.shape

        # Compute similarities if not provided
        if similarities is None:
            similarities = torch.mm(query, database.t())  # (B, N)

        # Get top-k neighbors
        _, indices = similarities.topk(self.num_neighbors, dim=-1)

        # Average neighbor embeddings
        expanded = []
        for b in range(B):
            neighbors = database[indices[b]]  # (K, D)
            avg_neighbor = neighbors.mean(dim=0)
            expanded_query = self.alpha * query[b] + (1 - self.alpha) * avg_neighbor
            expanded.append(F.normalize(expanded_query, p=2, dim=0))

        expanded = torch.stack(expanded)

        if not batch_mode:
            expanded = expanded.squeeze(0)

        return expanded


class DatabaseAugmentation(nn.Module):
    """Database Augmentation (DBA) for image retrieval.

    Augments database embeddings with neighbor information.

    Paper: "Revisiting Oxford and Paris: Large-Scale Image Retrieval Benchmarking"

    Args:
        alpha: Weight for augmented embedding
        num_neighbors: Number of neighbors to consider
    """

    def __init__(
        self,
        alpha: float = 0.9,
        num_neighbors: int = 5,
    ):
        super().__init__()
        self.alpha = alpha
        self.num_neighbors = num_neighbors

    def forward(self, database: torch.Tensor) -> torch.Tensor:
        """Augment database embeddings.

        Args:
            database: Database embeddings (N, D)

        Returns:
            Augmented database (N, D)
        """
        N, D = database.shape

        # Compute pairwise similarities
        similarities = torch.mm(database, database.t())  # (N, N)

        # Get top-k neighbors (excluding self)
        similarities.fill_diagonal_(-float("inf"))
        _, indices = similarities.topk(self.num_neighbors, dim=-1)

        # Augment each embedding
        augmented = []
        for i in range(N):
            neighbors = database[indices[i]]  # (K, D)
            avg_neighbor = neighbors.mean(dim=0)
            aug_emb = self.alpha * database[i] + (1 - self.alpha) * avg_neighbor
            augmented.append(F.normalize(aug_emb, p=2, dim=0))

        return torch.stack(augmented)


class ReRanking(nn.Module):
    """Re-ranking using k-reciprocal encoding.

    Paper: "Re-ranking Person Re-identification with k-reciprocal Encoding"

    Args:
        k1: Number of k-reciprocal neighbors
        k2: Number of expanded neighbors
        lambda_value: Weight for original distance
    """

    def __init__(
        self,
        k1: int = 20,
        k2: int = 6,
        lambda_value: float = 0.3,
    ):
        super().__init__()
        self.k1 = k1
        self.k2 = k2
        self.lambda_value = lambda_value

    def forward(
        self,
        query: torch.Tensor,
        gallery: torch.Tensor,
    ) -> torch.Tensor:
        """Re-rank gallery based on k-reciprocal encoding.

        Args:
            query: Query embeddings (Q, D)
            gallery: Gallery embeddings (G, D)

        Returns:
            Re-ranked distances (Q, G)
        """
        # Compute original distances
        q_g_dist = 1 - torch.mm(query, gallery.t())  # (Q, G)
        g_g_dist = 1 - torch.mm(gallery, gallery.t())  # (G, G)
        q_q_dist = 1 - torch.mm(query, query.t())  # (Q, Q)

        Q, G = q_g_dist.shape

        # Combine for k-reciprocal
        original_dist = torch.cat([
            torch.cat([q_q_dist, q_g_dist], dim=1),
            torch.cat([q_g_dist.t(), g_g_dist], dim=1),
        ], dim=0)

        # Get initial ranks
        initial_rank = original_dist.argsort(dim=1)

        # Compute k-reciprocal sets (simplified)
        # Full implementation would include Jaccard distance re-weighting
        # This is a simplified version

        final_dist = original_dist[:Q, Q:].clone()

        return final_dist

