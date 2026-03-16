"""Retrieval and embedding metrics using TorchMetrics."""

import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics.retrieval import (
    RetrievalMRR,
    RetrievalMAP,
    RetrievalPrecision,
    RetrievalRecall,
    RetrievalNormalizedDCG,
    RetrievalHitRate,
)


def get_retrieval_metrics(
    prefix: str = "",
    top_k: int | None = None,
) -> MetricCollection:
    """Get standard retrieval metrics collection.

    Args:
        prefix: Prefix for metric names (e.g., 'val/')
        top_k: Optional k for top-k metrics

    Returns:
        MetricCollection with retrieval metrics
    """
    metrics = {
        "mrr": RetrievalMRR(),
        "map": RetrievalMAP(),
        "ndcg": RetrievalNormalizedDCG(),
    }

    if top_k is not None:
        metrics[f"precision@{top_k}"] = RetrievalPrecision(top_k=top_k)
        metrics[f"recall@{top_k}"] = RetrievalRecall(top_k=top_k)
        metrics[f"hit_rate@{top_k}"] = RetrievalHitRate(top_k=top_k)

    return MetricCollection(metrics, prefix=prefix)


class RecallAtK(Metric):
    """Recall@K metric for image retrieval.

    Computes the percentage of queries where at least one
    relevant item is retrieved in the top-K results.

    Args:
        k: Number of top results to consider
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, k: int = 1):
        super().__init__()
        self.k = k

        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        query_embeddings: torch.Tensor,
        gallery_embeddings: torch.Tensor,
        query_labels: torch.Tensor,
        gallery_labels: torch.Tensor,
    ) -> None:
        """Update metric with embeddings and labels.

        Args:
            query_embeddings: Query embeddings (Q, D)
            gallery_embeddings: Gallery embeddings (G, D)
            query_labels: Query labels (Q,)
            gallery_labels: Gallery labels (G,)
        """
        # Compute similarities
        similarities = torch.mm(query_embeddings, gallery_embeddings.t())

        # Get top-k indices
        _, top_k_indices = similarities.topk(self.k, dim=1)

        # Check if any of top-k has same label
        for i in range(len(query_labels)):
            query_label = query_labels[i]
            retrieved_labels = gallery_labels[top_k_indices[i]]
            if (retrieved_labels == query_label).any():
                self.correct += 1
            self.total += 1

    def compute(self) -> torch.Tensor:
        """Compute Recall@K."""
        return self.correct.float() / (self.total + 1e-8)


class MeanAveragePrecision(Metric):
    """Mean Average Precision for retrieval.

    Computes mAP across all queries.

    Args:
        max_k: Maximum k to consider (None for all)
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = True

    def __init__(self, max_k: int | None = None):
        super().__init__()
        self.max_k = max_k

        self.add_state("ap_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_queries", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        query_embeddings: torch.Tensor,
        gallery_embeddings: torch.Tensor,
        query_labels: torch.Tensor,
        gallery_labels: torch.Tensor,
    ) -> None:
        """Update with embeddings and labels."""
        # Compute similarities
        similarities = torch.mm(query_embeddings, gallery_embeddings.t())

        # Sort by similarity
        sorted_indices = similarities.argsort(dim=1, descending=True)

        for i in range(len(query_labels)):
            query_label = query_labels[i]
            sorted_labels = gallery_labels[sorted_indices[i]]

            # Relevance mask
            relevant = (sorted_labels == query_label).float()

            if self.max_k is not None:
                relevant = relevant[: self.max_k]

            # Compute AP
            if relevant.sum() == 0:
                continue

            # Precision at each position
            cumsum = relevant.cumsum(dim=0)
            positions = torch.arange(1, len(relevant) + 1, device=relevant.device).float()
            precisions = cumsum / positions

            # AP = sum(precision * relevance) / num_relevant
            ap = (precisions * relevant).sum() / relevant.sum()

            self.ap_sum += ap
            self.num_queries += 1

    def compute(self) -> torch.Tensor:
        """Compute mAP."""
        return self.ap_sum / (self.num_queries + 1e-8)


class NormalizedMutualInformation(Metric):
    """Normalized Mutual Information for clustering evaluation.

    Measures the agreement between predicted clusters and ground truth.

    Args:
        num_classes: Number of ground truth classes
        num_clusters: Number of predicted clusters
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = True

    def __init__(self, num_classes: int, num_clusters: int):
        super().__init__()
        self.num_classes = num_classes
        self.num_clusters = num_clusters

        self.add_state(
            "contingency",
            default=torch.zeros(num_classes, num_clusters),
            dist_reduce_fx="sum",
        )
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update contingency matrix.

        Args:
            preds: Predicted cluster assignments (N,)
            target: Ground truth class labels (N,)
        """
        for p, t in zip(preds, target):
            self.contingency[t, p] += 1
            self.total += 1

    def compute(self) -> torch.Tensor:
        """Compute NMI."""
        if self.total == 0:
            return torch.tensor(0.0)

        # Marginals
        row_sum = self.contingency.sum(dim=1)
        col_sum = self.contingency.sum(dim=0)
        n = self.total.float()

        # Entropy of labels
        h_labels = self._entropy(row_sum, n)
        # Entropy of clusters
        h_clusters = self._entropy(col_sum, n)

        # Mutual information
        mi = torch.tensor(0.0, device=self.contingency.device)
        for i in range(self.num_classes):
            for j in range(self.num_clusters):
                if self.contingency[i, j] > 0:
                    mi += (
                        self.contingency[i, j]
                        / n
                        * torch.log(
                            n * self.contingency[i, j] / (row_sum[i] * col_sum[j] + 1e-8)
                        )
                    )

        # Normalized MI
        if h_labels + h_clusters == 0:
            return torch.tensor(0.0)

        return 2 * mi / (h_labels + h_clusters)

    def _entropy(self, counts: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        """Compute entropy from counts."""
        probs = counts / n
        probs = probs[probs > 0]
        return -(probs * torch.log(probs)).sum()


class FMeasure(Metric):
    """F-Measure for clustering evaluation.

    Args:
        num_classes: Number of ground truth classes
        num_clusters: Number of predicted clusters
        beta: F-beta parameter (default 1 for F1)
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = True

    def __init__(self, num_classes: int, num_clusters: int, beta: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.num_clusters = num_clusters
        self.beta = beta

        self.add_state(
            "contingency",
            default=torch.zeros(num_classes, num_clusters),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update contingency matrix."""
        for p, t in zip(preds, target):
            self.contingency[t, p] += 1

    def compute(self) -> torch.Tensor:
        """Compute F-measure."""
        n = self.contingency.sum()
        if n == 0:
            return torch.tensor(0.0)

        row_sum = self.contingency.sum(dim=1)
        col_sum = self.contingency.sum(dim=0)

        f_scores = []
        for i in range(self.num_classes):
            if row_sum[i] == 0:
                continue

            max_f = torch.tensor(0.0, device=self.contingency.device)
            for j in range(self.num_clusters):
                if col_sum[j] == 0:
                    continue

                precision = self.contingency[i, j] / col_sum[j]
                recall = self.contingency[i, j] / row_sum[i]

                if precision + recall > 0:
                    f = (
                        (1 + self.beta**2)
                        * precision
                        * recall
                        / (self.beta**2 * precision + recall)
                    )
                    max_f = max(max_f, f)

            f_scores.append(max_f * row_sum[i] / n)

        if not f_scores:
            return torch.tensor(0.0)

        return sum(f_scores)


class RankingMetrics(Metric):
    """Comprehensive ranking metrics for retrieval.

    Computes multiple ranking metrics in one pass.

    Args:
        ks: List of k values for Recall@K and Precision@K
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = True

    def __init__(self, ks: list[int] = [1, 5, 10]):
        super().__init__()
        self.ks = ks
        self.max_k = max(ks)

        # States for each metric
        for k in ks:
            self.add_state(f"recall_{k}", default=torch.tensor(0.0), dist_reduce_fx="sum")
            self.add_state(f"precision_{k}", default=torch.tensor(0.0), dist_reduce_fx="sum")

        self.add_state("mrr", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("map", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_queries", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        similarities: torch.Tensor,
        query_labels: torch.Tensor,
        gallery_labels: torch.Tensor,
    ) -> None:
        """Update with similarity matrix and labels.

        Args:
            similarities: Similarity matrix (Q, G)
            query_labels: Query labels (Q,)
            gallery_labels: Gallery labels (G,)
        """
        # Sort by similarity
        sorted_indices = similarities.argsort(dim=1, descending=True)

        for i in range(len(query_labels)):
            query_label = query_labels[i]
            sorted_labels = gallery_labels[sorted_indices[i]]
            relevant = (sorted_labels == query_label).float()

            num_relevant = relevant.sum()
            if num_relevant == 0:
                continue

            self.num_queries += 1

            # Recall@K and Precision@K
            for k in self.ks:
                retrieved_relevant = relevant[:k].sum()
                recall_k = retrieved_relevant / num_relevant
                precision_k = retrieved_relevant / k

                getattr(self, f"recall_{k}").add_(recall_k)
                getattr(self, f"precision_{k}").add_(precision_k)

            # MRR (reciprocal rank of first relevant item)
            first_relevant = (relevant == 1).nonzero()
            if len(first_relevant) > 0:
                rank = first_relevant[0].item() + 1
                self.mrr += 1.0 / rank

            # MAP
            cumsum = relevant.cumsum(dim=0)
            positions = torch.arange(1, len(relevant) + 1, device=relevant.device).float()
            precisions = cumsum / positions
            ap = (precisions * relevant).sum() / num_relevant
            self.map += ap

    def compute(self) -> dict[str, torch.Tensor]:
        """Compute all ranking metrics."""
        n = self.num_queries.float() + 1e-8

        results = {
            "mrr": self.mrr / n,
            "map": self.map / n,
        }

        for k in self.ks:
            results[f"recall@{k}"] = getattr(self, f"recall_{k}") / n
            results[f"precision@{k}"] = getattr(self, f"precision_{k}") / n

        return results

