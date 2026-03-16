"""Multi-task heads for simultaneous predictions."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskHead(nn.Module):
    """Multi-task head with multiple output branches.

    Useful for tasks like simultaneous classification and embedding,
    or predicting multiple attributes.

    Args:
        in_features: Input feature dimension
        task_configs: Dict mapping task name to output dimension
            e.g., {"classification": 1000, "embedding": 512, "age": 1}
        shared_hidden: Optional shared hidden layer size before task heads
        dropout: Dropout probability (default 0.0)
    """

    def __init__(
        self,
        in_features: int,
        task_configs: dict[str, int],
        shared_hidden: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.task_configs = task_configs
        self.task_names = list(task_configs.keys())

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Optional shared hidden layer
        if shared_hidden:
            self.shared = nn.Sequential(
                nn.Linear(in_features, shared_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            )
            head_input_dim = shared_hidden
        else:
            self.shared = nn.Identity()
            head_input_dim = in_features

        # Task-specific heads
        self.task_heads = nn.ModuleDict({
            name: nn.Linear(head_input_dim, out_dim)
            for name, out_dim in task_configs.items()
        })

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass returning outputs for each task.

        Args:
            x: Input features (B, C, H, W) or (B, C)

        Returns:
            Dict mapping task name to output tensor
        """
        # Handle 4D features
        if x.dim() == 4:
            x = self.pool(x)
            x = x.flatten(1)

        x = self.dropout(x)
        x = self.shared(x)

        # Get outputs for each task
        outputs = {
            name: head(x)
            for name, head in self.task_heads.items()
        }

        return outputs

    def forward_task(self, x: torch.Tensor, task: str) -> torch.Tensor:
        """Forward pass for a single task.

        Args:
            x: Input features
            task: Task name

        Returns:
            Output tensor for the specified task
        """
        if task not in self.task_heads:
            raise ValueError(f"Unknown task: {task}. Available: {self.task_names}")

        # Handle 4D features
        if x.dim() == 4:
            x = self.pool(x)
            x = x.flatten(1)

        x = self.dropout(x)
        x = self.shared(x)

        return self.task_heads[task](x)


class ClassificationEmbeddingHead(nn.Module):
    """Specialized multi-task head for classification + embedding.

    Common setup for metric learning where you want both a classification
    output (for training with cross-entropy) and an embedding output
    (for inference/retrieval).

    Args:
        in_features: Input feature dimension
        num_classes: Number of classes for classification
        embedding_size: Size of embedding output (default 512)
        dropout: Dropout probability (default 0.0)
        normalize_embedding: Whether to L2 normalize embeddings
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        embedding_size: int = 512,
        dropout: float = 0.0,
        normalize_embedding: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.embedding_size = embedding_size
        self.normalize_embedding = normalize_embedding

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Embedding branch
        self.embedding_fc = nn.Linear(in_features, embedding_size)
        self.embedding_bn = nn.BatchNorm1d(embedding_size)

        # Classification branch (from embedding)
        self.classifier = nn.Linear(embedding_size, num_classes)

    def forward(
        self, x: torch.Tensor, return_embedding: bool = True
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input features
            return_embedding: Whether to return embedding (default True)

        Returns:
            Dict with 'logits' and optionally 'embedding'
        """
        # Handle 4D features
        if x.dim() == 4:
            x = self.pool(x)
            x = x.flatten(1)

        x = self.dropout(x)

        # Embedding
        embedding = self.embedding_fc(x)
        embedding = self.embedding_bn(embedding)

        if self.normalize_embedding:
            embedding_normalized = F.normalize(embedding, p=2, dim=1)
        else:
            embedding_normalized = embedding

        # Classification from embedding
        logits = self.classifier(embedding)

        outputs = {"logits": logits}
        if return_embedding:
            outputs["embedding"] = embedding_normalized

        return outputs

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get only the embedding output."""
        # Handle 4D features
        if x.dim() == 4:
            x = self.pool(x)
            x = x.flatten(1)

        x = self.dropout(x)
        embedding = self.embedding_fc(x)
        embedding = self.embedding_bn(embedding)

        if self.normalize_embedding:
            embedding = F.normalize(embedding, p=2, dim=1)

        return embedding

    def get_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Get only the classification logits."""
        outputs = self.forward(x, return_embedding=False)
        return outputs["logits"]


class AttributeHead(nn.Module):
    """Head for predicting multiple attributes with different types.

    Supports different attribute types:
    - 'class': Multi-class classification (softmax)
    - 'binary': Binary classification (sigmoid)
    - 'regression': Continuous value (linear)

    Args:
        in_features: Input feature dimension
        attribute_configs: Dict mapping attribute name to (num_outputs, type)
            e.g., {"color": (10, "class"), "is_male": (1, "binary"), "age": (1, "regression")}
        dropout: Dropout probability (default 0.0)
    """

    def __init__(
        self,
        in_features: int,
        attribute_configs: dict[str, tuple[int, str]],
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.attribute_configs = attribute_configs
        self.attribute_names = list(attribute_configs.keys())

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # One head per attribute
        self.attribute_heads = nn.ModuleDict({
            name: nn.Linear(in_features, num_outputs)
            for name, (num_outputs, _) in attribute_configs.items()
        })

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass returning logits/values for each attribute.

        Returns:
            Dict mapping attribute name to output tensor (logits for class/binary)
        """
        # Handle 4D features
        if x.dim() == 4:
            x = self.pool(x)
            x = x.flatten(1)

        x = self.dropout(x)

        outputs = {
            name: self.attribute_heads[name](x)
            for name in self.attribute_names
        }

        return outputs

    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict with appropriate activation for each attribute type."""
        logits = self.forward(x)

        predictions = {}
        for name, output in logits.items():
            _, attr_type = self.attribute_configs[name]

            if attr_type == "class":
                predictions[name] = torch.argmax(output, dim=1)
            elif attr_type == "binary":
                predictions[name] = (torch.sigmoid(output) > 0.5).float()
            else:  # regression
                predictions[name] = output

        return predictions

