<a name="readme-top"></a>

<div align="center">
  <h1 align="center">vision-toolbelt</h1>
  <p align="center">
    Toolbox de Computer Vision com PyTorch + Lightning, focado em arquitetura modular
    (backbones/heads/models) e experimentos reprodutíveis.
    <br />
    <br />
    <img src="https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/Status-Development-yellow?style=for-the-badge" alt="Status">
  </p>
</div>


<details>
  <summary>📝 Tabela de Conteúdos</summary>
  <ol>
    <li><a href="#sobre">Sobre</a></li>
    <li><a href="#instalacao">Instalação</a></li>
    <li><a href="#quickstart">Quickstart</a></li>
    <li><a href="#api">API (biblioteca)</a></li>
    <li><a href="#examples">Examples (sem dataset)</a></li>
    <li><a href="#estrutura">Estrutura do pacote</a></li>
    <li><a href="#autor">Autor</a></li>
  </ol>
</details>

---



## 🧐 Sobre

- **Objetivo**: acelerar pesquisa e prototipagem em visão computacional com componentes reutilizáveis.
- **Stack**: `torch`, `lightning`, Hydra/OmegaConf (config-driven), `timm`/`torchvision` (model zoo).
- **Padrão central**: *Registry pattern* para instanciar backbones/heads/models por chave de string.
- **Tracking**: MLflow (experimentos/artefatos).

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

## ⚙️ Instalação

### Via Git (recomendado)

```bash
uv add git+https://github.com/watasabi/vision-toolbelt
```

### Dev (repo local)

```bash
uv sync
```

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

## 🚀 Quickstart

### 1) Backbone via registry

```python
from vision_toolbelt.architectures.registry import BACKBONES

backbone, num_features = BACKBONES.build("resnet18", pretrained=False)
```

### 2) Backbone + head (classificação)

```python
import torch
from vision_toolbelt.architectures.heads.classification import ClassificationHead
from vision_toolbelt.architectures.registry import BACKBONES

backbone, num_features = BACKBONES.build("resnet18", pretrained=False)
head = ClassificationHead(in_features=num_features, num_classes=10, pool_type="avg")

x = torch.randn(2, 3, 224, 224)
logits = head(backbone(x))
print(logits.shape)  # (2, 10)
```

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

## 📚 API (biblioteca)

### Registries

- `vision_toolbelt.architectures.registry.BACKBONES`: factories que retornam `(backbone, num_features)`
- `vision_toolbelt.architectures.registry.MODELS`: factories que retornam `nn.Module`

### Losses e miners

- Loss registry: `vision_toolbelt.losses.registry.LOSSES`
- Miners (metric learning): `vision_toolbelt.losses.metric_learning.MINERS`

### Heads (principais)

- Classificação: `ClassificationHead`, `ClassificationHeadWithBN`, `MultiLabelHead`
- Embeddings: `EmbeddingHead`, `EmbeddingHeadWithDropout`
- Pooling/retrieval: `GeMHead`, `MACHead`, `SPoCHead`, `RMACHead`, `AttentionPoolingHead`

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

## 🧪 Examples (sem dataset)

Os exemplos usam **tensores aleatórios** (sem downloads).

### Exemplos prontos para copiar

#### A) Classificação (backbone + head)

```bash
uv run python examples/01_heads_classification.py
```

#### B) Embeddings/retrieval (mesmo backbone, pooling diferente)

```bash
uv run python examples/02_heads_embedding.py
```

#### C) Arquitetura custom + registry (`MODELS`)

```bash
uv run python examples/03_custom_architecture_registry.py
```

```bash
uv run python examples/01_heads_classification.py
uv run python examples/02_heads_embedding.py
uv run python examples/03_custom_architecture_registry.py
```

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

## 🔧 Customização (pesquisa)

### 1) Trocar loss via registry

```python
from vision_toolbelt.losses import LOSSES

loss_fn = LOSSES.build("focal_loss", alpha=1.0, gamma=2.0, reduction="mean")
```

### 2) Registrar um loss custom

```python
import torch.nn as nn
from vision_toolbelt.losses import LOSSES

@LOSSES.register("my_loss")
class MyLoss(nn.Module):
    def forward(self, logits, targets):  # tipagem completa no seu código
        return (logits - targets).abs().mean()
```

### 3) Metric learning: usar miner

```python
from vision_toolbelt.losses.metric_learning import MINERS

miner = MINERS.build("batch_hard")
```

### 4) Callbacks (MLflow)

```python
from pytorch_lightning import Trainer
from lightning.pytorch.loggers import MLFlowLogger
from vision_toolbelt.callbacks import MLflowModelCheckpoint

logger = MLFlowLogger(experiment_name="vision-toolbelt")
ckpt = MLflowModelCheckpoint(monitor="val/loss", mode="min", save_top_k=1)

trainer = Trainer(logger=logger, callbacks=[ckpt])
```

### 5) Optimizers / schedulers (Hydra cfg → factory)

```python
from omegaconf import OmegaConf
from vision_toolbelt.optimizers import create_optimizer, create_scheduler

opt_cfg = OmegaConf.create({"name": "adamw", "lr": 3e-4, "weight_decay": 0.01})
sch_cfg = OmegaConf.create({"name": "cosine", "T_max": 10})

optimizer = create_optimizer(model.parameters(), opt_cfg)
scheduler = create_scheduler(optimizer, sch_cfg)
```

### 6) Criar uma layer/head customizável e usar na arquitetura

```python
import torch
import torch.nn as nn

class MyProjection(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)
```

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

## 📂 Estrutura do pacote

O pacote principal fica em `src/vision_toolbelt/`.

```text
src/vision_toolbelt/
├── architectures/           # backbones, heads, base models, registry
├── callbacks/               # callbacks (ex.: checkpoint -> MLflow)
├── data/                    # datasets, transforms, datamodules
├── losses/                  # losses + registries
├── metrics/                 # metrics
├── modules/                 # Lightning modules
├── postprocessors/
└── preprocessors/
```

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

## ✍️ Autor

- **Rodrigo Watanabe Pisaia**

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>