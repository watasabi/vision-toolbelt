## Examples (no datasets)

This folder contains **minimal** runnable examples showing how to compose:

- **Backbones** from `vision_toolbelt.architectures.registry.BACKBONES`
- **Heads** from `vision_toolbelt.architectures.heads`
- A simple **custom architecture** extending `vision_toolbelt.architectures.base.BaseModel`
  and registering it into `vision_toolbelt.architectures.registry.MODELS`

All scripts use **random tensors** (no downloads, no datasets).

### Running

From the repo root:

```bash
uv run python examples/01_heads_classification.py
uv run python examples/02_heads_embedding.py
uv run python examples/03_custom_architecture_registry.py
```

