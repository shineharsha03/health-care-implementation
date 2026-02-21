# Health Care Implementation

PyTorch implementation of core transformer-style building blocks for healthcare-focused language modeling experiments.

## Included
- `health_care.py`
  - `RMSNorm`
  - `MedicalAttention` (scaled dot-product attention with optional mask)
  - `SwiGLU`
  - `TitanBlock` (pre-norm residual block)
  - `initialize_training()` using `AdamW`

## Quick Start
```python
import torch
from health_care import TitanBlock, initialize_training

model = TitanBlock(d_model=512, n_heads=8)
x = torch.randn(2, 128, 512)
y = model(x)
optimizer = initialize_training(model)
print(y.shape)
```