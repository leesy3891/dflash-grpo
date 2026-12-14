"""CPU correctness tests explicitly use Torch GDN, independent of installed CUDA extensions."""
import inspect
import pytest
import torch

@pytest.fixture(autouse=True)
def cpu_gdn_backend(monkeypatch):
    if torch.cuda.is_available():
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
    for module in (modeling_qwen3_5, modeling_qwen3_5_moe):
        for name in ('causal_conv1d_fn', 'causal_conv1d_update',
                     'torch_chunk_gated_delta_rule', 'torch_recurrent_gated_delta_rule'):
            monkeypatch.setattr(module, name, inspect.unwrap(getattr(module, name)))


# The repository root (dflash/, train/) and train/ (its scripts) are importable from every test.
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / "train"):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
