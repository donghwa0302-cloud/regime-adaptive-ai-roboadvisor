"""Verify the frozen Transformer architecture on synthetic input without weights."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.transformer_model import RegimeAdaptiveTransformer

def main():
    config = json.loads((ROOT / "final_research_config.json").read_text(encoding="utf-8"))["transformer"]
    torch.manual_seed(config["random_seed"])
    model = RegimeAdaptiveTransformer(**config["model_kwargs"]).cpu().float().eval()
    inputs = torch.randn(2, config["lookback_days"], config["model_kwargs"]["input_dim"])
    with torch.inference_mode():
        output = model(inputs)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == config["trainable_parameters"] == 72577
    assert tuple(output.shape) == (2, 1)
    assert output.dtype == torch.float32 and torch.isfinite(output).all()
    print(json.dumps({
        "status": "PASS",
        "torch": torch.__version__,
        "input_shape": list(inputs.shape),
        "output_shape": list(output.shape),
        "trainable_parameters": count,
        "dtype": str(output.dtype),
        "device": str(output.device),
        "nan": torch.isnan(output).sum().item(),
        "inf": torch.isinf(output).sum().item(),
        "weights_loaded": False,
    }))

if __name__ == "__main__":
    main()
