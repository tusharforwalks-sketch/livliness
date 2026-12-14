"""One-time conversion: official MiniFASNetV2 PyTorch weights -> ONNX, so the
running service only needs `onnxruntime` (no `torch` dependency at runtime).

Source model definition + weights:
    https://github.com/minivision-ai/Silent-Face-Anti-Spoofing (Apache-2.0)
    resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth

Kernel size (5, 5) and embedding_size=128 come from that repo's own loader
(`get_kernel(80, 80)` in src/utility.py, `MiniFASNetV2` default embedding
size in src/model_lib/MiniFASNet.py) -- they must match the checkpoint
exactly or `load_state_dict` will fail/silently mismatch shapes.

Usage:
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    python scripts/convert_minifasnet_to_onnx.py \
        models/pretrained_source/2.7_80x80_MiniFASNetV2.pth \
        models/minifasnet_v2_80x80.onnx
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "minifasnet_src"))
from MiniFASNet import MiniFASNetV2  # noqa: E402


def convert(pth_path: str, onnx_path: str) -> None:
    model = MiniFASNetV2(conv6_kernel=(5, 5))

    state_dict = torch.load(pth_path, map_location="cpu", weights_only=True)
    first_key = next(iter(state_dict))
    if first_key.startswith("module."):  # saved from a DataParallel-wrapped model
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()

    dummy = torch.randn(1, 3, 80, 80)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=11,
    )
    print(f"wrote {onnx_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"usage: python {sys.argv[0]} <input.pth> <output.onnx>")
        raise SystemExit(1)
    convert(sys.argv[1], sys.argv[2])
