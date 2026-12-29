"""Generate matched C99 and NPU projection weights with Soma's normal PyTorch."""
import argparse
from pathlib import Path

import numpy as np
import torch

from export_soma_c import export_soma_core_to_c, _quantize_rows_int8
from model.model_soma_core import SomaCore, SomaCoreConfig


def export(directory, width, checkpoint=None):
    torch.manual_seed(42)
    model = SomaCore(SomaCoreConfig(width=width)).eval()
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    directory.mkdir(parents=True, exist_ok=True)
    export_soma_core_to_c(model, directory / 'core.h', quantize_int8=True)
    # Start the RKNN compiler from exactly the same row-quantized C weights.
    for i, layer in enumerate(model.layers):
        q, scale = _quantize_rows_int8(layer.current.weight)
        weight = np.asarray(q, np.float32).reshape(width, width)
        weight *= np.asarray(scale, np.float32)[:, None]
        np.save(directory / f'current{i}.npy', weight)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('width', type=int, choices=[64, 128, 256, 512])
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    export(args.directory, args.width, args.checkpoint)
