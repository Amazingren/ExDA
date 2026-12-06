"""Convert a Lightning training checkpoint into a compact weights-only file.

    python tools/convert_ckpt.py ckpts/exda_3deg/epoch=129.ckpt pretrained/exda_3deg.pth --config configs/3deg.yaml

The output is a plain ExDA state_dict (no `net.` prefix, no optimizer state), about
1/3 of the original size. With --config the weights are also checked by a strict load.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net import build_model  # noqa: E402
from utils.ckpt_utils import extract_state_dict, load_checkpoint_file  # noqa: E402
from utils.config_utils import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('src', help='Lightning checkpoint (.ckpt / .pth)')
    parser.add_argument('dst', help='Output weights file (.pth)')
    parser.add_argument('--config', default=None, help='Config used to verify the weights with a strict load')
    args = parser.parse_args()

    checkpoint = load_checkpoint_file(args.src)
    state_dict = extract_state_dict(checkpoint)

    if args.config is not None:
        model = build_model(load_config(args.config)['model'])
        model.load_state_dict(state_dict, strict=True)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Strict load OK ({n_params:.2f}M parameters)")

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(state_dict, args.dst)
    epoch = checkpoint.get('epoch') if isinstance(checkpoint, dict) else None
    print(f"Saved {len(state_dict)} tensors to {args.dst} "
          f"({os.path.getsize(args.dst) / 2 ** 20:.1f} MB, source epoch: {epoch})")


if __name__ == '__main__':
    main()
