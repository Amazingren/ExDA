"""Evaluate ExDA (PSNR / SSIM on full RGB images).

    python test.py --config configs/3deg.yaml --ckpt pretrained/exda_3deg.pth
    python test.py --config configs/cdd11.yaml --ckpt pretrained/exda_cdd11.pth --save_images

The setting (3deg / 5deg / cdd11 / weatherbench) is read from `test.setting` in the config.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from net import build_model
from utils.ckpt_utils import load_weights
from utils.config_utils import load_config
from utils.dataset_utils import (CDD11Dataset, DenoiseTestDataset, PairedTestDataset, WEATHER_TYPES,
                                 WeatherBenchTestDataset)
from utils.image_utils import save_image_tensor
from utils.val_utils import AverageMeter, compute_psnr_ssim


@torch.no_grad()
def evaluate(model, dataset, device, save_dir=None):
    loader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)
    psnr_m, ssim_m = AverageMeter(), AverageMeter()
    for names, degrad, clean in tqdm(loader, leave=False):
        degrad, clean = degrad.to(device), clean.to(device)
        restored = model(degrad)

        psnr, ssim, n = compute_psnr_ssim(restored, clean)
        psnr_m.update(psnr, n)
        ssim_m.update(ssim, n)

        if save_dir is not None:
            name = os.path.splitext(os.path.basename(names[0][0]))[0]
            save_image_tensor(restored, os.path.join(save_dir, f"{name}.png"))
    return {'psnr': psnr_m.avg, 'ssim': ssim_m.avg}


def build_tasks(test_cfg):
    """Return [(task name, dataset factory, noise sigma or None)] in evaluation order."""
    setting = test_cfg['setting']

    def denoise(sigma):
        return (f'BSD68_s{sigma}', lambda: DenoiseTestDataset(test_cfg['denoise_dir']), sigma)

    def paired(name, key, task):
        return (name, lambda: PairedTestDataset(test_cfg[key], task), None)

    # Denoising runs first so that the synthetic noise matches the numbers in the paper.
    if setting == '3deg':
        return [denoise(15), denoise(25), denoise(50),
                paired('Rain100L', 'derain_dir', 'derain'),
                paired('SOTS', 'dehaze_dir', 'dehaze')]
    if setting == '5deg':
        return [denoise(25),
                paired('Rain100L', 'derain_dir', 'derain'),
                paired('SOTS', 'dehaze_dir', 'dehaze'),
                paired('GoPro', 'deblur_dir', 'deblur'),
                paired('LOLv1', 'enhance_dir', 'enhance')]
    if setting == 'cdd11':
        return [(subset, lambda s=subset: CDD11Dataset(test_cfg['cdd11_dir'], split='test', subset=s), None)
                for subset in CDD11Dataset.SUBSETS]
    if setting == 'weatherbench':
        return [(weather, lambda w=weather: WeatherBenchTestDataset(test_cfg['weatherbench_dir'], w), None)
                for weather in WEATHER_TYPES]
    raise ValueError(f"Unknown test setting: {setting}")


# Column order used in the paper tables.
TABLE_ORDER = {
    '3deg': ['SOTS', 'Rain100L', 'BSD68_s15', 'BSD68_s25', 'BSD68_s50'],
    '5deg': ['SOTS', 'Rain100L', 'BSD68_s25', 'GoPro', 'LOLv1'],
    'cdd11': list(CDD11Dataset.SUBSETS),
    'weatherbench': ['haze', 'rain', 'snow'],
}


def main():
    parser = argparse.ArgumentParser(description="Evaluate ExDA")
    parser.add_argument('--config', type=str, required=True, help='Path to a config in configs/')
    parser.add_argument('--ckpt', type=str, required=True, help='Checkpoint (.ckpt from training or released .pth)')
    parser.add_argument('--output_dir', type=str, default=None, help='Default: results/<experiment name>')
    parser.add_argument('--save_images', action='store_true', help='Save restored images to output_dir')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--model_size', choices=('tiny', 'small', 'base'), default=None,
                        help='Official model size preset (default: model section in config)')
    args = parser.parse_args()

    np.random.seed(0)
    torch.manual_seed(0)

    config = load_config(args.config)
    test_cfg = config['test']
    setting = test_cfg['setting']
    run_name = config['experiment']['name']
    if args.model_size not in (None, 'base'):
        run_name = f"{run_name}_{args.model_size}"
    output_dir = Path(args.output_dir or os.path.join('results', run_name))
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    model = build_model(config['model'], args.model_size)
    load_weights(model, args.ckpt, strict=True)
    model = model.to(device).eval()

    results = {}
    for name, make_dataset, sigma in build_tasks(test_cfg):
        dataset = make_dataset()
        if sigma is not None:
            dataset.set_sigma(sigma)
        save_dir = None
        if args.save_images:
            save_dir = output_dir / name
            save_dir.mkdir(parents=True, exist_ok=True)
        results[name] = evaluate(model, dataset, device, save_dir)
        print(f"{name:>14s} ({len(dataset):4d} images): PSNR {results[name]['psnr']:.2f}  "
              f"SSIM {results[name]['ssim']:.4f}")

    order = TABLE_ORDER[setting]
    results['average'] = {
        'psnr': float(np.mean([results[k]['psnr'] for k in order])),
        'ssim': float(np.mean([results[k]['ssim'] for k in order])),
    }

    print(f"\n[{setting}] {args.ckpt}")
    print(" | ".join(f"{k:>13s}" for k in order + ['average']))
    print(" | ".join(f"{results[k]['psnr']:6.2f} {results[k]['ssim']:.3f}" for k in order + ['average']))

    with open(output_dir / 'results.json', 'w') as f:
        json.dump({'setting': setting, 'ckpt': args.ckpt, 'results': results}, f, indent=2)
    print(f"Saved metrics to {output_dir / 'results.json'}")


if __name__ == '__main__':
    main()
