"""Train ExDA.

    python train.py --config configs/3deg.yaml
    python train.py --config configs/3deg.yaml --resume ckpts/exda_3deg/last.ckpt
"""
import argparse
import os
from types import SimpleNamespace

import lightning.pytorch as pl
import torch.nn as nn
import torch.optim as optim
import yaml
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from torch.utils.data import DataLoader

from net import build_model
from utils.config_utils import load_config
from utils.dataset_utils import AllInOneTrainDataset, CDD11Dataset, WeatherBenchTrainDataset
from utils.loss_utils import FFTLoss
from utils.schedulers import LinearWarmupCosineAnnealingLR


class ExDAModel(pl.LightningModule):
    """Lightning wrapper. The network lives in `self.net`, so checkpoint keys are `net.*`."""

    def __init__(self, config, model_size=None):
        super().__init__()
        self.config = config
        self.net = build_model(config['model'], model_size)
        self.loss_fn = nn.L1Loss()
        self.aux_fn = FFTLoss(loss_weight=config['train']['fft_loss_weight'])

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        _, degrad_patch, clean_patch = batch
        restored = self.net(degrad_patch)

        l1_loss = self.loss_fn(restored, clean_patch)
        fft_loss = self.aux_fn(restored, clean_patch)
        loss = l1_loss + fft_loss

        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/l1_loss", l1_loss, on_step=True, on_epoch=True)
        self.log("train/fft_loss", fft_loss, on_step=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        cfg = self.config['train']
        optimizer = optim.AdamW(self.parameters(), lr=float(cfg['lr']))
        # Stepped once per epoch: 15 epochs linear warm-up followed by cosine annealing.
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer, warmup_epochs=cfg['warmup_epochs'],
                                                  max_epochs=cfg['epochs'])
        return [optimizer], [scheduler]


def build_train_set(cfg):
    dataset = cfg['dataset']
    if dataset == 'all_in_one':
        args = SimpleNamespace(
            de_type=cfg['de_types'],
            patch_size=cfg['patch_size'],
            data_file_dir=cfg['data_file_dir'],
            denoise_dir=cfg.get('denoise_dir'),
            derain_dir=cfg.get('derain_dir'),
            dehaze_dir=cfg.get('dehaze_dir'),
            gopro_dir=cfg.get('gopro_dir'),
            enhance_dir=cfg.get('enhance_dir'),
        )
        return AllInOneTrainDataset(args)
    if dataset == 'cdd11':
        return CDD11Dataset(cfg['cdd11_dir'], split='train', subset='all', patch_size=cfg['patch_size'])
    if dataset == 'weatherbench':
        return WeatherBenchTrainDataset(cfg['weatherbench_dir'], patch_size=cfg['patch_size'])
    raise ValueError(f"Unknown training dataset: {dataset}")


def main():
    parser = argparse.ArgumentParser(description="Train ExDA")
    parser.add_argument('--config', type=str, required=True, help='Path to a config in configs/')
    parser.add_argument('--resume', type=str, default=None, help='Lightning checkpoint to resume training from')
    parser.add_argument('--wandb', type=str, default=None, help='W&B project name (default: TensorBoard)')
    parser.add_argument('--model_size', choices=('tiny', 'small', 'base'), default=None,
                        help='Official model size preset (default: model section in config)')
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg, exp_cfg = config['train'], config['experiment']
    print(yaml.dump(config, default_flow_style=False, sort_keys=False))

    pl.seed_everything(exp_cfg.get('seed', 0), workers=True)

    run_name = exp_cfg['name']
    if args.model_size not in (None, 'base'):
        run_name = f"{run_name}_{args.model_size}"
    ckpt_dir = os.path.join(exp_cfg['ckpt_dir'], run_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    if args.wandb:
        logger = WandbLogger(project=args.wandb, name=run_name)
    else:
        logger = TensorBoardLogger(save_dir="logs/", name=run_name)

    model = ExDAModel(config, args.model_size)
    n_params = sum(p.numel() for p in model.net.parameters()) / 1e6
    print(f"ExDA parameters: {n_params:.2f}M")

    trainset = build_train_set(train_cfg)
    trainloader = DataLoader(trainset, batch_size=train_cfg['batch_size'], pin_memory=True, shuffle=True,
                             drop_last=True, num_workers=train_cfg['num_workers'])

    checkpoint_cb = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="{epoch:03d}",
        every_n_epochs=exp_cfg.get('save_every_n_epochs', 5),
        save_top_k=-1,
        save_last=True,
    )

    num_gpus = train_cfg.get('num_gpus', 1)
    trainer = pl.Trainer(
        max_epochs=train_cfg['epochs'],
        accelerator="gpu",
        devices=num_gpus,
        strategy="ddp_find_unused_parameters_true" if num_gpus > 1 else "auto",
        logger=logger,
        callbacks=[checkpoint_cb, LearningRateMonitor(logging_interval='epoch')],
    )
    trainer.fit(model=model, train_dataloaders=trainloader, ckpt_path=args.resume)


if __name__ == '__main__':
    main()
