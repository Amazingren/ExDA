# Official ExDA-Base Checkpoints

The initial checkpoint release is intentionally limited to the four ExDA-Base models
used in the main benchmark tables of the ICLR 2026 paper. Tiny and Small remain
reproducible from the public architecture presets and training configs, but their
pretrained weights are not included.

## Verification status

The paper-final checkpoints have passed:

- restricted `torch.load(..., weights_only=True)` deserialization;
- strict state-dict loading with no missing or unexpected keys;
- finite-output forward inference;
- source-epoch and historical training-log cross-checks.

Full benchmark reproduction is in progress. Download links and final compact-file
SHA-256 checksums will be published only after the reproduced metrics have been
compared against the paper.

| Setting | Model | Source epoch | Paper average PSNR / SSIM |
|:--|:--:|:--:|:--:|
| 3-Degradation | ExDA-Base (22.42M) | 129 | 32.96 / .921 |
| 5-Degradation | ExDA-Base (22.42M) | 149 | 30.83 / .919 |
| CDD11 | ExDA-Base (22.42M) | 179 | 29.97 / .891 |
| WeatherBench | ExDA-Base (22.42M) | 129 | 29.68 / .851 |

The epoch choices are deliberate. The paper tables use the final checkpoints above,
which are not always the files named `best_psnr_ckpt.pth` in the original training
directories because early validation hooks did not cover every reported task.
