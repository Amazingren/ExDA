# Official ExDA-Base Checkpoints

The initial checkpoint release is intentionally limited to the four ExDA-Base models
used in the main benchmark tables of the ICLR 2026 paper. Tiny and Small remain
reproducible from the public architecture presets and training configs, but their
pretrained weights are not included.

## Verification status

The current candidate checkpoints have passed:

- restricted `torch.load(..., weights_only=True)` deserialization;
- strict state-dict loading with no missing or unexpected keys;
- finite-output forward inference;
- source-epoch and historical training-log cross-checks.

Full benchmark reproduction is in progress. Download links and final compact-file
SHA-256 checksums will be published only after the reproduced metrics have been
compared against the paper.

| Setting | Model | First candidate epoch | Paper average PSNR / SSIM |
|:--|:--:|:--:|:--:|
| 3-Degradation | ExDA-Base (22.42M) | 129 | 32.96 / .921 |
| 5-Degradation | ExDA-Base (22.42M) | 149 | 30.83 / .919 |
| CDD11 | ExDA-Base (22.42M) | 179 | 29.97 / .891 |
| WeatherBench | ExDA-Base (22.42M) | 129 | 29.68 / .851 |

The listed epochs are candidates inferred from historical logs, not accepted release
weights yet. Selection is metric-based: each candidate must reproduce the complete
per-task row in the paper under the public evaluation protocol. Neither a `best`/`last`
filename nor proximity to the final training epoch is sufficient evidence on its own.
