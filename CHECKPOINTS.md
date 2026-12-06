# ExDA-Base checkpoints

The release contains the four ExDA-Base (22.42M) models used in the main benchmark tables of the ICLR 2026 paper.
Tiny and Small can be trained from the public presets (`--model_size tiny|small`); their weights are not released.

Each file is a plain `state_dict` exported with `tools/convert_ckpt.py`. It loads with `torch.load(..., weights_only=True)`
and `strict=True`. The results below were produced by

```bash
python test.py --config configs/<setting>.yaml --ckpt pretrained/exda_<setting>.pth
```

on one GH200 GPU (PyTorch 2.4). They are shown with the corresponding row of the paper.

| File | Setting | Epoch | SHA-256 |
|:--|:--|:--:|:--|
| [`exda_3deg.pth`](https://github.com/Amazingren/ExDA/releases/download/v1.0/exda_3deg.pth) | 3-Degradation | 130 | `117943f6888f80a7041e4ec7fc3776ec1b432a02d3a1d09a3e26fc8fe905c1da` |
| [`exda_5deg.pth`](https://github.com/Amazingren/ExDA/releases/download/v1.0/exda_5deg.pth) | 5-Degradation | 150 | `27b631a2c52a781926944ce92af99e84f4dafc02f9ca4d19f8c900a44a1b3526` |
| [`exda_cdd11.pth`](https://github.com/Amazingren/ExDA/releases/download/v1.0/exda_cdd11.pth) | CDD11 | 180 | `f3910c1c3a430fd9842697bd3450f9660d7196a73c2aafecf525a3533f90eaa5` |
| [`exda_weatherbench.pth`](https://github.com/Amazingren/ExDA/releases/download/v1.0/exda_weatherbench.pth) | WeatherBench | 130 | `f4a58b2dab54d29b5cc16d32d050055584fbd9c112dfcf346b630284753f12f3` |

## 3-Degradation (Table 1)

| | SOTS | Rain100L | BSD68 σ=15 | BSD68 σ=25 | BSD68 σ=50 | Average |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Released checkpoint | 31.59 / .982 | 39.13 / .985 | 34.22 / .937 | 31.56 / .894 | 28.31 / .808 | 32.96 / .921 |
| Paper | 31.58 / .982 | 39.13 / .985 | 34.22 / .937 | 31.56 / .895 | 28.32 / .808 | 32.96 / .921 |

## 5-Degradation (Table 2)

| | SOTS | Rain100L | BSD68 σ=25 | GoPro | LOLv1 | Average |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Released checkpoint | 31.14 / .981 | 39.23 / .985 | 31.52 / .893 | 29.06 / .878 | 23.19 / .859 | 30.83 / .919 |
| Paper | 31.14 / .981 | 39.23 / .985 | 31.52 / .893 | 29.06 / .878 | 23.19 / .859 | 30.83 / .919 |

## CDD11 (Table 3)

| | L | H | R | S | L+H | L+R | L+S | H+R | H+S | L+H+R | L+H+S | Average |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Released checkpoint | 27.60 / .837 | 34.44 / .991 | 35.33 / .973 | 36.85 / .980 | 26.95 / .834 | 26.81 / .816 | 26.73 / .809 | 31.17 / .968 | 31.40 / .972 | 26.12 / .807 | 26.32 / .807 | 29.98 / .890 |
| Paper | 27.60 / .837 | 34.44 / .991 | 35.33 / .973 | 36.85 / .981 | 26.95 / .834 | 26.80 / .817 | 26.73 / .809 | 31.17 / .968 | 31.40 / .972 | 25.59 / .801 | 25.86 / .799 | 29.97 / .891 |

## WeatherBench (Table 5)

| | Dehaze | Derain | Desnow | Average |
|:--|:-:|:-:|:-:|:-:|
| Released checkpoint | 23.74 / .739 | 35.86 / .946 | 29.42 / .868 | 29.68 / .851 |
| Paper | 23.74 / .739 | 35.86 / .946 | 29.42 / .868 | 29.68 / .851 |

## Notes

- **Denoising.** Gaussian noise is sampled at test time, so BSD68 results can differ from the paper by about 0.01 dB
  in PSNR and 0.001 in SSIM, depending on the noise realisation. The deterministic tasks reproduce the paper exactly.
- **CDD11.** Table 3 of the paper lists 25.59 / .801 (L+H+R) and 25.86 / .799 (L+H+S); the released checkpoint scores
  26.12 / .807 and 26.32 / .807 on these two categories. Its 11-category average, 29.98 / .890, agrees with the
  average reported in the paper (29.97 / .891). The other nine categories agree within ±0.01 dB / ±0.001.
- PSNR / SSIM are computed on full RGB images, as in the paper.
