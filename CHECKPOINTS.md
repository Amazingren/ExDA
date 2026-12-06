# Official ExDA Checkpoints

Download the release folder from [Google Drive](https://drive.google.com/drive/folders/1p_e1Jxj5DDCwhtUQPAjn7952F6Y6rxIS?usp=sharing).
`AllVal.zip` contains the official ICLR 2026 checkpoints for all four settings and all three model sizes.

## Verification

On 2026-12-06, every checkpoint below was checked with the public code in this repository:

- restricted `torch.load(..., weights_only=True)` deserialization;
- strict state-dict loading with no missing or unexpected keys;
- finite-output forward inference on a synthetic RGB input.

This compatibility check does not claim that every full benchmark was rerun. The reported benchmark numbers remain
those in the ICLR 2026 paper.

`AllVal.zip` SHA-256:

```text
a4f9463eeddabc9a494986d57b8c7a3fb123672b1697ba459d2ed26e4892c730  AllVal.zip
```

## Files inside `AllVal.zip`

Paths below are relative to `AllVal/ckpts/`.

| Setting | Size | Archive path | SHA-256 |
|:--|:--|:--|:--|
| 3-Degradation | Tiny | `iclr_3deg_gst_s2_tiny/best_psnr_ckpt.pth` | `fc2d068d83bc9135154dfaf5db5d2b46912a33390d8dae6db477c746d0c0423e` |
| 3-Degradation | Small | `iclr_3deg_gst_s2_small/best_psnr_ckpt.pth` | `3d984279e4cf5ebeafffc34cdf71a8ff75a119d2d152c345be5ab5d1d02a7835` |
| 3-Degradation | Base | `iclr_3deg_gst_s2_base/best_psnr_ckpt.pth` | `c1c43ef033f671d3db2ce55e0e79aa33499e921740d82f4755a59082f0724da7` |
| 5-Degradation | Tiny | `iclr_5deg_gst_s2_tiny/best_psnr_ckpt.pth` | `e4cabcd9866c852bcca4e91c1152d02b47ac1dde5a4b2c21d844999dc799c027` |
| 5-Degradation | Small | `iclr_5deg_gst_s2_small/best_psnr_ckpt.pth` | `b295e36e6046bd0b49209a6c604e953ac41ea0a87ca040e176745d4c39a2c915` |
| 5-Degradation | Base | `iclr_5deg_gst_s2_base/best_psnr_ckpt.pth` | `c40fabf3b3afb74b67e3cac6bc4d318d15026d00340bfb46257e3665734f2cc1` |
| CDD11 | Tiny | `cdd11_gst_s2_tiny/last.ckpt` | `153a9585b024b298b13b504575e196d62ccc92e72cc3b771c3927a922217c417` |
| CDD11 | Small | `cdd11_gst_s2_small/last.ckpt` | `378bf5df09e421e5ee823e86391501a54e472a3b4717dd754be84d97ddf3444a` |
| CDD11 | Base | `cdd11_gst_s2_base/last.ckpt` | `91c691ba794b1c66fee93075bef9cf296ae2a36e4eec35212f90859d0e791327` |
| WeatherBench | Tiny | `iclr_weatherbench_tiny/best_psnr_ckpt_tiny.pth` | `367f54083140515cd5ffe32615646617860aea51108325a74f6f593b7af1e309` |
| WeatherBench | Small | `iclr_weatherbench_small/best_psnr_ckpt.pth` | `5068ba5aca6e904210ff2322261ff43ef09896745c5eb695f62beea5d2100d10` |
| WeatherBench | Base | `iclr_weatherbench_base/best_psnr_ckpt.pth` | `bf715619452a59149820d86e3ece4d32af6bd2049e264243e95a93d3498b55f2` |

The three standalone `best_psnr_ckpt_{tiny,small,base}.pth` files in the Drive folder are byte-identical to the
WeatherBench files listed above.
