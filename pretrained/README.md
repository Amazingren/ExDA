Put the released ExDA weights here. The default filenames below refer to
ExDA-Base; Tiny and Small files use `_tiny` and `_small` suffixes.

Download the official files from [Google Drive](https://drive.google.com/drive/folders/1p_e1Jxj5DDCwhtUQPAjn7952F6Y6rxIS?usp=sharing).
The exact source paths and SHA-256 checksums are listed in [`../CHECKPOINTS.md`](../CHECKPOINTS.md).

```
pretrained/
├── exda_3deg.pth
├── exda_5deg.pth
├── exda_cdd11.pth
├── exda_weatherbench.pth
├── exda_3deg_tiny.pth
├── exda_3deg_small.pth
├── exda_5deg_tiny.pth
├── exda_5deg_small.pth
├── exda_cdd11_tiny.pth
├── exda_cdd11_small.pth
├── exda_weatherbench_tiny.pth
└── exda_weatherbench_small.pth
```

Select non-Base weights with `--model_size tiny` or `--model_size small` when
running `test.py` or `tools/convert_ckpt.py`.
