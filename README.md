<div align="center">

<h1>ExDA</h1>

<h3><em>Rethinking Expressivity and Degradation-Awareness in Attention<br/>for All-in-One Blind Image Restoration</em></h3>

<p>
  <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/3cb18c3c31ff1b77b97f4512abd5e4a6-Paper-Conference.pdf">
    <img src="https://img.shields.io/badge/Paper-ICLR%202026-b31b1b.svg?style=flat-square" alt="Paper">
  </a>
  <a href="https://openreview.net/forum?id=IBzmQVia88">
    <img src="https://img.shields.io/badge/OpenReview-IBzmQVia88-4c8bf5.svg?style=flat-square" alt="OpenReview">
  </a>
  <a href="https://amazingren.github.io/ExDA/">
    <img src="https://img.shields.io/badge/Project-Page-brightgreen.svg?style=flat-square" alt="Project Page">
  </a>
  <img src="https://img.shields.io/badge/PyTorch-Lightning-792ee5.svg?style=flat-square&logo=pytorch-lightning&logoColor=white" alt="PyTorch Lightning">
  <img src="https://img.shields.io/badge/Task-All--in--One%20IR-00b4d8.svg?style=flat-square" alt="Task">
</p>

<p>
  <a href="https://amazingren.github.io/">Bin Ren</a><sup>1,2*</sup> &nbsp;·&nbsp;
  <a href="https://runyiyang.github.io/">Runyi Yang</a><sup>3*</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=l_5rfO4AAAAJ&hl=en">Qi Ma</a><sup>4,3</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=Ii1c51QAAAAJ&hl=en">Xu Zheng</a><sup>5,3</sup> &nbsp;·&nbsp;
  <a href="https://www.ece.pku.edu.cn/en/info/1103/1402.htm">Mengyuan Liu</a><sup>6,7†</sup><br/>
  <a href="https://scholar.google.com/citations?user=W43pvPkAAAAJ&hl=en">Danda Pani Paudel</a><sup>3</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=TwMib_QAAAAJ&hl=en">Luc Van Gool</a><sup>3</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=OM3sZEoAAAAJ&hl=en">Rita Cucchiara</a><sup>8</sup> &nbsp;·&nbsp;
  <a href="https://scholar.google.com/citations?user=stFCYOAAAAAJ&hl=en">Nicu Sebe</a><sup>2</sup>
</p>

<p>
  <sup>1</sup>MBZUAI &nbsp;
  <sup>2</sup>University of Trento &nbsp;
  <sup>3</sup>INSAIT, Sofia University "St. Kliment Ohridski" &nbsp;
  <sup>4</sup>ETH Zürich &nbsp;
  <sup>5</sup>HKUST (GZ)<br/>
  <sup>6</sup>State Key Laboratory of General Artificial Intelligence, Peking University, Shenzhen Graduate School<br/>
  <sup>7</sup>Guangdong Provincial Key Laboratory of Ultra High Definition Immersive Media Technology, Peking University, Shenzhen Graduate School<br/>
  <sup>8</sup>University of Modena and Reggio Emilia<br/>
  <sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author
</p>

<img src="assets/teaser.jpg" width="96%" alt="ExDA teaser">
<p><em>(I) A plain encoder-decoder is strong enough for all-in-one restoration once attention is both expressive and degradation-aware.
(II) Average performance across six benchmarks. (III)–(XI) Qualitative comparisons.</em></p>

</div>

---

## 🗞️ News

- `12/2026` 🔖 ExDA-Base checkpoints released for all four benchmarks, verified against the paper tables.
- `12/2026` 💻 Code released.
- `01/2026` 🎉 ExDA is accepted at **ICLR 2026**.

---

## 📖 Method

Restormer-style backbones replace token-wise self-attention with channel-wise attention to stay efficient on
high-resolution images. In the all-in-one setting this exposes two bottlenecks: **(i)** the value path is purely
linear, so outputs stay in the span of the inputs, and **(ii)** there is no explicit global slot to carry
degradation context. ExDA adds two minimal, backbone-agnostic fixes inside the attention block:

<div align="center">
<img src="assets/attention.png" width="96%" alt="ExDA attention">
<p><em>(a) ViT attention with CLS token, (b) Restormer-style channel-wise attention, (c) ExDA attention.</em></p>
</div>

- **Nonlinear value transform** — `V' = V + φ(V)`, with `φ` a lightweight `1×1 conv → 3×3 depth-wise conv → GELU → 1×1 conv`
  branch. Attention becomes a *selector–transformer* rather than a pure selector.
- **Global spatial token (GST)** — each head predicts a content-adaptive global map `G` (softmax over space, computed
  on a stride-2 pooled feature map), which is concatenated to queries, keys and values,
  `[Q*, K*, V*] = [Q ⊕ G, K ⊕ G, V' ⊕ G]`. The global row is re-injected as
  `Out = Attn[:, :, :C] + α · Attn[:, :, C:]` with a learnable `α` initialised to 0.1.

Both changes live in `Attention` in [`net/exda.py`](net/exda.py); the rest of the 4-level U-shaped backbone is unchanged.
The official family uses one implementation with three size presets:

| Model | Width | Blocks | Refinement | Params |
|:------|:-----:|:------:|:----------:|:------:|
| ExDA-Tiny | 26 | 3 / 5 / 5 / 7 | 3 | 5.83M |
| ExDA-Small | 32 | 4 / 6 / 6 / 8 | 3 | 10.05M |
| ExDA-Base | 48 | 4 / 6 / 6 / 8 | 4 | 22.42M |

ExDA-Base has 109G FLOPs at 224×224 resolution.

---

## 🛠️ Installation

```bash
git clone https://github.com/Amazingren/ExDA.git
cd ExDA

conda create -n exda python=3.9 -y
conda activate exda

# Install PyTorch matching your CUDA version, e.g. CUDA 11.8:
pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

The code was developed with PyTorch 2.0 + Lightning 2.0 and also runs with PyTorch 2.8 + Lightning 2.6.

---

## 📦 Datasets

All configs read data from `${EXDA_DATA_ROOT}` (default: `./datasets`):

```bash
export EXDA_DATA_ROOT=/path/to/datasets
```

> ⚠️ Please follow the licenses of the original datasets. The pre-processed copies below are for **academic research only**.

### 1) 3-Degradation & 5-Degradation

We follow the data preparation of [PromptIR](https://github.com/va1shn9v/PromptIR/blob/main/INSTALL.md)
(3-degradation) and [AdaIR](https://github.com/c-yn/AdaIR/blob/main/INSTALL.md) (5-degradation).

| Dehaze | Derain | Denoise | Deblur | Low-light | Test sets |
|:------:|:------:|:-------:|:------:|:---------:|:---------:|
| [⬇ 11.2G](https://drive.google.com/file/d/13LBouXHNsMKyL5rEpnnpXer2RaBZ1Xwq/view?usp=sharing) | [⬇ 103.6M](https://drive.google.com/file/d/12ugQ-jKevGDSwbi0im5Uh6dLXZXISCou/view?usp=sharing) | [⬇ 3.02G](https://drive.google.com/file/d/1O8k0hXHYn0FtIR7ABViwP1MksGtN0YGa/view?usp=sharing) | [⬇ 3.8G](https://drive.google.com/file/d/1d7ga-ZE4iWTsW-CFnKpTsgWB4d6rHVru/view?usp=sharing) | [⬇ 322.0M](https://drive.google.com/file/d/1P9tVjPp4G4jftG-9VhYv_0-kRpoZimlu/view?usp=sharing) | [⬇ Download](https://drive.google.com/file/d/1opAYns2c4hX6sLEsza6vJA8ezAQSXGCi/view?usp=sharing) |

<details>
<summary><b>📂 Expected directory structure</b></summary>

```
${EXDA_DATA_ROOT}/
├── Train/
│   ├── Denoise/            # BSD400 + WED clean images (*.bmp / *.jpg)
│   ├── Derain/
│   │   ├── rainy/          # rain-*.png
│   │   └── gt/             # norain-*.png
│   ├── Dehaze/
│   │   ├── synthetic/      # RESIDE OTS hazy images (part1 ... part4)
│   │   └── original/       # clean images
│   ├── Deblur/             # GoPro (5-degradation only)
│   │   ├── blur/
│   │   └── sharp/
│   └── Enhance/            # LOLv1 (5-degradation only)
│       ├── low/
│       └── gt/
└── test/
    ├── denoise/bsd68/
    ├── derain/Rain100L/{input,target}/
    ├── dehaze/{input,target}/      # SOTS outdoor (500 hazy images)
    ├── deblur/gopro/{input,target}/
    └── enhance/lol/{input,target}/
```

The training file lists for denoising, deraining and dehazing are provided in [`data_dir/`](data_dir).
</details>

### 2) CDD11 (Composited Degradations)

| Train | Test |
|:-----:|:----:|
| [⬇ 21.0G](https://drive.google.com/file/d/1lbh4BoL9T210vv4YnW33FbIcoC7vbzk6/view?usp=sharing) | [⬇ 3.5G](https://drive.google.com/file/d/1LzTq3-qy2N8cNWuriqfJvHVaYHeimKQp/view?usp=sharing) |

<details>
<summary><b>📂 Expected directory structure</b></summary>

```
${EXDA_DATA_ROOT}/cdd11/
├── train/
│   ├── clear/
│   ├── low/  haze/  rain/  snow/
│   ├── low_haze/  low_rain/  low_snow/  haze_rain/  haze_snow/
│   └── low_haze_rain/  low_haze_snow/
└── test/                   # same sub-folders as train/
```

The archives extract to `CDD-11_train/CDD-11_train/` and `CDD-11_test/`; rename or symlink them to `train/` and `test/`.
</details>

### 3) Real-World WeatherBench

| Haze | Rain | Snow |
|:----:|:----:|:----:|
| [⬇ Download](https://drive.google.com/file/d/1jZ8aeOhGAnbk4rqfYpfwziMOXiuixb69/view?usp=sharing) | [⬇ Download](https://drive.google.com/file/d/1QmkhnjXxmzZ0CnK0DV0Ne6z178sJZfpC/view?usp=sharing) | [⬇ Download](https://drive.google.com/file/d/1LE5uF9qycW1NVw2G09nnjbw7gkvbQ52K/view?usp=sharing) |

<details>
<summary><b>📂 Expected directory structure</b></summary>

```
${EXDA_DATA_ROOT}/weatherbench/
├── haze/
│   ├── train/{input,target}/
│   └── test/{input,target}/
├── rain/   # same layout
└── snow/   # same layout
```
</details>

---

## 🔖 Checkpoints

The four ExDA-Base (22.42M) models from the main benchmark tables of the paper. Each one was re-evaluated with
`test.py`; per-task results and SHA-256 checksums are in [`CHECKPOINTS.md`](CHECKPOINTS.md).

| Setting | Config | Paper table | Average PSNR / SSIM | Download |
|:--------|:-------|:-----------:|:-------------------:|:--------:|
| 3-Degradation | [`configs/3deg.yaml`](configs/3deg.yaml) | Table 1 | 32.96 / .921 | [exda_3deg.pth](https://github.com/Amazingren/ExDA/releases/download/v1.0/exda_3deg.pth) |
| 5-Degradation | [`configs/5deg.yaml`](configs/5deg.yaml) | Table 2 | 30.83 / .919 | [exda_5deg.pth](https://github.com/Amazingren/ExDA/releases/download/v1.0/exda_5deg.pth) |
| CDD11 | [`configs/cdd11.yaml`](configs/cdd11.yaml) | Table 3 | 29.98 / .890 | [exda_cdd11.pth](https://github.com/Amazingren/ExDA/releases/download/v1.0/exda_cdd11.pth) |
| WeatherBench | [`configs/weatherbench.yaml`](configs/weatherbench.yaml) | Table 5 | 29.68 / .851 | [exda_weatherbench.pth](https://github.com/Amazingren/ExDA/releases/download/v1.0/exda_weatherbench.pth) |

Put the downloaded files under [`pretrained/`](pretrained). Both the released `.pth` weights and the Lightning
`.ckpt` files produced by `train.py` can be passed to `--ckpt`.

---

## 🚀 Evaluation

```bash
python test.py --config configs/3deg.yaml         --ckpt pretrained/exda_3deg.pth
python test.py --config configs/5deg.yaml         --ckpt pretrained/exda_5deg.pth
python test.py --config configs/cdd11.yaml        --ckpt pretrained/exda_cdd11.pth
python test.py --config configs/weatherbench.yaml --ckpt pretrained/exda_weatherbench.pth
```

Add `--save_images` to store the restored images. Per-task PSNR/SSIM (computed on full RGB images) and their
average are printed in the column order of the paper tables and saved to `results/<experiment>/results.json`.

---

## 🏋️ Training

```bash
python train.py --config configs/3deg.yaml            # 130 epochs
python train.py --config configs/5deg.yaml            # 150 epochs
python train.py --config configs/cdd11.yaml
python train.py --config configs/weatherbench.yaml

# Train another official size preset:
python train.py --config configs/3deg.yaml --model_size small
```

All models are trained on a single GPU with batch size 32, 128×128 patches, AdamW (lr 2e-4), 15 warm-up epochs
followed by cosine decay, and an L1 + 0.1 × Fourier loss. Checkpoints are written to `ckpts/<experiment>/` every
5 epochs (plus `last.ckpt`).

- Resume: `python train.py --config configs/3deg.yaml --resume ckpts/exda_3deg/last.ckpt`
- Logging: TensorBoard by default (`logs/`); pass `--wandb <project>` to use Weights & Biases (`pip install wandb`).
- Export a compact release file from a training checkpoint:
  ```bash
  python tools/convert_ckpt.py ckpts/exda_3deg/last.ckpt pretrained/exda_3deg.pth --config configs/3deg.yaml
  python tools/convert_ckpt.py ckpts/exda_3deg_tiny/last.ckpt pretrained/exda_3deg_tiny.pth \
    --config configs/3deg.yaml --model_size tiny
  ```

---

## 📊 Main Results

PSNR (dB) / SSIM of ExDA-Base, as reported in the paper and reproduced by the released checkpoints.

<details open>
<summary><b>3-Degradation (Table 1)</b></summary>

| SOTS | Rain100L | BSD68 σ=15 | BSD68 σ=25 | BSD68 σ=50 | Average |
|:----:|:--------:|:----------:|:----------:|:----------:|:-------:|
| 31.58 / .982 | 39.13 / .985 | 34.22 / .937 | 31.56 / .895 | 28.32 / .808 | **32.96 / .921** |
</details>

<details open>
<summary><b>5-Degradation (Table 2)</b></summary>

| SOTS | Rain100L | BSD68 σ=25 | GoPro | LOLv1 | Average |
|:----:|:--------:|:----------:|:-----:|:-----:|:-------:|
| 31.14 / .981 | 39.23 / .985 | 31.52 / .893 | 29.06 / .878 | 23.19 / .859 | **30.83 / .919** |
</details>

<details>
<summary><b>CDD11 (Table 3)</b></summary>

| L | H | R | S | L+H | L+R | L+S | H+R | H+S | L+H+R | L+H+S | Average |
|:-:|:-:|:-:|:-:|:---:|:---:|:---:|:---:|:---:|:-----:|:-----:|:-------:|
| 27.60 / .837 | 34.44 / .991 | 35.33 / .973 | 36.85 / .981 | 26.95 / .834 | 26.80 / .817 | 26.73 / .809 | 31.17 / .968 | 31.40 / .972 | 26.12 / .807\* | 26.32 / .807\* | **29.98 / .890** |

<sub>\* Measured with the released checkpoint. Table 3 of the paper lists 25.59 / .801 (L+H+R) and 25.86 / .799 (L+H+S) for these two categories; the released model scores higher on both. The other nine categories agree with the paper.</sub>
</details>

<details>
<summary><b>Real-World WeatherBench (Table 5)</b></summary>

| Dehaze | Derain | Desnow | Average |
|:------:|:------:|:------:|:-------:|
| 23.74 / .739 | 35.86 / .946 | 29.42 / .868 | **29.68 / .851** |
</details>

---

## 📁 Repository Structure

```
ExDA/
├── net/exda.py            # ExDA network (nonlinear value transform + GST attention)
├── configs/               # one config per benchmark
├── data_dir/              # training file lists (denoise / derain / dehaze)
├── utils/                 # datasets, losses, scheduler, metrics, checkpoint loading
├── tools/convert_ckpt.py  # Lightning checkpoint -> compact weights
├── train.py
└── test.py
```

---

## 📝 Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{ren2026rethinking,
  title={Rethinking expressivity and degradation-awareness in attention for all-in-one blind image restoration},
  author={Ren, Bin and Yang, Runyi and Ma, Qi and Zheng, Xu and Liu, Mengyuan and Paudel, Danda Pani and Van Gool, Luc and Cucchiara, Rita and Sebe, Nicu},
  booktitle={International Conference on Learning Representations},
  volume={2026},
  pages={35910--35935},
  year={2026}
}
```

---

## 🙏 Acknowledgements

This work was partially supported by the National Natural Science Foundation of China (No. 62473007), the Guangdong
Provincial Key Laboratory of Ultra High Definition Immersive Media Technology (No. 2024B1212010006), the Shenzhen
Innovation in Science and Technology Foundation for the Excellent Youth Scholars (No. RCYX20231211090248064), and the
FIS project **GUIDANCE** — *Debugging Computer Vision Models via Controlled Cross-modal Generation* (No. FIS2023-03251).

The codebase builds on [PromptIR](https://github.com/va1shn9v/PromptIR), [AirNet](https://github.com/XLearning-SCU/2022-CVPR-AirNet)
and [Restormer](https://github.com/swz30/Restormer).

---

<div align="center">
  <sub>ICLR 2026</sub>
</div>
