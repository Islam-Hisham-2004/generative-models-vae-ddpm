# VAE vs DDPM — CIFAR-10 Generative Modeling

Implementation and comparison of two deep generative models built from scratch in PyTorch:

- Variational Autoencoder (VAE)
- Denoising Diffusion Probabilistic Model (DDPM)

The project was developed for **GenCV003 — CV Engineer Assignment**.

Both models were trained and evaluated on **CIFAR-10**. The repository includes the final training notebooks, evaluation results, comparison figures, inference pipelines, and technical report.

---

## Project Objective

The objective of this project is to implement VAE and DDPM architectures from scratch and compare their behavior as generative models.

The comparison includes:

- Quantitative evaluation using FID, KID, Inception Score, Precision, Recall, and F-score.
- Qualitative evaluation of generated images in terms of realism, diversity, and semantic coherence.
- Analysis of the architectural and practical differences between VAE and DDPM.

No pre-existing full VAE, U-Net, DDPM, or diffusion pipeline implementation was used.

---

## Dataset

Both models were trained on **CIFAR-10**.

CIFAR-10 contains:

- 50,000 training images
- 10,000 test images
- 10 object classes
- RGB images with resolution 32 × 32

The dataset is downloaded automatically by the training notebooks through `torchvision`, so it does not need to be included in the repository.

---

## Repository Structure

```text
.
├── checkpoints/
│   └── README.md
│
├── docs/
│   ├── VAE-vs-DDPM-Report.docx
│   └── VAE-vs-DDPM-Report.pdf
│
├── inference/
│   ├── generate_vae.py
│   └── generate_ddpm.py
│
├── notebooks/
│   ├── VAE-Final.ipynb
│   ├── ddpm-Final.ipynb
│   └── ddpm-vs-vae-final-comparison.ipynb
│
├── results/
│   ├── vae/
│   ├── ddpm/
│   └── comparison/
│
├── .gitignore
├── README.md
└── requirements.txt
```

The `results/` directory contains the final metrics, training histories, generated samples, and comparison figures used in the report.

---

# Setup

## 1. Clone the Repository

```bash
git clone <REPOSITORY_URL>
cd <REPOSITORY_FOLDER>
```

Replace `<REPOSITORY_URL>` with the final GitHub repository URL.

---

## 2. Create a Virtual Environment

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended for training and DDPM sampling, but the provided inference scripts automatically fall back to CPU when CUDA is unavailable.

---

# Pretrained Model Weights

The trained checkpoints are not stored directly in the Git repository because of their size.

Before running the inference pipelines, download both pretrained model weights from the project release:

- `vae_best.pt`
- `ddpm_best.pt`

**Model download:** `<GITHUB_RELEASE_URL>`

Place both files inside:

```text
checkpoints/
```

The final structure should be:

```text
checkpoints/
├── vae_best.pt
└── ddpm_best.pt
```

The inference scripts expect these filenames and locations by default.

---

# Quick Inference

The repository provides independent inference pipelines for both trained models.

Both scripts:

- Automatically detect CUDA when available.
- Fall back to CPU otherwise.
- Load the corresponding trained checkpoint.
- Generate new random samples on every run.
- Save individual generated images.
- Save a generated image grid.
- Store each execution in a separate timestamped run directory.

The default number of generated samples is **10** and can be changed using `--num-samples`.

---

## VAE Inference

Run:

```bash
python inference/generate_vae.py
```

By default, 10 random samples are generated.

To specify another number:

```bash
python inference/generate_vae.py --num-samples 20
```

Outputs are automatically written under:

```text
inference_outputs/
└── vae/
    └── run_YYYYMMDD_HHMMSS/
        ├── samples/
        ├── vae_generated_grid.png
        └── run_info.txt
```

VAE inference is relatively fast because generation requires only sampling a latent vector and passing it through the decoder.

---

## DDPM Inference

Run:

```bash
python inference/generate_ddpm.py
```

To specify the number of generated samples:

```bash
python inference/generate_ddpm.py --num-samples 20
```

Outputs are automatically written under:

```text
inference_outputs/
└── ddpm/
    └── run_YYYYMMDD_HHMMSS/
        ├── samples/
        ├── ddpm_generated_grid.png
        └── run_info.txt
```

DDPM inference is significantly slower than VAE inference because each generated sample is produced through **1,000 iterative reverse-diffusion steps**.

The final DDPM checkpoint contains both raw and EMA model weights. The inference pipeline uses the **EMA weights** for generation.

---

# Reproducing the Experimental Results

Two levels of reproduction are supported.

## Option 1 — Reproduce Using the Final Checkpoints

For generation only, download the pretrained checkpoints and run the inference scripts described above.

This reproduces the final model inference workflow without retraining.

---

## Option 2 — Reproduce the Full Experiments

To reproduce training and evaluation from scratch, use the final notebooks.

### Step 1 — Train and Evaluate the VAE

Open:

```text
notebooks/VAE-Final.ipynb
```

Run the notebook from top to bottom.

The final VAE experiment uses:

| Configuration | Value |
|---|---:|
| Dataset | CIFAR-10 |
| Latent dimension | 128 |
| Batch size | 128 |
| Initial learning rate | 1e-3 |
| Maximum epochs | 100 |
| Beta | 0.05 |
| Reconstruction objective | L1 |
| Optimizer | Adam |
| Best checkpoint epoch | 75 |

The notebook performs training, validation, reconstruction analysis, random generation, and final quantitative evaluation.

---

### Step 2 — Train and Evaluate the DDPM

Open:

```text
notebooks/ddpm-Final.ipynb
```

Run the notebook from top to bottom.

The final DDPM experiment uses:

| Configuration | Value |
|---|---:|
| Dataset | CIFAR-10 |
| Batch size | 128 |
| Epochs | 50 |
| Diffusion timesteps | 1000 |
| Beta schedule | Linear |
| Beta start | 1e-4 |
| Beta end | 0.02 |
| Learning rate | 2e-4 |
| Optimizer | AdamW |
| EMA decay | 0.9999 |
| Training objective | Noise-prediction MSE |

The DDPM predicts the noise added to an image at a randomly selected diffusion timestep. Generation starts from Gaussian noise and iteratively performs the learned reverse-diffusion process.

The final generation pipeline uses the EMA model weights.

---

### Step 3 — Reproduce the Final Comparison

After obtaining the final outputs from both models, run:

```text
notebooks/ddpm-vs-vae-final-comparison.ipynb
```

The comparison notebook loads the final evaluation results for both models and produces the final quantitative and qualitative comparisons.

These include:

- FID comparison
- KID comparison
- Inception Score comparison
- Precision comparison
- Recall comparison
- F-score comparison
- Side-by-side qualitative generated-sample comparison

---

# Final Results

Both models were evaluated using **10,000 generated samples** and **10,000 real CIFAR-10 samples**.

| Metric | DDPM | VAE | Better |
|---|---:|---:|---|
| FID ↓ | **32.7157** | 120.0486 | DDPM |
| KID ↓ | **0.02649** | 0.12566 | DDPM |
| Inception Score ↑ | **6.7721** | 3.6891 | DDPM |
| Precision ↑ | 0.8185 | **0.9788** | VAE |
| Recall ↑ | **0.2711** | 0.0000 | DDPM |
| F-score ↑ | **0.4073** | 0.0000 | DDPM |

The final VAE reconstruction results were:

| Metric | Value |
|---|---:|
| Test MSE | 0.005842 |
| Test PSNR | 22.34 dB |

---

# Interpretation

The DDPM achieved substantially better FID, KID, Inception Score, Recall, and F-score, indicating stronger overall generative quality and better coverage of the target data distribution.

The VAE achieved higher Precision, but its zero measured Recall indicates very limited coverage under the selected precision/recall evaluation procedure. Qualitatively, VAE samples generally preserve plausible colors and coarse image structure but are noticeably blurrier and less semantically defined.

DDPM samples more frequently contain recognizable object-like structures and better resemble the visual characteristics of CIFAR-10.

This illustrates the main practical trade-off observed in the project:

**VAE provides fast, direct generation and an explicit latent representation, while DDPM provides substantially stronger sample quality at the cost of much slower iterative generation.**

---

# Results and Figures

Final experiment artifacts are available under:

```text
results/
```

### VAE

```text
results/vae/
```

Contains:

- Final evaluation metrics
- Training history
- Training graphs
- Final generated sample grid
- Individual report samples

### DDPM

```text
results/ddpm/
```

Contains:

- Final evaluation metrics
- Training history
- Training graphs
- Final generated sample grid
- Individual report samples

### Model Comparison

```text
results/comparison/
```

Contains:

- FID comparison
- KID comparison
- Inception Score comparison
- Precision / Recall / F-score comparison
- Qualitative VAE vs DDPM comparison
- Final comparison metrics

---

# Technical Report

The complete technical report is available in:

```text
docs/VAE-vs-DDPM-Report.pdf
```

It documents:

- Dataset selection and preprocessing
- VAE architecture and training
- DDPM architecture and diffusion process
- Experimental methodology
- Quantitative evaluation
- Qualitative comparison
- Architectural differences
- Limitations
- Conclusions

---

# Notes on Reproducibility

Training deep generative models is stochastic. Exact generated images may differ between runs because generation begins from randomly sampled latent vectors or Gaussian noise.

Small differences in training results may also occur depending on:

- Random initialization
- GPU hardware
- CUDA/cuDNN behavior
- Library versions
- Numerical precision

The provided checkpoints correspond to the final experiments reported in this repository.

The metrics stored under `results/` are the final reported experimental results.

---

# Task

**Task Code:** GenCV003  
**Position:** CV Engineer

The assignment required:

- VAE implementation from scratch
- DDPM implementation from scratch
- Training on a public dataset
- Quantitative benchmarking
- Qualitative comparison
- Discussion of diversity, realism, and thematic consistency
- Technical report
- Reproducible GitHub repository