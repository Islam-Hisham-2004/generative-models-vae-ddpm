# VAE vs DDPM — CIFAR-10 Generative Modeling

Implementation and comparison of two deep generative models built from scratch in PyTorch:

- Variational Autoencoder (VAE)
- Denoising Diffusion Probabilistic Model (DDPM)

The project was developed for **GenCV003 — CV Engineer Assignment**.

Both models were trained and evaluated on **CIFAR-10**. The repository contains the final training notebooks, evaluation results, comparison figures, standalone inference pipelines, pretrained checkpoint instructions, and the final technical report.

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

The training notebooks handle CIFAR-10 preparation through `torchvision` / the notebook dataset-loading workflow, so the dataset is not included in the Git repository.

---

## Repository Structure

```text
.
├── checkpoints/
│   └── README.md
│
├── docs/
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

The `results/` directory contains the final metrics, training histories, generated samples, and comparison figures used in the technical report.

---

# Setup

## 1. Clone the Repository

```bash
git clone https://github.com/Islam-Hisham-2004/generative-models-vae-ddpm.git
cd generative-models-vae-ddpm
```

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

A CUDA-capable GPU is strongly recommended for training and DDPM sampling.

The standalone inference scripts automatically use CUDA when available and fall back to CPU otherwise.

> The final training and evaluation experiments were developed and executed mainly in Kaggle notebooks. The local inference scripts can also be run independently after downloading the pretrained checkpoints.

---

# Pretrained Model Weights

The trained model checkpoints are distributed through the GitHub Release because of their size and are not stored directly in the Git repository.

Download both pretrained model weights from:

**https://github.com/Islam-Hisham-2004/generative-models-vae-ddpm/releases/tag/v1.0**

Required files:

- `vae_best.pt`
- `ddpm_best.pt`

Place both files inside the repository:

```text
checkpoints/
├── vae_best.pt
└── ddpm_best.pt
```

These exact filenames and paths are expected by the inference scripts.

---

# Quick Inference

The repository provides two standalone inference pipelines:

```text
inference/generate_vae.py
inference/generate_ddpm.py
```

Both scripts:

- Automatically detect CUDA when available.
- Fall back to CPU when CUDA is unavailable.
- Load the corresponding pretrained checkpoint.
- Generate new random images on every execution.
- Use 10 generated images by default.
- Allow the number of generated images to be changed using `--num-samples`.
- Save each generated image individually.
- Save a visualization grid.
- Store every execution in a separate timestamped output directory.

The `inference_outputs/` directory is created automatically when inference is executed and is therefore not stored in Git.

---

## VAE Inference

Make sure `vae_best.pt` exists in:

```text
checkpoints/vae_best.pt
```

Then run:

```bash
python inference/generate_vae.py
```

The default number of generated samples is 10.

To generate a different number:

```bash
python inference/generate_vae.py --num-samples 20
```

Outputs are automatically saved under:

```text
inference_outputs/
└── vae/
    └── run_YYYYMMDD_HHMMSS/
        ├── samples/
        │   ├── vae_sample_01.png
        │   ├── ...
        │   └── vae_sample_XX.png
        ├── vae_generated_grid.png
        └── run_info.txt
```

VAE generation is fast because a sample is produced by drawing a latent vector from a Gaussian distribution and passing it through the decoder once.

---

## DDPM Inference

Make sure `ddpm_best.pt` exists in:

```text
checkpoints/ddpm_best.pt
```

Then run:

```bash
python inference/generate_ddpm.py
```

The default number of generated samples is 10.

To generate a different number:

```bash
python inference/generate_ddpm.py --num-samples 20
```

Outputs are automatically saved under:

```text
inference_outputs/
└── ddpm/
    └── run_YYYYMMDD_HHMMSS/
        ├── samples/
        │   ├── ddpm_sample_01.png
        │   ├── ...
        │   └── ddpm_sample_XX.png
        ├── ddpm_generated_grid.png
        └── run_info.txt
```

DDPM generation is significantly slower than VAE generation because it performs **1,000 sequential reverse-diffusion steps**.

The final checkpoint contains both standard model weights and EMA weights. The standalone inference pipeline loads the **EMA weights** used for final sampling.

---

# Reproducing the Experimental Results

Two reproduction workflows are provided.

## Option 1 — Use the Final Trained Models

For quick generation without retraining:

1. Clone the repository.
2. Install the dependencies.
3. Download:
   - `vae_best.pt`
   - `ddpm_best.pt`
4. Place both files inside `checkpoints/`.
5. Run either inference pipeline.

```bash
python inference/generate_vae.py
```

or:

```bash
python inference/generate_ddpm.py
```

This reproduces the final inference workflow using the trained models.

---

## Option 2 — Reproduce Training and Evaluation

To reproduce the experiments from scratch, use the three final notebooks.

---

## Step 1 — Train and Evaluate the VAE

Open:

```text
notebooks/VAE-Final.ipynb
```

Run the notebook from top to bottom.

Final VAE configuration:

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

The notebook performs:

- Dataset preparation
- VAE training
- Validation
- Reconstruction evaluation
- Random generation
- Final 10,000-sample generation
- Quantitative evaluation
- Training-history export

---

## Step 2 — Train and Evaluate the DDPM

Open:

```text
notebooks/ddpm-Final.ipynb
```

Run the notebook from top to bottom.

Final DDPM configuration:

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

The DDPM learns to predict Gaussian noise added to images at randomly selected diffusion timesteps.

Generation begins from Gaussian noise and applies the learned reverse process for 1,000 timesteps.

The final evaluation and standalone inference pipeline use the EMA model weights.

---

## Step 3 — Reproduce the Final Comparison

After obtaining the final VAE and DDPM evaluation outputs, open:

```text
notebooks/ddpm-vs-vae-final-comparison.ipynb
```

Run the notebook from top to bottom.

The comparison notebook produces:

- FID comparison
- KID comparison
- Inception Score comparison
- Precision comparison
- Recall comparison
- F-score comparison
- Side-by-side qualitative comparison of generated samples
- Final comparison CSV and JSON files

---

# Evaluation Protocol

Both models were evaluated using:

- **10,000 generated samples**
- **10,000 real CIFAR-10 test images**

Shared generative metrics:

- Fréchet Inception Distance (FID)
- Kernel Inception Distance (KID)
- Inception Score
- Generative Precision
- Generative Recall
- F-score

The VAE was additionally evaluated using deterministic reconstruction metrics:

- Mean Squared Error (MSE)
- Peak Signal-to-Noise Ratio (PSNR)

---

# Final Results

| Metric | DDPM | VAE | Better |
|---|---:|---:|---|
| FID ↓ | **32.7157** | 120.0486 | DDPM |
| KID ↓ | **0.02649** | 0.12566 | DDPM |
| Inception Score ↑ | **6.7721** | 3.6891 | DDPM |
| Precision ↑ | 0.8185 | **0.9788** | VAE |
| Recall ↑ | **0.2711** | 0.0000 | DDPM |
| F-score ↑ | **0.4073** | 0.0000 | DDPM |

Final VAE reconstruction metrics:

| Metric | Value |
|---|---:|
| Test MSE | 0.005842 |
| Test PSNR | 22.34 dB |

---

# Results Interpretation

The DDPM achieved substantially better:

- FID
- KID
- Inception Score
- Recall
- F-score

These results indicate stronger overall unconditional generation quality and better coverage of the CIFAR-10 image distribution.

The VAE achieved higher Precision, but its measured Recall was zero under the selected precision/recall evaluation protocol.

Qualitatively, VAE samples generally preserve plausible colors and coarse object structure but appear smoother and blurrier.

DDPM samples more frequently contain recognizable object-like structures and stronger semantic coherence.

The main practical trade-off observed in this project is:

> **VAE provides fast direct generation and an explicit latent representation, while DDPM provides substantially stronger image-generation quality at the cost of much slower iterative sampling.**

---

# Results and Figures

Final experiment artifacts are stored under:

```text
results/
```

## VAE Results

```text
results/vae/
```

Contains:

- `vae_final_metrics.json`
- `vae_training_history.csv`
- Training graphs
- Generated sample grid
- Ten representative generated samples

---

## DDPM Results

```text
results/ddpm/
```

Contains:

- `ddpm_final_metrics.json`
- `ddpm_training_history.csv`
- Training graphs
- Generated sample grid
- Ten representative generated samples

---

## VAE vs DDPM Comparison

```text
results/comparison/
```

Contains:

- Final metrics comparison
- FID comparison graph
- KID comparison graph
- Inception Score comparison graph
- Precision / Recall / F-score graph
- Side-by-side qualitative comparison

---

# Technical Report

The full technical report is available at:

```text
docs/VAE-vs-DDPM-Report.pdf
```

The report documents:

- Dataset selection
- Dataset preprocessing
- VAE architecture
- DDPM architecture
- Training methodology
- Evaluation protocol
- Quantitative results
- Qualitative results
- Model comparison
- Limitations
- Conclusions

---

# Reproducibility Notes

Deep generative model training is stochastic.

Exact generated images may therefore differ between runs because both models begin generation from randomly sampled latent variables or Gaussian noise.

Small differences in training metrics may also occur because of:

- Random initialization
- GPU hardware
- CUDA/cuDNN behavior
- Library versions
- Floating-point precision

The checkpoints available in the **v1.0 GitHub Release** correspond to the final trained models used in this project.

The metrics stored under `results/` correspond to the final reported experiments.

---

# Pretrained Checkpoints

GitHub Release:

**https://github.com/Islam-Hisham-2004/generative-models-vae-ddpm/releases/tag/v1.0**

Files:

```text
vae_best.pt
ddpm_best.pt
```

---

# Task Information

**Task Code:** GenCV003  
**Position:** CV Engineer

The assignment required:

- VAE implementation from scratch
- DDPM implementation from scratch
- Training on a public dataset
- Quantitative benchmarking
- Qualitative comparison
- Discussion of diversity, realism, and thematic consistency
- Detailed technical report
- GitHub repository with instructions to reproduce the results