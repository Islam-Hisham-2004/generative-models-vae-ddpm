# Model Checkpoints

The trained model weights are not stored directly in the Git repository because of their size.

Download the pretrained checkpoints from the project GitHub Release:

- `vae_best.pt`
- `ddpm_best.pt`

Place both files in this directory:

```text
checkpoints/
├── vae_best.pt
└── ddpm_best.pt

```

These exact filenames are expected by the inference scripts.

## Run Inference

From the project root:

```bash
python inference/generate_vae.py
```

or:

```bash
python inference/generate_ddpm.py
```

The VAE checkpoint corresponds to the best validation checkpoint from **epoch 75**.

The DDPM checkpoint corresponds to **epoch 50** and contains the EMA weights used for final sampling.