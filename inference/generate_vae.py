import argparse
import math
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.utils import save_image, make_grid


# =========================================================
# Project paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "vae_best.pt"
)

DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "inference_outputs"
    / "vae"
)


# =========================================================
# Final VAE architecture
# =========================================================

class Encoder(nn.Module):

    def __init__(
        self,
        latent_dim=128
    ):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2)
        )

        self.fc_mu = nn.Linear(
            256 * 4 * 4,
            latent_dim
        )

        self.fc_logvar = nn.Linear(
            256 * 4 * 4,
            latent_dim
        )

    def reparameterize(
        self,
        mu,
        logvar
    ):
        std = torch.exp(
            0.5 * logvar
        )

        eps = torch.randn_like(
            std
        )

        return mu + eps * std

    def forward(
        self,
        x
    ):
        x = self.features(x)

        x = torch.flatten(
            x,
            start_dim=1
        )

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu, logvar


class Decoder(nn.Module):

    def __init__(
        self,
        latent_dim=128
    ):
        super().__init__()

        self.fc = nn.Linear(
            latent_dim,
            256 * 4 * 4
        )

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                in_channels=256,
                out_channels=128,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.ConvTranspose2d(
                in_channels=128,
                out_channels=64,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),

            nn.ConvTranspose2d(
                in_channels=64,
                out_channels=3,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.Tanh()
        )

    def forward(
        self,
        z
    ):
        x = self.fc(z)

        x = x.view(
            -1,
            256,
            4,
            4
        )

        return self.decoder(x)


class VAE(nn.Module):

    def __init__(
        self,
        latent_dim=128
    ):
        super().__init__()

        self.encoder = Encoder(
            latent_dim
        )

        self.decoder = Decoder(
            latent_dim
        )

    def forward(
        self,
        x
    ):
        mu, logvar = self.encoder(x)

        z = self.encoder.reparameterize(
            mu,
            logvar
        )

        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar


# =========================================================
# Device
# =========================================================

def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print(
            f"Device: CUDA"
        )

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    else:

        device = torch.device("cpu")

        print(
            "Device: CPU"
        )

    return device


# =========================================================
# Load checkpoint
# =========================================================

def load_model(
    checkpoint_path,
    device,
    latent_dim
):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    print(
        "\nCheckpoint:",
        checkpoint_path
    )

    model = VAE(
        latent_dim=latent_dim
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    # Final training checkpoint format
    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint[
            "model_state_dict"
        ]

        if "epoch" in checkpoint:
            print(
                "Checkpoint epoch:",
                checkpoint["epoch"]
            )

    # Also support raw state_dict files
    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.eval()

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Total parameters: "
        f"{total_params:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_params:,}"
    )

    print(
        "VAE checkpoint loaded successfully."
    )

    return model


# =========================================================
# Generate
# =========================================================

@torch.inference_mode()
def generate_images(
    model,
    device,
    latent_dim,
    num_samples
):

    # Intentionally no fixed random seed here.
    # Every execution produces a new random latent batch.

    z = torch.randn(
        num_samples,
        latent_dim,
        device=device
    )

    generated = model.decoder(z)

    # Convert model output:
    # [-1, 1] -> [0, 1]

    generated = (
        (generated + 1.0) / 2.0
    ).clamp(
        0.0,
        1.0
    )

    return generated


# =========================================================
# Save outputs
# =========================================================

def save_outputs(
    images,
    output_root
):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_dir = (
        output_root
        / f"run_{timestamp}"
    )

    samples_dir = (
        run_dir
        / "samples"
    )

    samples_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------
    # Individual images
    # -----------------------------------------------------

    for index, image in enumerate(
        images,
        start=1
    ):

        image_path = (
            samples_dir
            / f"vae_sample_{index:02d}.png"
        )

        save_image(
            image,
            image_path
        )

    # -----------------------------------------------------
    # Grid
    # -----------------------------------------------------

    nrow = math.ceil(
        math.sqrt(
            len(images)
        )
    )

    grid = make_grid(
        images,
        nrow=nrow,
        padding=2
    )

    grid_path = (
        run_dir
        / "vae_generated_grid.png"
    )

    save_image(
        grid,
        grid_path
    )

    # -----------------------------------------------------
    # Simple run information
    # -----------------------------------------------------

    info_path = (
        run_dir
        / "run_info.txt"
    )

    info_text = (
        f"Model: VAE\n"
        f"Samples generated: {len(images)}\n"
        f"Created: {timestamp}\n"
        f"Grid: {grid_path.name}\n"
        f"Individual samples: samples/\n"
    )

    info_path.write_text(
        info_text,
        encoding="utf-8"
    )

    return (
        run_dir,
        grid_path
    )


# =========================================================
# CLI
# =========================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Generate random CIFAR-10-like "
            "samples using the trained VAE."
        )
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help=(
            "Number of random images to generate "
            "(default: 10)."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=(
            "Path to the VAE checkpoint."
        )
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Root directory for inference outputs."
        )
    )

    parser.add_argument(
        "--latent-dim",
        type=int,
        default=128,
        help=(
            "VAE latent dimension "
            "(default: 128)."
        )
    )

    return parser.parse_args()


# =========================================================
# Main
# =========================================================

def main():

    args = parse_args()

    if args.num_samples <= 0:
        raise ValueError(
            "--num-samples must be greater than 0."
        )

    print(
        "=" * 60
    )

    print(
        "VAE INFERENCE"
    )

    print(
        "=" * 60
    )

    print(
        "Requested samples:",
        args.num_samples
    )

    device = get_device()

    model = load_model(
        checkpoint_path=args.checkpoint,
        device=device,
        latent_dim=args.latent_dim
    )

    print(
        "\nGenerating random samples..."
    )

    images = generate_images(
        model=model,
        device=device,
        latent_dim=args.latent_dim,
        num_samples=args.num_samples
    )

    run_dir, grid_path = save_outputs(
        images=images.cpu(),
        output_root=args.output_dir
    )

    print(
        "\nGeneration completed successfully."
    )

    print(
        "Output directory:",
        run_dir
    )

    print(
        "Grid:",
        grid_path
    )

    print(
        "Individual images:",
        run_dir / "samples"
    )

    print(
        "=" * 60
    )


if __name__ == "__main__":
    main()