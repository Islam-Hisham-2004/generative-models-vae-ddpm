import argparse
import math
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.utils import save_image, make_grid
from tqdm import tqdm


# =========================================================
# Project paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "ddpm_best.pt"
)

DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "inference_outputs"
    / "ddpm"
)


# =========================================================
# Helpers
# =========================================================

def group_count(
    channels,
    maximum=32
):
    for groups in range(
        min(maximum, channels),
        0,
        -1
    ):
        if channels % groups == 0:
            return groups

    return 1


# =========================================================
# Sinusoidal timestep embedding
# =========================================================

class SinusoidalTimeEmbedding(nn.Module):

    def __init__(
        self,
        dimension
    ):
        super().__init__()

        if dimension < 4:
            raise ValueError(
                "Time embedding dimension must be at least 4."
            )

        self.dimension = dimension

    def forward(
        self,
        timesteps
    ):

        if timesteps.ndim != 1:
            raise ValueError(
                "timesteps must have shape [batch_size]"
            )

        half_dim = self.dimension // 2

        exponent = -math.log(
            10000.0
        )

        frequencies = torch.exp(
            exponent
            * torch.arange(
                half_dim,
                device=timesteps.device
            )
            / (half_dim - 1)
        )

        angles = (
            timesteps.float()[:, None]
            * frequencies[None, :]
        )

        embedding = torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles)
            ],
            dim=1
        )

        if self.dimension % 2 == 1:
            embedding = F.pad(
                embedding,
                (0, 1)
            )

        return embedding


# =========================================================
# Residual block
# =========================================================

class ResidualBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        time_embedding_dim,
        dropout=0.0
    ):
        super().__init__()

        self.norm1 = nn.GroupNorm(
            group_count(in_channels),
            in_channels
        )

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                time_embedding_dim,
                out_channels * 2
            )
        )

        self.norm2 = nn.GroupNorm(
            group_count(out_channels),
            out_channels
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1
            )
        else:
            self.shortcut = nn.Identity()

        nn.init.zeros_(
            self.conv2.weight
        )

        nn.init.zeros_(
            self.conv2.bias
        )

    def forward(
        self,
        x,
        time_embedding
    ):

        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        time_features = self.time_projection(
            time_embedding
        )

        scale, shift = torch.chunk(
            time_features,
            2,
            dim=1
        )

        h = self.norm2(h)

        h = (
            h
            * (
                1
                + scale[:, :, None, None]
            )
            + shift[:, :, None, None]
        )

        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return (
            h
            + self.shortcut(x)
        )


# =========================================================
# Self-attention
# =========================================================

class SelfAttention2D(nn.Module):

    def __init__(
        self,
        channels,
        num_heads=4
    ):
        super().__init__()

        if channels % num_heads != 0:
            raise ValueError(
                "channels must be divisible by num_heads"
            )

        self.channels = channels
        self.num_heads = num_heads

        self.norm = nn.GroupNorm(
            group_count(channels),
            channels
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True
        )

        self.projection = nn.Linear(
            channels,
            channels
        )

        nn.init.zeros_(
            self.projection.weight
        )

        nn.init.zeros_(
            self.projection.bias
        )

    def forward(
        self,
        x
    ):

        batch_size, channels, height, width = (
            x.shape
        )

        residual = x

        h = self.norm(x)

        h = h.flatten(
            start_dim=2
        ).transpose(
            1,
            2
        )

        h, _ = self.attention(
            h,
            h,
            h,
            need_weights=False
        )

        h = self.projection(h)

        h = h.transpose(
            1,
            2
        ).reshape(
            batch_size,
            channels,
            height,
            width
        )

        return residual + h


# =========================================================
# Sampling layers
# =========================================================

class Downsample(nn.Module):

    def __init__(
        self,
        channels
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=2,
            padding=1
        )

    def forward(
        self,
        x
    ):
        return self.conv(x)


class Upsample(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

    def forward(
        self,
        x
    ):

        x = F.interpolate(
            x,
            scale_factor=2.0,
            mode="nearest"
        )

        return self.conv(x)


# =========================================================
# Down stage
# =========================================================

class DownStage(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        time_embedding_dim,
        dropout,
        use_attention,
        attention_heads,
        do_downsample=True
    ):
        super().__init__()

        self.block1 = ResidualBlock(
            in_channels,
            out_channels,
            time_embedding_dim,
            dropout=dropout
        )

        self.block2 = ResidualBlock(
            out_channels,
            out_channels,
            time_embedding_dim,
            dropout=dropout
        )

        if use_attention:
            self.attention = SelfAttention2D(
                out_channels,
                num_heads=attention_heads
            )
        else:
            self.attention = nn.Identity()

        if do_downsample:
            self.downsample = Downsample(
                out_channels
            )
        else:
            self.downsample = nn.Identity()

    def forward(
        self,
        x,
        time_embedding
    ):

        h = self.block1(
            x,
            time_embedding
        )

        h = self.block2(
            h,
            time_embedding
        )

        h = self.attention(h)

        skip = h

        h = self.downsample(h)

        return h, skip


# =========================================================
# Up stage
# =========================================================

class UpStage(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        time_embedding_dim,
        dropout,
        use_attention,
        attention_heads,
        next_channels=None
    ):
        super().__init__()

        self.block1 = ResidualBlock(
            in_channels + skip_channels,
            out_channels,
            time_embedding_dim,
            dropout=dropout
        )

        self.block2 = ResidualBlock(
            out_channels,
            out_channels,
            time_embedding_dim,
            dropout=dropout
        )

        if use_attention:
            self.attention = SelfAttention2D(
                out_channels,
                num_heads=attention_heads
            )
        else:
            self.attention = nn.Identity()

        if next_channels is not None:
            self.upsample = Upsample(
                out_channels,
                next_channels
            )
        else:
            self.upsample = nn.Identity()

    def forward(
        self,
        x,
        skip,
        time_embedding
    ):

        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError(
                f"Skip mismatch: "
                f"x={x.shape}, skip={skip.shape}"
            )

        h = torch.cat(
            [x, skip],
            dim=1
        )

        h = self.block1(
            h,
            time_embedding
        )

        h = self.block2(
            h,
            time_embedding
        )

        h = self.attention(h)

        h = self.upsample(h)

        return h


# =========================================================
# Final DDPM U-Net
# =========================================================

class DDPMUNet(nn.Module):

    def __init__(
        self,
        image_channels=3,
        image_size=32,
        base_channels=64,
        channel_multipliers=(1, 2, 2, 4),
        time_embedding_dim=256,
        attention_resolutions=(8,),
        attention_heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.image_channels = image_channels
        self.image_size = image_size

        self.time_embedding = nn.Sequential(

            SinusoidalTimeEmbedding(
                time_embedding_dim
            ),

            nn.Linear(
                time_embedding_dim,
                time_embedding_dim
            ),

            nn.SiLU(),

            nn.Linear(
                time_embedding_dim,
                time_embedding_dim
            )
        )

        channels = [
            base_channels * multiplier
            for multiplier
            in channel_multipliers
        ]

        self.input_projection = nn.Conv2d(
            image_channels,
            base_channels,
            kernel_size=3,
            padding=1
        )

        self.down_stages = nn.ModuleList()

        current_channels = base_channels
        resolution = image_size

        for index, out_channels in enumerate(
            channels
        ):

            self.down_stages.append(
                DownStage(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    time_embedding_dim=
                        time_embedding_dim,
                    dropout=dropout,
                    use_attention=(
                        resolution
                        in attention_resolutions
                    ),
                    attention_heads=
                        attention_heads,
                    do_downsample=(
                        index
                        < len(channels) - 1
                    )
                )
            )

            current_channels = out_channels

            if index < len(channels) - 1:
                resolution //= 2

        self.middle_block1 = ResidualBlock(
            current_channels,
            current_channels,
            time_embedding_dim,
            dropout=dropout
        )

        self.middle_attention = SelfAttention2D(
            current_channels,
            num_heads=attention_heads
        )

        self.middle_block2 = ResidualBlock(
            current_channels,
            current_channels,
            time_embedding_dim,
            dropout=dropout
        )

        self.up_stages = nn.ModuleList()

        for index in reversed(
            range(len(channels))
        ):

            out_channels = channels[index]

            next_channels = (
                channels[index - 1]
                if index > 0
                else None
            )

            self.up_stages.append(
                UpStage(
                    in_channels=current_channels,
                    skip_channels=
                        channels[index],
                    out_channels=out_channels,
                    time_embedding_dim=
                        time_embedding_dim,
                    dropout=dropout,
                    use_attention=(
                        resolution
                        in attention_resolutions
                    ),
                    attention_heads=
                        attention_heads,
                    next_channels=
                        next_channels
                )
            )

            current_channels = (
                next_channels
                if next_channels is not None
                else out_channels
            )

            if index > 0:
                resolution *= 2

        self.output_norm = nn.GroupNorm(
            group_count(current_channels),
            current_channels
        )

        self.output_projection = nn.Conv2d(
            current_channels,
            image_channels,
            kernel_size=3,
            padding=1
        )

        nn.init.zeros_(
            self.output_projection.weight
        )

        nn.init.zeros_(
            self.output_projection.bias
        )

    def forward(
        self,
        x,
        timesteps
    ):

        time_embedding = self.time_embedding(
            timesteps
        )

        h = self.input_projection(x)

        skips = []

        for stage in self.down_stages:

            h, skip = stage(
                h,
                time_embedding
            )

            skips.append(skip)

        h = self.middle_block1(
            h,
            time_embedding
        )

        h = self.middle_attention(h)

        h = self.middle_block2(
            h,
            time_embedding
        )

        for stage in self.up_stages:

            h = stage(
                h,
                skips.pop(),
                time_embedding
            )

        h = self.output_norm(h)
        h = F.silu(h)

        return self.output_projection(h)


# =========================================================
# Device selection
# =========================================================

def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print("Device: CUDA")

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    else:

        device = torch.device("cpu")

        print("Device: CPU")

    return device


# =========================================================
# Diffusion coefficients
# =========================================================

def build_diffusion_coefficients(
    timesteps,
    beta_start,
    beta_end,
    device
):

    betas = torch.linspace(
        beta_start,
        beta_end,
        timesteps,
        device=device
    )

    alphas = 1.0 - betas

    alpha_bars = torch.cumprod(
        alphas,
        dim=0
    )

    alpha_bars_prev = F.pad(
        alpha_bars[:-1],
        (1, 0),
        value=1.0
    )

    posterior_variance = (
        betas
        * (1.0 - alpha_bars_prev)
        / (1.0 - alpha_bars)
    )

    posterior_log_variance = torch.log(
        posterior_variance.clamp(
            min=1e-20
        )
    )

    posterior_mean_coef1 = (
        betas
        * torch.sqrt(alpha_bars_prev)
        / (1.0 - alpha_bars)
    )

    posterior_mean_coef2 = (
        (1.0 - alpha_bars_prev)
        * torch.sqrt(alphas)
        / (1.0 - alpha_bars)
    )

    sqrt_recip_alpha_bars = torch.sqrt(
        1.0 / alpha_bars
    )

    sqrt_recip_alpha_bars_minus_one = (
        torch.sqrt(
            1.0 / alpha_bars - 1.0
        )
    )

    return {
        "betas":
            betas,

        "alphas":
            alphas,

        "alpha_bars":
            alpha_bars,

        "posterior_log_variance":
            posterior_log_variance,

        "posterior_mean_coef1":
            posterior_mean_coef1,

        "posterior_mean_coef2":
            posterior_mean_coef2,

        "sqrt_recip_alpha_bars":
            sqrt_recip_alpha_bars,

        "sqrt_recip_alpha_bars_minus_one":
            sqrt_recip_alpha_bars_minus_one
    }


def extract(
    values,
    timesteps,
    image_shape
):

    batch_size = timesteps.shape[0]

    extracted = values.gather(
        0,
        timesteps
    )

    return extracted.reshape(
        batch_size,
        *((1,) * (len(image_shape) - 1))
    )


# =========================================================
# Reverse diffusion
# =========================================================

def predict_x0_from_noise(
    xt,
    timesteps,
    predicted_noise,
    coefficients
):

    sqrt_recip_alpha_bar_t = extract(
        coefficients[
            "sqrt_recip_alpha_bars"
        ],
        timesteps,
        xt.shape
    )

    sqrt_recip_minus_one_t = extract(
        coefficients[
            "sqrt_recip_alpha_bars_minus_one"
        ],
        timesteps,
        xt.shape
    )

    predicted_x0 = (
        sqrt_recip_alpha_bar_t * xt
        -
        sqrt_recip_minus_one_t
        * predicted_noise
    )

    return predicted_x0


@torch.inference_mode()
def p_sample(
    model,
    xt,
    timesteps,
    coefficients
):

    predicted_noise = model(
        xt,
        timesteps
    )

    predicted_x0 = predict_x0_from_noise(
        xt,
        timesteps,
        predicted_noise,
        coefficients
    ).clamp(
        -1.0,
        1.0
    )

    mean_coef1 = extract(
        coefficients[
            "posterior_mean_coef1"
        ],
        timesteps,
        xt.shape
    )

    mean_coef2 = extract(
        coefficients[
            "posterior_mean_coef2"
        ],
        timesteps,
        xt.shape
    )

    posterior_mean = (
        mean_coef1 * predicted_x0
        +
        mean_coef2 * xt
    )

    log_variance = extract(
        coefficients[
            "posterior_log_variance"
        ],
        timesteps,
        xt.shape
    )

    noise = torch.randn_like(
        xt
    )

    nonzero_mask = (
        timesteps != 0
    ).float().reshape(
        timesteps.shape[0],
        1,
        1,
        1
    )

    sample = (
        posterior_mean
        +
        nonzero_mask
        * torch.exp(
            0.5 * log_variance
        )
        * noise
    )

    return sample


# =========================================================
# Load checkpoint
# =========================================================

def load_model(
    checkpoint_path,
    device
):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    print(
        "\nCheckpoint:",
        checkpoint_path
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if not isinstance(
        checkpoint,
        dict
    ):
        raise ValueError(
            "Expected DDPM checkpoint dictionary."
        )

    if "ema_state_dict" not in checkpoint:
        raise KeyError(
            "ema_state_dict not found in checkpoint."
        )

    saved_config = checkpoint[
        "config"
    ]

    model = DDPMUNet(

        image_channels=
            saved_config["channels"],

        image_size=
            saved_config["image_size"],

        base_channels=
            saved_config["base_channels"],

        channel_multipliers=tuple(
            saved_config[
                "channel_multipliers"
            ]
        ),

        time_embedding_dim=
            saved_config[
                "time_embedding_dim"
            ],

        attention_resolutions=tuple(
            saved_config[
                "attention_resolutions"
            ]
        ),

        attention_heads=
            saved_config[
                "attention_heads"
            ],

        dropout=
            saved_config["dropout"]

    ).to(device)

    # IMPORTANT:
    # Final DDPM sampling uses EMA weights.

    model.load_state_dict(
        checkpoint[
            "ema_state_dict"
        ]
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
        "Checkpoint epoch:",
        checkpoint.get(
            "epoch",
            "unknown"
        )
    )

    print(
        "Validation noise MSE:",
        checkpoint.get(
            "validation_loss",
            "unknown"
        )
    )

    print(
        "EMA updates:",
        checkpoint.get(
            "ema_updates",
            "unknown"
        )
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
        "EMA DDPM checkpoint loaded successfully."
    )

    return (
        model,
        checkpoint,
        saved_config
    )


# =========================================================
# Generate samples
# =========================================================

@torch.inference_mode()
def generate_images(
    model,
    num_samples,
    device,
    config,
    coefficients
):

    channels = config[
        "channels"
    ]

    image_size = config[
        "image_size"
    ]

    timesteps = config[
        "timesteps"
    ]

    # Intentionally random every run.
    # No fixed inference seed.

    images = torch.randn(
        num_samples,
        channels,
        image_size,
        image_size,
        device=device
    )

    iterator = tqdm(
        range(
            timesteps - 1,
            -1,
            -1
        ),
        desc="DDPM Sampling",
        total=timesteps
    )

    for timestep in iterator:

        batch_timesteps = torch.full(
            (num_samples,),
            timestep,
            device=device,
            dtype=torch.long
        )

        use_amp = (
            config.get(
                "amp",
                False
            )
            and device.type == "cuda"
        )

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):

            images = p_sample(
                model,
                images,
                batch_timesteps,
                coefficients
            )

    images = images.clamp(
        -1.0,
        1.0
    )

    images = (
        (images + 1.0)
        / 2.0
    ).clamp(
        0.0,
        1.0
    )

    return images


# =========================================================
# Save outputs
# =========================================================

def save_outputs(
    images,
    output_root,
    checkpoint,
    config,
    device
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

    for index, image in enumerate(
        images,
        start=1
    ):

        image_path = (
            samples_dir
            / f"ddpm_sample_{index:02d}.png"
        )

        save_image(
            image,
            image_path
        )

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
        / "ddpm_generated_grid.png"
    )

    save_image(
        grid,
        grid_path
    )

    info_path = (
        run_dir
        / "run_info.txt"
    )

    info_text = (
        f"Model: DDPM\n"
        f"Samples generated: {len(images)}\n"
        f"Created: {timestamp}\n"
        f"Device: {device}\n"
        f"Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'unknown')}\n"
        f"EMA updates: "
        f"{checkpoint.get('ema_updates', 'unknown')}\n"
        f"Diffusion timesteps: "
        f"{config['timesteps']}\n"
        f"Beta start: "
        f"{config['beta_start']}\n"
        f"Beta end: "
        f"{config['beta_end']}\n"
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
            "samples using the trained DDPM."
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
            "Path to the DDPM checkpoint."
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
        "DDPM INFERENCE"
    )

    print(
        "=" * 60
    )

    print(
        "Requested samples:",
        args.num_samples
    )

    device = get_device()

    model, checkpoint, config = load_model(
        checkpoint_path=args.checkpoint,
        device=device
    )

    print(
        "\nDiffusion configuration:"
    )

    print(
        "Timesteps:",
        config["timesteps"]
    )

    print(
        "Beta schedule:",
        config.get(
            "beta_schedule",
            "linear"
        )
    )

    print(
        "Beta range:",
        config["beta_start"],
        "->",
        config["beta_end"]
    )

    coefficients = (
        build_diffusion_coefficients(
            timesteps=config[
                "timesteps"
            ],
            beta_start=config[
                "beta_start"
            ],
            beta_end=config[
                "beta_end"
            ],
            device=device
        )
    )

    print(
        "\nGenerating random samples..."
    )

    print(
        "Note: DDPM generation is much "
        "slower than VAE generation because "
        "it performs 1,000 reverse steps."
    )

    images = generate_images(
        model=model,
        num_samples=args.num_samples,
        device=device,
        config=config,
        coefficients=coefficients
    )

    run_dir, grid_path = save_outputs(
        images=images.cpu(),
        output_root=args.output_dir,
        checkpoint=checkpoint,
        config=config,
        device=device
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