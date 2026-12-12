import src.realesrgan_compat

from pathlib import Path

import cv2
import torch
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

# Resolved relative to this file, so it works no matter which folder you run from.
WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "weights" / "RealESRGAN_x4plus.pth"

# Split large images into tiles so they fit in GPU memory (6 GB RTX 4050).
# Lower this (e.g. 200) if you get CUDA out-of-memory errors; 0 = no tiling.
TILE_SIZE = 400


def load_model():

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Real-ESRGAN weights not found at {WEIGHTS_PATH}\n"
            "Download RealESRGAN_x4plus.pth from "
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        )

    use_gpu = torch.cuda.is_available()
    print("Super-resolution device:", torch.cuda.get_device_name(0) if use_gpu else "CPU (slow)")

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4
    )

    upsampler = RealESRGANer(
        scale=4,
        model_path=str(WEIGHTS_PATH),
        model=model,
        tile=TILE_SIZE,
        tile_pad=10,
        pre_pad=0,
        half=use_gpu,  # fp16 halves memory use; only supported on GPU
        gpu_id=0 if use_gpu else None
    )

    return upsampler


def upscale_image(image, upsampler):

    output, _ = upsampler.enhance(
        image,
        outscale=4
    )

    return output