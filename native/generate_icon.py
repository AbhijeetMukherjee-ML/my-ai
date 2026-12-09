#!/usr/bin/env python3
"""
Generate MY AI macOS .icns icon from the user-provided glowing circuit-brain artwork.
Crops the dark squircle emblem from native/my_ai_icon_source.jpg, applies a macOS
squircle alpha mask with standard padding, builds an .iconset, and converts via iconutil.
"""

import os
import shutil
import subprocess
import sys
from PIL import Image, ImageDraw

SOURCE_IMAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_ai_icon_source.jpg")
# Measured bounding box of the dark squircle in the 1024x1024 source artwork: (312, 281, 712, 681)
CROP_BOX = (312, 281, 712, 681)


def _create_base_icon(size: int = 1024) -> Image.Image:
    if not os.path.exists(SOURCE_IMAGE):
        raise FileNotFoundError(f"Icon source artwork not found: {SOURCE_IMAGE}")

    src = Image.open(SOURCE_IMAGE).convert("RGBA")
    cropped = src.crop(CROP_BOX)

    # Slight inset trim (4px) removes any anti-aliased white fringe along the outer edge of the squircle
    trim = 4
    w, h = cropped.size
    cropped = cropped.crop((trim, trim, w - trim, h - trim))

    pad = int(round(size * (64.0 / 1024.0)))
    inner_size = size - 2 * pad
    resized = cropped.resize((inner_size, inner_size), Image.Resampling.LANCZOS)

    # Apply crisp macOS squircle-like rounded mask
    mask = Image.new("L", (inner_size, inner_size), 0)
    draw = ImageDraw.Draw(mask)
    radius = int(round(inner_size * 0.225))
    draw.rounded_rectangle([(0, 0), (inner_size - 1, inner_size - 1)], radius=radius, fill=255)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(resized, (pad, pad), mask)
    return canvas


def generate_icns(output_icns_path: str) -> str:
    output_icns_path = os.path.abspath(output_icns_path)
    out_dir = os.path.dirname(output_icns_path)
    os.makedirs(out_dir, exist_ok=True)

    iconset_dir = os.path.join(out_dir, "AppIcon.iconset")
    if os.path.exists(iconset_dir):
        shutil.rmtree(iconset_dir)
    os.makedirs(iconset_dir, exist_ok=True)

    base = _create_base_icon(1024)

    sizes = [
        (16, "icon_16x16.png"),
        (32, "icon_16x16@2x.png"),
        (32, "icon_32x32.png"),
        (64, "icon_32x32@2x.png"),
        (128, "icon_128x128.png"),
        (256, "icon_128x128@2x.png"),
        (256, "icon_256x256.png"),
        (512, "icon_256x256@2x.png"),
        (512, "icon_512x512.png"),
        (1024, "icon_512x512@2x.png"),
    ]

    for px, name in sizes:
        img = base if px == 1024 else base.resize((px, px), Image.Resampling.LANCZOS)
        img.save(os.path.join(iconset_dir, name), format="PNG")

    subprocess.run(
        ["iconutil", "-c", "icns", iconset_dir, "-o", output_icns_path],
        check=True,
    )
    shutil.rmtree(iconset_dir, ignore_errors=True)
    return output_icns_path


if __name__ == "__main__":
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AppIcon.icns")
    target = sys.argv[1] if len(sys.argv) > 1 else default_out
    out = generate_icns(target)
    print(f"Generated icon: {out}")
