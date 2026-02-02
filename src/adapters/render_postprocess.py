#!/usr/bin/env python
"""
Postprocess rendered images by removing background.

This script applies BiRefNet background removal to 4DGS rendering results.
Part of A1 approach: Train with background → Remove background at render time.

Usage:
    python src/adapters/render_postprocess.py <renders_dir> [--output <output_dir>]

Example:
    python src/adapters/render_postprocess.py \
        output/4dgs/black_cat_with_bg/video/ours_30000/renders \
        --output output/4dgs/black_cat_with_bg/video/ours_30000/renders_nobg
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def postprocess_renders(input_dir, output_dir, model_type="birefnet"):
    """
    Remove background from rendered images.

    Args:
        input_dir: Directory containing rendered PNG images
        output_dir: Directory to save background-removed images
        model_type: "birefnet" or "rembg"

    Returns:
        Number of processed images
    """
    from PIL import Image
    from src.adapters.background_remover import BiRefNetRemover, RembgRemover

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all images
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(ext))
    image_files = sorted(image_files)

    if not image_files:
        print(f"[Error] No images found in {input_dir}")
        return 0

    print(f"[Postprocess] Found {len(image_files)} images in {input_dir}")
    print(f"[Postprocess] Output directory: {output_dir}")

    # Initialize remover
    if model_type == "birefnet":
        remover = BiRefNetRemover()
    elif model_type == "rembg":
        remover = RembgRemover()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Process images
    processed = 0
    for img_path in image_files:
        # Load image as PIL (BiRefNet accepts PIL directly, avoids BGR/RGB confusion)
        img = Image.open(img_path).convert('RGB')

        # Remove background
        rgba = remover.remove_background(img)

        # Save with same filename (ensure .png for transparency)
        output_file = output_path / img_path.name
        if output_file.suffix.lower() != '.png':
            output_file = output_file.with_suffix('.png')

        Image.fromarray(rgba).save(output_file)
        processed += 1

        if processed % 10 == 0 or processed == len(image_files):
            print(f"[Progress] {processed}/{len(image_files)} images processed")

    print(f"[Done] Saved {processed} images to {output_dir}")
    return processed


def main():
    parser = argparse.ArgumentParser(
        description="Remove background from 4DGS rendered images (A1 postprocessing)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage (output auto-named as renders_nobg)
    python src/adapters/render_postprocess.py \\
        output/4dgs/black_cat_with_bg/video/ours_30000/renders

    # Specify output directory
    python src/adapters/render_postprocess.py \\
        output/4dgs/black_cat_with_bg/video/ours_30000/renders \\
        --output output/4dgs/black_cat_with_bg/video/ours_30000/renders_nobg

    # Use rembg instead of BiRefNet
    python src/adapters/render_postprocess.py \\
        output/4dgs/scene/video/ours_30000/renders \\
        --model rembg
        """
    )

    parser.add_argument("input_dir", help="Directory containing rendered images")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (default: <input_dir>_nobg)")
    parser.add_argument("--model", choices=["birefnet", "rembg"], default="birefnet",
                        help="Background removal model (default: birefnet)")

    args = parser.parse_args()

    # Default output directory
    if args.output is None:
        args.output = str(args.input_dir).rstrip('/') + "_nobg"

    try:
        postprocess_renders(args.input_dir, args.output, model_type=args.model)
    except Exception as e:
        print(f"[Error] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
