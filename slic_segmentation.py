"""
SLIC superpixel segmentation on the latest Sentinel RGB preview.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from skimage import segmentation, img_as_float
from skimage.util import img_as_ubyte


def load_rgb(path: Path) -> np.ndarray:
    img = np.array(Image.open(path).convert("RGB"))
    return img_as_float(img)


def run_slic(
    image: np.ndarray,
    n_segments: int = 300,
    compactness: float = 10,
    sigma: float = 1,
) -> tuple[np.ndarray, np.ndarray]:
    segments = segmentation.slic(
        image,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        start_label=1,
        channel_axis=-1,
    )
    result = segmentation.mark_boundaries(image, segments, color=(1, 0, 0))
    return segments, result


def main():
    # Prefer the latest RGB preview from sentinel_latest/
    rgb_files = sorted(Path("sentinel_latest").glob("*_rgb.png"))
    if not rgb_files:
        raise FileNotFoundError("No *_rgb.png found in sentinel_latest/. Run sentinel_stac_latest.py first.")

    image_path = rgb_files[-1]
    print(f"Input: {image_path}")

    image = load_rgb(image_path)
    segments, result = run_slic(image, n_segments=300, compactness=10, sigma=1)

    out_dir = Path("slic_out")
    out_dir.mkdir(exist_ok=True)

    stem = image_path.stem
    seg_path = out_dir / f"{stem}_segments.npy"
    bound_path = out_dir / f"{stem}_boundaries.png"
    labels_path = out_dir / f"{stem}_labels.png"

    np.save(seg_path, segments)
    Image.fromarray(img_as_ubyte(result)).save(bound_path)

    # Simple label visualization (normalized grayscale)
    labels_vis = (segments - segments.min()) / max(segments.max() - segments.min(), 1)
    Image.fromarray(img_as_ubyte(labels_vis)).save(labels_path)

    print(f"Segments      : {segments.max()} superpixels")
    print(f"Saved labels  -> {seg_path}")
    print(f"Saved overlay -> {bound_path}")
    print(f"Saved labels  -> {labels_path}")


if __name__ == "__main__":
    main()
