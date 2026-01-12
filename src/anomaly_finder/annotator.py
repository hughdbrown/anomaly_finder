"""Image annotation utilities for highlighting anomalous pixels."""

from pathlib import Path

from PIL import Image, ImageDraw

from .detector import AnomalyResult

CIRCLE_RADIUS = 20
CIRCLE_COLOR = (255, 0, 0)
CIRCLE_WIDTH = 3


def draw_circle(img: Image.Image, x: int, y: int) -> Image.Image:
    """Draw a circle around the specified coordinates.

    Args:
        img: PIL Image to annotate
        x: X coordinate of the center
        y: Y coordinate of the center

    Returns:
        New image with circle drawn
    """
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)

    bbox = [
        x - CIRCLE_RADIUS,
        y - CIRCLE_RADIUS,
        x + CIRCLE_RADIUS,
        y + CIRCLE_RADIUS,
    ]
    draw.ellipse(bbox, outline=CIRCLE_COLOR, width=CIRCLE_WIDTH)

    return annotated


def generate_output_path(
    original_path: Path, algorithm: str, x: int, y: int
) -> Path:
    """Generate output filename for an annotated image.

    Args:
        original_path: Path to the original image
        algorithm: Name of the algorithm used
        x: X coordinate of the anomaly
        y: Y coordinate of the anomaly

    Returns:
        Path for the output file: <original-name>-<algorithm>-<x>-<y>.<ext>
    """
    stem = original_path.stem
    suffix = original_path.suffix
    parent = original_path.parent

    return parent / f"{stem}-{algorithm}-{x}-{y}{suffix}"


def save_annotated_image(
    img: Image.Image,
    anomaly: AnomalyResult,
    original_path: Path,
    algorithm: str,
) -> Path:
    """Save an annotated image with a circle around the anomaly.

    Args:
        img: Original PIL Image
        anomaly: The anomaly result to highlight
        original_path: Path to the original image (for naming)
        algorithm: Name of the algorithm used

    Returns:
        Path where the annotated image was saved
    """
    annotated = draw_circle(img, anomaly.x, anomaly.y)
    output_path = generate_output_path(original_path, algorithm, anomaly.x, anomaly.y)

    if original_path.suffix.lower() in {".jpg", ".jpeg"}:
        annotated.save(output_path, "JPEG", quality=95)
    elif original_path.suffix.lower() == ".webp":
        annotated.save(output_path, "WEBP", quality=95)
    else:
        annotated.save(output_path, "PNG")

    return output_path
