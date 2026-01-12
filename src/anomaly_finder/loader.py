"""Image loading utilities."""

from pathlib import Path

from PIL import Image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".webp", ".png"}


def validate_image_path(path: Path) -> None:
    """Validate that the path is a supported image file."""
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format: {path.suffix}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )


def load_image(path: Path) -> Image.Image:
    """Load an image from the given path.

    Args:
        path: Path to the image file

    Returns:
        PIL Image object in RGB mode

    Raises:
        FileNotFoundError: If the image file doesn't exist
        ValueError: If the file is not a supported image format
    """
    validate_image_path(path)
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img
