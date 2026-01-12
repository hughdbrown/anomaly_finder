#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pillow>=10.0.0",
#     "click>=8.0.0",
# ]
# ///
"""Find anomalous pixels in images by color analysis."""

import math
from dataclasses import dataclass
from enum import Enum
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from typing import Callable

import click
from PIL import Image, ImageDraw

# --- Constants ---

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".webp", ".png"}
CIRCLE_RADIUS = 20
CIRCLE_COLOR = (255, 0, 0)
CIRCLE_WIDTH = 3


# --- Enums ---


class Algorithm(Enum):
    """Available anomaly detection algorithms."""

    EXTREME = "extreme"
    ZSCORE = "zscore"
    ISOLATION = "isolation"
    LOCAL_CONTRAST = "local_contrast"
    COLOR_DISTANCE = "color_distance"
    SATURATION = "saturation"
    HUE = "hue"
    LUMINANCE = "luminance"
    GRADIENT = "gradient"
    COMBINED = "combined"


ALGORITHM_DESCRIPTIONS: dict[Algorithm, str] = {
    Algorithm.EXTREME: "Pixels near min/max values (often finds white/black)",
    Algorithm.ZSCORE: "Statistical outliers using z-score deviation",
    Algorithm.ISOLATION: "Rare colors that appear infrequently in the image",
    Algorithm.LOCAL_CONTRAST: "Pixels that differ significantly from neighbors",
    Algorithm.COLOR_DISTANCE: "Pixels farthest from the image's mean color",
    Algorithm.SATURATION: "Pixels with unusual saturation levels",
    Algorithm.HUE: "Pixels with unusual hue in HSV color space",
    Algorithm.LUMINANCE: "Pixels with unusual brightness/luminance levels",
    Algorithm.GRADIENT: "Pixels at sharp edges (high gradient magnitude)",
    Algorithm.COMBINED: "Multi-factor scoring combining z-score, contrast, and isolation",
}


# --- Data Classes ---


@dataclass
class AnomalyResult:
    """Result of anomaly detection for a single pixel."""

    x: int
    y: int
    r: int
    g: int
    b: int
    score: float


# --- Image Loading ---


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
    """Load an image from the given path."""
    validate_image_path(path)
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


# --- Anomaly Detection ---


def _deduplicate_results(
    results: list[AnomalyResult], count: int
) -> list[AnomalyResult]:
    """Sort by score and return unique coordinates."""
    results.sort(key=lambda a: a.score, reverse=True)

    seen_coords: set[tuple[int, int]] = set()
    unique_results: list[AnomalyResult] = []

    for result in results:
        coord = (result.x, result.y)
        if coord not in seen_coords:
            seen_coords.add(coord)
            unique_results.append(result)
            if len(unique_results) >= count:
                break

    return unique_results


def find_extreme_pixels(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with the most extreme color values."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    r_values = [p[0] for p in pixels]
    g_values = [p[1] for p in pixels]
    b_values = [p[2] for p in pixels]

    r_min, r_max = min(r_values), max(r_values)
    g_min, g_max = min(g_values), max(g_values)
    b_min, b_max = min(b_values), max(b_values)

    r_range = r_max - r_min if r_max != r_min else 1
    g_range = g_max - g_min if g_max != g_min else 1
    b_range = b_max - b_min if b_max != b_min else 1

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        r_extremity = max(r - r_min, r_max - r) / r_range
        g_extremity = max(g - g_min, g_max - g) / g_range
        b_extremity = max(b - b_min, b_max - b) / b_range

        score = r_extremity + g_extremity + b_extremity

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_zscore_outliers(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels that are statistical outliers using z-score."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    r_values = [p[0] for p in pixels]
    g_values = [p[1] for p in pixels]
    b_values = [p[2] for p in pixels]

    r_mean, g_mean, b_mean = mean(r_values), mean(g_values), mean(b_values)

    r_std = stdev(r_values) if len(r_values) > 1 else 1
    g_std = stdev(g_values) if len(g_values) > 1 else 1
    b_std = stdev(b_values) if len(b_values) > 1 else 1

    r_std = r_std if r_std > 0 else 1
    g_std = g_std if g_std > 0 else 1
    b_std = b_std if b_std > 0 else 1

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        r_z = abs(r - r_mean) / r_std
        g_z = abs(g - g_mean) / g_std
        b_z = abs(b - b_mean) / b_std

        score = sqrt(r_z**2 + g_z**2 + b_z**2)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_isolated_colors(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with rare colors that appear infrequently."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    bin_size = 16

    def quantize(color: tuple[int, int, int]) -> tuple[int, int, int]:
        return (color[0] // bin_size, color[1] // bin_size, color[2] // bin_size)

    color_counts: dict[tuple[int, int, int], int] = {}
    for pixel in pixels:
        q = quantize(pixel)
        color_counts[q] = color_counts.get(q, 0) + 1

    total_pixels = len(pixels)
    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        q = quantize((r, g, b))
        frequency = color_counts[q] / total_pixels
        score = 1.0 / (frequency + 1e-10)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_local_contrast(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels that differ significantly from their neighbors."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    def get_pixel(px: int, py: int) -> tuple[int, int, int]:
        px = max(0, min(width - 1, px))
        py = max(0, min(height - 1, py))
        idx = py * width + px
        return pixels[idx]

    def get_neighbor_average(cx: int, cy: int) -> tuple[float, float, float]:
        r_sum, g_sum, b_sum = 0, 0, 0
        neighbor_count = 0

        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < width and 0 <= ny < height:
                    nr, ng, nb = get_pixel(nx, ny)
                    r_sum += nr
                    g_sum += ng
                    b_sum += nb
                    neighbor_count += 1

        if neighbor_count == 0:
            return (0.0, 0.0, 0.0)

        return (r_sum / neighbor_count, g_sum / neighbor_count, b_sum / neighbor_count)

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        avg_r, avg_g, avg_b = get_neighbor_average(x, y)
        score = sqrt((r - avg_r) ** 2 + (g - avg_g) ** 2 + (b - avg_b) ** 2)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_color_distance(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels farthest from the image's mean color."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    r_values = [p[0] for p in pixels]
    g_values = [p[1] for p in pixels]
    b_values = [p[2] for p in pixels]

    mean_r = mean(r_values)
    mean_g = mean(g_values)
    mean_b = mean(b_values)

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        score = sqrt((r - mean_r) ** 2 + (g - mean_g) ** 2 + (b - mean_b) ** 2)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_saturation_outliers(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with unusual saturation levels."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    def get_saturation(r: int, g: int, b: int) -> float:
        max_c = max(r, g, b)
        min_c = min(r, g, b)
        if max_c == 0:
            return 0.0
        return (max_c - min_c) / max_c

    saturations = [get_saturation(*p) for p in pixels]
    mean_sat = mean(saturations)
    std_sat = stdev(saturations) if len(saturations) > 1 else 1
    std_sat = std_sat if std_sat > 0 else 1

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        sat = get_saturation(r, g, b)
        score = abs(sat - mean_sat) / std_sat

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_hue_outliers(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with unusual hue values in HSV color space."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    def rgb_to_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:
        r_norm, g_norm, b_norm = r / 255.0, g / 255.0, b / 255.0
        max_c = max(r_norm, g_norm, b_norm)
        min_c = min(r_norm, g_norm, b_norm)
        diff = max_c - min_c

        v = max_c
        s = 0.0 if max_c == 0 else diff / max_c
        h = 0.0
        if diff != 0:
            if max_c == r_norm:
                h = 60.0 * (((g_norm - b_norm) / diff) % 6)
            elif max_c == g_norm:
                h = 60.0 * (((b_norm - r_norm) / diff) + 2)
            else:
                h = 60.0 * (((r_norm - g_norm) / diff) + 4)

        return (h, s, v)

    hsv_pixels = [rgb_to_hsv(*p) for p in pixels]

    min_saturation = 0.15
    saturated_hues = [h for h, s, v in hsv_pixels if s >= min_saturation]

    if not saturated_hues:
        return find_color_distance(img, count)

    sin_sum = sum(math.sin(math.radians(h)) for h in saturated_hues)
    cos_sum = sum(math.cos(math.radians(h)) for h in saturated_hues)
    mean_hue = math.degrees(math.atan2(sin_sum, cos_sum)) % 360

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        h, s, v = hsv_pixels[i]

        hue_diff = abs(h - mean_hue)
        if hue_diff > 180:
            hue_diff = 360 - hue_diff

        brightness_factor = 1.0 + abs(v - 0.5)
        score = (hue_diff / 180.0) * s * brightness_factor

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_luminance_outliers(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with unusual luminance (brightness) levels."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    def get_luminance(r: int, g: int, b: int) -> float:
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    luminances = [get_luminance(*p) for p in pixels]
    mean_lum = mean(luminances)
    std_lum = stdev(luminances) if len(luminances) > 1 else 1
    std_lum = std_lum if std_lum > 0 else 1

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        lum = luminances[i]
        score = abs(lum - mean_lum) / std_lum

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_gradient_anomalies(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels at sharp edges using gradient magnitude."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels or width < 3 or height < 3:
        return []

    def get_pixel(px: int, py: int) -> tuple[int, int, int]:
        px = max(0, min(width - 1, px))
        py = max(0, min(height - 1, py))
        idx = py * width + px
        return pixels[idx]

    def get_luminance(r: int, g: int, b: int) -> float:
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        if x == 0 or x == width - 1 or y == 0 or y == height - 1:
            results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=0.0))
            continue

        p00 = get_luminance(*get_pixel(x - 1, y - 1))
        p01 = get_luminance(*get_pixel(x, y - 1))
        p02 = get_luminance(*get_pixel(x + 1, y - 1))
        p10 = get_luminance(*get_pixel(x - 1, y))
        p12 = get_luminance(*get_pixel(x + 1, y))
        p20 = get_luminance(*get_pixel(x - 1, y + 1))
        p21 = get_luminance(*get_pixel(x, y + 1))
        p22 = get_luminance(*get_pixel(x + 1, y + 1))

        gx = (-p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22)
        gy = (-p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22)

        gradient_mag = sqrt(gx * gx + gy * gy)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=gradient_mag))

    return _deduplicate_results(results, count)


def find_combined_anomalies(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find anomalies using a multi-factor scoring approach."""
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    # Z-score component
    r_values = [p[0] for p in pixels]
    g_values = [p[1] for p in pixels]
    b_values = [p[2] for p in pixels]

    r_mean, g_mean, b_mean = mean(r_values), mean(g_values), mean(b_values)
    r_std = stdev(r_values) if len(r_values) > 1 else 1
    g_std = stdev(g_values) if len(g_values) > 1 else 1
    b_std = stdev(b_values) if len(b_values) > 1 else 1
    r_std = r_std if r_std > 0 else 1
    g_std = g_std if g_std > 0 else 1
    b_std = b_std if b_std > 0 else 1

    # Isolation component
    bin_size = 16

    def quantize(color: tuple[int, int, int]) -> tuple[int, int, int]:
        return (color[0] // bin_size, color[1] // bin_size, color[2] // bin_size)

    color_counts: dict[tuple[int, int, int], int] = {}
    for pixel in pixels:
        q = quantize(pixel)
        color_counts[q] = color_counts.get(q, 0) + 1
    total_pixels = len(pixels)

    # Local contrast helper
    def get_pixel(px: int, py: int) -> tuple[int, int, int]:
        px = max(0, min(width - 1, px))
        py = max(0, min(height - 1, py))
        idx = py * width + px
        return pixels[idx]

    def get_neighbor_average(cx: int, cy: int) -> tuple[float, float, float]:
        r_sum, g_sum, b_sum = 0, 0, 0
        neighbor_count = 0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < width and 0 <= ny < height:
                    nr, ng, nb = get_pixel(nx, ny)
                    r_sum += nr
                    g_sum += ng
                    b_sum += nb
                    neighbor_count += 1
        if neighbor_count == 0:
            return (0.0, 0.0, 0.0)
        return (r_sum / neighbor_count, g_sum / neighbor_count, b_sum / neighbor_count)

    # Calculate all scores
    zscore_scores: list[float] = []
    contrast_scores: list[float] = []
    isolation_scores: list[float] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        r_z = abs(r - r_mean) / r_std
        g_z = abs(g - g_mean) / g_std
        b_z = abs(b - b_mean) / b_std
        zscore = sqrt(r_z**2 + g_z**2 + b_z**2)
        zscore_scores.append(zscore)

        avg_r, avg_g, avg_b = get_neighbor_average(x, y)
        contrast = sqrt((r - avg_r) ** 2 + (g - avg_g) ** 2 + (b - avg_b) ** 2)
        contrast_scores.append(contrast)

        q = quantize((r, g, b))
        frequency = color_counts[q] / total_pixels
        isolation = 1.0 / (frequency + 1e-10)
        isolation_scores.append(isolation)

    # Normalize scores
    def normalize(scores: list[float]) -> list[float]:
        min_s = min(scores)
        max_s = max(scores)
        range_s = max_s - min_s if max_s != min_s else 1
        return [(s - min_s) / range_s for s in scores]

    zscore_norm = normalize(zscore_scores)
    contrast_norm = normalize(contrast_scores)
    isolation_norm = normalize(isolation_scores)

    w_zscore = 0.4
    w_contrast = 0.35
    w_isolation = 0.25

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        combined_score = (
            w_zscore * zscore_norm[i]
            + w_contrast * contrast_norm[i]
            + w_isolation * isolation_norm[i]
        )

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=combined_score))

    return _deduplicate_results(results, count)


# Mapping of algorithms to their functions
ALGORITHM_FUNCTIONS: dict[
    Algorithm, Callable[[Image.Image, int], list[AnomalyResult]]
] = {
    Algorithm.EXTREME: find_extreme_pixels,
    Algorithm.ZSCORE: find_zscore_outliers,
    Algorithm.ISOLATION: find_isolated_colors,
    Algorithm.LOCAL_CONTRAST: find_local_contrast,
    Algorithm.COLOR_DISTANCE: find_color_distance,
    Algorithm.SATURATION: find_saturation_outliers,
    Algorithm.HUE: find_hue_outliers,
    Algorithm.LUMINANCE: find_luminance_outliers,
    Algorithm.GRADIENT: find_gradient_anomalies,
    Algorithm.COMBINED: find_combined_anomalies,
}


def find_anomalies(
    img: Image.Image,
    count: int = 10,
    algorithm: Algorithm = Algorithm.ZSCORE,
) -> list[AnomalyResult]:
    """Find anomalous pixels using the specified algorithm."""
    func = ALGORITHM_FUNCTIONS[algorithm]
    return func(img, count)


# --- Image Annotation ---


def draw_circle(img: Image.Image, x: int, y: int) -> Image.Image:
    """Draw a circle around the specified coordinates."""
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


def draw_circles(img: Image.Image, points: list[tuple[int, int]]) -> Image.Image:
    """Draw circles around all specified coordinates."""
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)

    for x, y in points:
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
    """Generate output filename: <original-name>-<algorithm>-<x>-<y>.<ext>"""
    stem = original_path.stem
    suffix = original_path.suffix
    parent = original_path.parent

    return parent / f"{stem}-{algorithm}-{x}-{y}{suffix}"


def generate_summary_output_path(original_path: Path, algorithm: str) -> Path:
    """Generate output filename for summary: <original-name>-<algorithm>.<ext>"""
    stem = original_path.stem
    suffix = original_path.suffix
    parent = original_path.parent

    return parent / f"{stem}-{algorithm}{suffix}"


def save_annotated_image(
    img: Image.Image,
    anomaly: AnomalyResult,
    original_path: Path,
    algorithm: str,
) -> Path:
    """Save an annotated image with a circle around the anomaly."""
    annotated = draw_circle(img, anomaly.x, anomaly.y)
    output_path = generate_output_path(original_path, algorithm, anomaly.x, anomaly.y)

    if original_path.suffix.lower() in {".jpg", ".jpeg"}:
        annotated.save(output_path, "JPEG", quality=95)
    elif original_path.suffix.lower() == ".webp":
        annotated.save(output_path, "WEBP", quality=95)
    else:
        annotated.save(output_path, "PNG")

    return output_path


def save_summary_image(
    img: Image.Image,
    points: list[tuple[int, int]],
    original_path: Path,
    algorithm: str,
) -> Path:
    """Save a summary image with circles around all anomalies."""
    annotated = draw_circles(img, points)
    output_path = generate_summary_output_path(original_path, algorithm)

    if original_path.suffix.lower() in {".jpg", ".jpeg"}:
        annotated.save(output_path, "JPEG", quality=95)
    elif original_path.suffix.lower() == ".webp":
        annotated.save(output_path, "WEBP", quality=95)
    else:
        annotated.save(output_path, "PNG")

    return output_path


# --- CLI ---


def list_algorithms() -> None:
    """Print available algorithms and exit."""
    click.echo("Available anomaly detection algorithms:")
    click.echo()
    for algo in Algorithm:
        desc = ALGORITHM_DESCRIPTIONS.get(algo, "No description")
        click.echo(f"  {algo.value:<16} - {desc}")
    click.echo()
    click.echo("Recommendations:")
    click.echo("  - Use 'zscore' (default) for general-purpose anomaly detection")
    click.echo("  - Use 'combined' for robust multi-factor detection")
    click.echo("  - Use 'local_contrast' to find pixels that stand out from surroundings")
    click.echo("  - Use 'isolation' to find rare/unique colors")
    click.echo("  - Use 'gradient' to find sharp edges")
    click.echo("  - Avoid 'extreme' as it tends to find white/black pixels")


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("image", type=click.Path(exists=True, path_type=Path), required=False)
@click.option(
    "-n",
    "--count",
    default=10,
    show_default=True,
    help="Number of anomalous pixels to find.",
)
@click.option(
    "-a",
    "--algorithm",
    type=click.Choice([a.value for a in Algorithm], case_sensitive=False),
    default="zscore",
    show_default=True,
    help="Detection algorithm to use.",
)
@click.option(
    "--list-algorithms",
    "list_algorithms_flag",
    is_flag=True,
    help="List available algorithms and exit.",
)
@click.option(
    "--all-algorithms",
    "all_algorithms_flag",
    is_flag=True,
    help="Run all algorithms and save results for each.",
)
def main(
    image: Path | None,
    count: int,
    algorithm: str,
    list_algorithms_flag: bool,
    all_algorithms_flag: bool,
) -> None:
    """Find anomalous pixels in images by color analysis.

    IMAGE is the path to the image file (.jpg, .jpeg, .webp, .png).

    Use --list-algorithms to see all available detection methods.
    """
    if list_algorithms_flag:
        list_algorithms()
        return

    if image is None:
        raise click.ClickException("Missing argument 'IMAGE'. Use -h for help.")

    try:
        img = load_image(image)
    except (FileNotFoundError, ValueError) as e:
        raise click.ClickException(str(e))

    click.echo(f"Analyzing {image} ({img.width}x{img.height})...")

    if all_algorithms_flag:
        total_saved = 0
        all_points: set[tuple[int, int]] = set()
        for algo in Algorithm:
            click.echo(f"\nUsing algorithm: {algo.value} - {ALGORITHM_DESCRIPTIONS[algo]}")
            anomalies = find_anomalies(img, count=count, algorithm=algo)

            if not anomalies:
                click.echo("  No anomalies found.")
                continue

            click.echo(f"  Found {len(anomalies)} anomalous pixels:")
            for i, anomaly in enumerate(anomalies, 1):
                output_path = save_annotated_image(img, anomaly, image, algo.value)
                all_points.add((anomaly.x, anomaly.y))
                click.echo(
                    f"    {i:2d}. ({anomaly.x:4d}, {anomaly.y:4d}) "
                    f"RGB({anomaly.r:3d}, {anomaly.g:3d}, {anomaly.b:3d}) "
                    f"score={anomaly.score:.3f} -> {output_path.name}"
                )
            total_saved += len(anomalies)

        # Generate summary image with all anomalous points
        if all_points:
            summary_path = save_summary_image(img, list(all_points), image, "all")
            click.echo()
            click.echo(
                f"Summary image with {len(all_points)} unique anomalies: {summary_path.name}"
            )

        click.echo()
        click.echo(f"Saved {total_saved} annotated images across all algorithms.")
        return

    algo = Algorithm(algorithm.lower())
    click.echo(f"Using algorithm: {algo.value}")

    anomalies = find_anomalies(img, count=count, algorithm=algo)

    if not anomalies:
        click.echo("No anomalies found.")
        return

    click.echo(f"Found {len(anomalies)} anomalous pixels:")
    click.echo()

    for i, anomaly in enumerate(anomalies, 1):
        output_path = save_annotated_image(img, anomaly, image, algo.value)
        click.echo(
            f"  {i:2d}. ({anomaly.x:4d}, {anomaly.y:4d}) "
            f"RGB({anomaly.r:3d}, {anomaly.g:3d}, {anomaly.b:3d}) "
            f"score={anomaly.score:.3f} -> {output_path.name}"
        )

    click.echo()
    click.echo(f"Saved {len(anomalies)} annotated images.")


if __name__ == "__main__":
    main()
