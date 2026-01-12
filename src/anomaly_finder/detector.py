"""Anomaly detection algorithms for finding extreme pixels."""

from dataclasses import dataclass
from enum import Enum
from math import sqrt
from statistics import mean, stdev
from typing import Callable

from PIL import Image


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

    @classmethod
    def choices(cls) -> list[str]:
        """Return list of valid algorithm names."""
        return [a.value for a in cls]

    @classmethod
    def from_string(cls, name: str) -> "Algorithm":
        """Convert string to Algorithm enum."""
        try:
            return cls(name.lower())
        except ValueError:
            valid = ", ".join(cls.choices())
            raise ValueError(f"Unknown algorithm '{name}'. Valid: {valid}") from None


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


@dataclass
class AnomalyResult:
    """Result of anomaly detection for a single pixel."""

    x: int
    y: int
    r: int
    g: int
    b: int
    score: float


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
    """Find pixels with the most extreme color values.

    This algorithm scores each pixel based on how close its RGB values
    are to the global min/max values for each channel. Pixels that have
    values at or near the extremes score higher.

    Note: This often selects white or black pixels.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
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
    """Find pixels that are statistical outliers using z-score.

    This algorithm calculates the mean and standard deviation for each
    color channel, then scores pixels based on how many standard deviations
    they are from the mean. Higher scores indicate more unusual colors.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    r_values = [p[0] for p in pixels]
    g_values = [p[1] for p in pixels]
    b_values = [p[2] for p in pixels]

    r_mean, g_mean, b_mean = mean(r_values), mean(g_values), mean(b_values)

    # Use population stdev, fallback to 1 to avoid division by zero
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

        # Z-score: how many std devs from mean
        r_z = abs(r - r_mean) / r_std
        g_z = abs(g - g_mean) / g_std
        b_z = abs(b - b_mean) / b_std

        # Combined z-score (Euclidean distance in z-score space)
        score = sqrt(r_z**2 + g_z**2 + b_z**2)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_isolated_colors(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with rare colors that appear infrequently.

    This algorithm bins colors into buckets and scores pixels based on
    how rarely their color appears. Unique or rare colors score higher.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    # Quantize colors to reduce unique count (bin into 16 levels per channel)
    bin_size = 16

    def quantize(color: tuple[int, int, int]) -> tuple[int, int, int]:
        return (color[0] // bin_size, color[1] // bin_size, color[2] // bin_size)

    # Count color frequencies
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

        # Score is inverse of frequency (rare = high score)
        # Use log scale to handle wide range of frequencies
        score = 1.0 / (frequency + 1e-10)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_local_contrast(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels that differ significantly from their neighbors.

    This algorithm compares each pixel to the average of its surrounding
    pixels (3x3 neighborhood). Pixels that stand out from their local
    context score higher.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    def get_pixel(px: int, py: int) -> tuple[int, int, int]:
        """Get pixel at (px, py), clamping to image bounds."""
        px = max(0, min(width - 1, px))
        py = max(0, min(height - 1, py))
        idx = py * width + px
        return pixels[idx]

    def get_neighbor_average(cx: int, cy: int) -> tuple[float, float, float]:
        """Get average RGB of 3x3 neighborhood excluding center."""
        r_sum, g_sum, b_sum = 0, 0, 0
        neighbor_count = 0

        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue  # Skip center pixel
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

        # Euclidean distance from neighborhood average
        score = sqrt((r - avg_r) ** 2 + (g - avg_g) ** 2 + (b - avg_b) ** 2)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_color_distance(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels farthest from the image's mean color.

    This algorithm calculates the mean RGB color of the entire image,
    then scores pixels based on their Euclidean distance from that mean.
    Pixels with unusual colors compared to the overall image score higher.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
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

        # Euclidean distance from mean color
        score = sqrt((r - mean_r) ** 2 + (g - mean_g) ** 2 + (b - mean_b) ** 2)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_saturation_outliers(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with unusual saturation levels.

    This algorithm converts RGB to HSV-like saturation and scores pixels
    based on how different their saturation is from the image average.
    Both unusually saturated and unusually desaturated pixels score high.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    def get_saturation(r: int, g: int, b: int) -> float:
        """Calculate saturation (0-1) from RGB."""
        max_c = max(r, g, b)
        min_c = min(r, g, b)
        if max_c == 0:
            return 0.0
        return (max_c - min_c) / max_c

    # Calculate saturation for all pixels
    saturations = [get_saturation(*p) for p in pixels]
    mean_sat = mean(saturations)
    std_sat = stdev(saturations) if len(saturations) > 1 else 1
    std_sat = std_sat if std_sat > 0 else 1

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        sat = get_saturation(r, g, b)

        # Score based on deviation from mean saturation
        score = abs(sat - mean_sat) / std_sat

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_hue_outliers(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with unusual hue values in HSV color space.

    This algorithm converts RGB to HSV and scores pixels based on how
    different their hue is from the dominant hue in the image. Only
    considers pixels with sufficient saturation (to avoid noisy hue
    values from near-gray pixels).

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    def rgb_to_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:
        """Convert RGB (0-255) to HSV (h: 0-360, s: 0-1, v: 0-1)."""
        r_norm, g_norm, b_norm = r / 255.0, g / 255.0, b / 255.0
        max_c = max(r_norm, g_norm, b_norm)
        min_c = min(r_norm, g_norm, b_norm)
        diff = max_c - min_c

        # Value
        v = max_c

        # Saturation
        s = 0.0 if max_c == 0 else diff / max_c

        # Hue
        h = 0.0
        if diff != 0:
            if max_c == r_norm:
                h = 60.0 * (((g_norm - b_norm) / diff) % 6)
            elif max_c == g_norm:
                h = 60.0 * (((b_norm - r_norm) / diff) + 2)
            else:
                h = 60.0 * (((r_norm - g_norm) / diff) + 4)

        return (h, s, v)

    # Convert all pixels to HSV
    hsv_pixels = [rgb_to_hsv(*p) for p in pixels]

    # Filter to pixels with sufficient saturation for reliable hue
    min_saturation = 0.15
    saturated_hues = [h for h, s, v in hsv_pixels if s >= min_saturation]

    if not saturated_hues:
        # Fall back to color_distance if image is too desaturated
        return find_color_distance(img, count)

    # Calculate mean hue using circular statistics
    # (hue is circular: 0 and 360 are the same)
    import math
    sin_sum = sum(math.sin(math.radians(h)) for h in saturated_hues)
    cos_sum = sum(math.cos(math.radians(h)) for h in saturated_hues)
    mean_hue = math.degrees(math.atan2(sin_sum, cos_sum)) % 360

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        h, s, v = hsv_pixels[i]

        # Calculate circular hue difference
        hue_diff = abs(h - mean_hue)
        if hue_diff > 180:
            hue_diff = 360 - hue_diff

        # Weight by saturation (low saturation = unreliable hue)
        # Also consider very bright or very dark pixels as potential anomalies
        brightness_factor = 1.0 + abs(v - 0.5)
        score = (hue_diff / 180.0) * s * brightness_factor

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_luminance_outliers(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels with unusual luminance (brightness) levels.

    This algorithm calculates perceptual luminance using the standard
    formula and scores pixels based on how different their brightness
    is from the image average. Uses z-score for statistical outlier detection.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    def get_luminance(r: int, g: int, b: int) -> float:
        """Calculate perceptual luminance (ITU-R BT.709)."""
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    # Calculate luminance for all pixels
    luminances = [get_luminance(*p) for p in pixels]
    mean_lum = mean(luminances)
    std_lum = stdev(luminances) if len(luminances) > 1 else 1
    std_lum = std_lum if std_lum > 0 else 1

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        lum = luminances[i]

        # Z-score for luminance
        score = abs(lum - mean_lum) / std_lum

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=score))

    return _deduplicate_results(results, count)


def find_gradient_anomalies(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find pixels at sharp edges using gradient magnitude.

    This algorithm calculates the gradient (rate of change) at each pixel
    using Sobel-like operators. High gradient magnitude indicates edges
    or sudden color transitions, which can be anomalies in otherwise
    smooth regions.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels or width < 3 or height < 3:
        return []

    def get_pixel(px: int, py: int) -> tuple[int, int, int]:
        """Get pixel at (px, py), clamping to image bounds."""
        px = max(0, min(width - 1, px))
        py = max(0, min(height - 1, py))
        idx = py * width + px
        return pixels[idx]

    def get_luminance(r: int, g: int, b: int) -> float:
        """Calculate perceptual luminance."""
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    # Sobel kernels for gradient computation
    # Gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    # Gy = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]

    results: list[AnomalyResult] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        # Skip border pixels
        if x == 0 or x == width - 1 or y == 0 or y == height - 1:
            results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=0.0))
            continue

        # Get 3x3 neighborhood luminance values
        p00 = get_luminance(*get_pixel(x - 1, y - 1))
        p01 = get_luminance(*get_pixel(x, y - 1))
        p02 = get_luminance(*get_pixel(x + 1, y - 1))
        p10 = get_luminance(*get_pixel(x - 1, y))
        p12 = get_luminance(*get_pixel(x + 1, y))
        p20 = get_luminance(*get_pixel(x - 1, y + 1))
        p21 = get_luminance(*get_pixel(x, y + 1))
        p22 = get_luminance(*get_pixel(x + 1, y + 1))

        # Sobel gradient
        gx = (-p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22)
        gy = (-p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22)

        # Gradient magnitude
        gradient_mag = sqrt(gx * gx + gy * gy)

        results.append(AnomalyResult(x=x, y=y, r=r, g=g, b=b, score=gradient_mag))

    return _deduplicate_results(results, count)


def find_combined_anomalies(img: Image.Image, count: int = 10) -> list[AnomalyResult]:
    """Find anomalies using a multi-factor scoring approach.

    This algorithm combines multiple detection methods:
    - Z-score (statistical outliers)
    - Local contrast (differs from neighbors)
    - Isolation (rare colors)

    Each factor is normalized and weighted to produce a combined score.
    This approach is more robust than single-method detection.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    width, height = img.size
    pixels = list(img.get_flattened_data())

    if not pixels:
        return []

    # --- Calculate z-score component ---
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

    # --- Calculate isolation component (color frequency) ---
    bin_size = 16

    def quantize(color: tuple[int, int, int]) -> tuple[int, int, int]:
        return (color[0] // bin_size, color[1] // bin_size, color[2] // bin_size)

    color_counts: dict[tuple[int, int, int], int] = {}
    for pixel in pixels:
        q = quantize(pixel)
        color_counts[q] = color_counts.get(q, 0) + 1
    total_pixels = len(pixels)

    # --- Helper for local contrast ---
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

    # --- Calculate all scores ---
    zscore_scores: list[float] = []
    contrast_scores: list[float] = []
    isolation_scores: list[float] = []

    for i, (r, g, b) in enumerate(pixels):
        x = i % width
        y = i // width

        # Z-score
        r_z = abs(r - r_mean) / r_std
        g_z = abs(g - g_mean) / g_std
        b_z = abs(b - b_mean) / b_std
        zscore = sqrt(r_z**2 + g_z**2 + b_z**2)
        zscore_scores.append(zscore)

        # Local contrast
        avg_r, avg_g, avg_b = get_neighbor_average(x, y)
        contrast = sqrt((r - avg_r) ** 2 + (g - avg_g) ** 2 + (b - avg_b) ** 2)
        contrast_scores.append(contrast)

        # Isolation
        q = quantize((r, g, b))
        frequency = color_counts[q] / total_pixels
        isolation = 1.0 / (frequency + 1e-10)
        isolation_scores.append(isolation)

    # --- Normalize scores to 0-1 range ---
    def normalize(scores: list[float]) -> list[float]:
        min_s = min(scores)
        max_s = max(scores)
        range_s = max_s - min_s if max_s != min_s else 1
        return [(s - min_s) / range_s for s in scores]

    zscore_norm = normalize(zscore_scores)
    contrast_norm = normalize(contrast_scores)
    isolation_norm = normalize(isolation_scores)

    # --- Combine with weights ---
    # Weight z-score highest (global statistical outliers)
    # Then local contrast (local anomalies)
    # Then isolation (rare colors)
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
    """Find anomalous pixels using the specified algorithm.

    Args:
        img: PIL Image in RGB mode
        count: Number of anomalous pixels to return
        algorithm: Detection algorithm to use

    Returns:
        List of AnomalyResult objects sorted by score (highest first)
    """
    func = ALGORITHM_FUNCTIONS[algorithm]
    return func(img, count)
