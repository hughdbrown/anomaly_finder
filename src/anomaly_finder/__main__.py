"""CLI entry point for the image anomaly finder."""

import argparse
import sys
from pathlib import Path

from .annotator import save_annotated_image
from .detector import (
    ALGORITHM_DESCRIPTIONS,
    Algorithm,
    find_anomalies,
)
from .loader import load_image


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    # Build algorithm help text
    algo_help_lines = ["Detection algorithm to use (default: zscore)"]
    for algo in Algorithm:
        algo_help_lines.append(f"  {algo.value}: {ALGORITHM_DESCRIPTIONS[algo]}")
    algo_help = "\n".join(algo_help_lines)

    parser = argparse.ArgumentParser(
        prog="anomaly-finder",
        description="Find anomalous pixels in images by color extremity",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to the image file (.jpg, .jpeg, .webp, .png)",
    )
    parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=10,
        help="Number of anomalous pixels to find (default: 10)",
    )
    parser.add_argument(
        "-a",
        "--algorithm",
        type=str,
        choices=Algorithm.choices(),
        default="zscore",
        help=algo_help,
    )
    parser.add_argument(
        "--list-algorithms",
        action="store_true",
        help="List available algorithms and exit",
    )
    parser.add_argument(
        "--all-algorithms",
        action="store_true",
        help="Run all algorithms and save results for each",
    )
    return parser.parse_args()


def list_algorithms() -> None:
    """Print available algorithms with descriptions."""
    print("Available anomaly detection algorithms:\n")
    for algo in Algorithm:
        print(f"  {algo.value:15s} - {ALGORITHM_DESCRIPTIONS[algo]}")
    print()
    print("Recommendations:")
    print("  - zscore: Best general-purpose algorithm for finding unusual colors")
    print("  - isolation: Good for finding unique/rare color spots")
    print("  - local_contrast: Good for finding pixels that stand out from surroundings")
    print("  - color_distance: Good for finding colors different from image average")
    print("  - saturation: Good for finding unusually vivid or dull pixels")
    print("  - extreme: Original algorithm (often finds white/black pixels)")


def run_algorithm(
    img: "Image.Image",
    image_path: "Path",
    algorithm: Algorithm,
    count: int,
) -> int:
    """Run a single algorithm and save results.

    Args:
        img: PIL Image to analyze
        image_path: Path to the original image file
        algorithm: Algorithm to use
        count: Number of anomalies to find

    Returns:
        Number of anomalies found and saved
    """
    anomalies = find_anomalies(img, count=count, algorithm=algorithm)

    if not anomalies:
        return 0

    for anomaly in anomalies:
        save_annotated_image(img, anomaly, image_path, algorithm.value)

    return len(anomalies)


def main() -> int:
    """Main entry point."""
    args = parse_args()

    if args.list_algorithms:
        list_algorithms()
        return 0

    try:
        img = load_image(args.image)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"Analyzing {args.image} ({img.width}x{img.height})...")

    if args.all_algorithms:
        total_saved = 0
        for algorithm in Algorithm:
            print(f"\nUsing algorithm: {algorithm.value} - {ALGORITHM_DESCRIPTIONS[algorithm]}")
            anomalies = find_anomalies(img, count=args.count, algorithm=algorithm)

            if not anomalies:
                print("  No anomalies found.")
                continue

            print(f"  Found {len(anomalies)} anomalous pixels:")
            for i, anomaly in enumerate(anomalies, 1):
                output_path = save_annotated_image(
                    img, anomaly, args.image, algorithm.value
                )
                print(
                    f"    {i:2d}. ({anomaly.x:4d}, {anomaly.y:4d}) "
                    f"RGB({anomaly.r:3d}, {anomaly.g:3d}, {anomaly.b:3d}) "
                    f"score={anomaly.score:.3f} -> {output_path.name}"
                )
            total_saved += len(anomalies)

        print()
        print(f"Saved {total_saved} annotated images across all algorithms.")
        return 0

    algorithm = Algorithm.from_string(args.algorithm)
    print(f"Using algorithm: {algorithm.value} - {ALGORITHM_DESCRIPTIONS[algorithm]}")

    anomalies = find_anomalies(img, count=args.count, algorithm=algorithm)

    if not anomalies:
        print("No anomalies found.")
        return 0

    print(f"Found {len(anomalies)} anomalous pixels:")
    print()

    for i, anomaly in enumerate(anomalies, 1):
        output_path = save_annotated_image(img, anomaly, args.image, algorithm.value)
        print(
            f"  {i:2d}. ({anomaly.x:4d}, {anomaly.y:4d}) "
            f"RGB({anomaly.r:3d}, {anomaly.g:3d}, {anomaly.b:3d}) "
            f"score={anomaly.score:.3f} -> {output_path.name}"
        )

    print()
    print(f"Saved {len(anomalies)} annotated images.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
