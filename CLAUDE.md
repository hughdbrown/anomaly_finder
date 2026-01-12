# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Image anomaly finder - detects anomalous pixels in images by color analysis. Supports .jpg, .jpeg, .webp, and .png formats.

## Commands

### Running the Application

**Standalone script (with uv):**
```bash
uv run anomaly_finder.py <image_path> -n <count>
uv run anomaly_finder.py image.jpg -h  # show help
```

**Installed package:**
```bash
pip install -e .
anomaly-finder <image_path> -n <count> -a <algorithm>
anomaly-finder --list-algorithms  # show available algorithms
```

### Development

```bash
uv sync                    # install dependencies
uv run python -m anomaly_finder <image_path>  # run as module
```

## Architecture

The codebase has two entry points:

1. **`anomaly_finder.py`** - Standalone single-file script using Click CLI. Contains all functionality in one file for `uv run` usage. Uses only the "extreme" algorithm.

2. **`src/anomaly_finder/`** - Installable package using argparse CLI with multiple detection algorithms.

### Package Structure (src/anomaly_finder/)

- **`__main__.py`** - CLI entry point, argument parsing, orchestrates the workflow
- **`detector.py`** - Core detection algorithms (Algorithm enum, ALGORITHM_FUNCTIONS dispatch table, six detection functions)
- **`loader.py`** - Image loading and validation
- **`annotator.py`** - Drawing circles on images and saving annotated outputs

### Detection Algorithms

All algorithms return `list[AnomalyResult]` sorted by score (highest first):

- `zscore` (default) - Statistical outliers using z-score deviation
- `extreme` - Pixels near min/max RGB values (often finds white/black)
- `isolation` - Rare colors that appear infrequently (color frequency binning)
- `local_contrast` - Pixels differing from 3x3 neighborhood average
- `color_distance` - Euclidean distance from image's mean color
- `saturation` - Unusual saturation levels (HSV-like)

### Output

For each anomaly found, saves `<original-name>-<x>-<y>.<ext>` with a red circle annotation.
