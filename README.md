# Purpose
On 2026-01-12, many news agencies reported that a missing Italian amateur mountain climber who had been lost since September 2024 had been found by a combination of drones taking large numbers of photographs and an AI program that scanned the photos for color anomalies.

Unfortunately for readers, none of the news agencies identified the hard-to-find anomaly in the photos published. In an effort to find those anomalies in the published photos, I developed this python program with Claude.

# Webpages with photos of Nicola Ivaldo
https://www.yahoo.com/lifestyle/articles/ai-solves-mystery-missing-italian-165510815.html
https://www.bbc.com/future/article/20260108-how-ai-solved-the-mystery-of-a-missing-mountaineer

# Usage
```
Usage: anomaly_finder.py [OPTIONS] [IMAGE]

  Find anomalous pixels in images by color analysis.

  IMAGE is the path to the image file (.jpg, .jpeg, .webp, .png).

  Use --list-algorithms to see all available detection methods.

Options:
  -n, --count INTEGER             Number of anomalous pixels to find.
                                  [default: 10]
  -a, --algorithm [extreme|zscore|isolation|local_contrast|color_distance|saturation|hue|luminance|gradient|combined]
                                  Detection algorithm to use.  [default:
                                  zscore]
  --list-algorithms               List available algorithms and exit.
  --all-algorithms                Run all algorithms and save results for
                                  each.
  -h, --help                      Show this message and exit.
```
If you run with `--all-algorithms`, the code also generates a summary image that circles every point of interest identified by any algorithm.

# Result
After looking through hundreds of captures generated from [this page](https://www.bbc.com/future/article/20260108-how-ai-solved-the-mystery-of-a-missing-mountaineer), I still can't find the orange-red helmet that helped find Nicola Ivaldo.
