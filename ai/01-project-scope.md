# Description
Write a program in python that takes a digital image and finds the most anomalous parts of the image by color.

# Development stack
Use python. Select a suitable graphics processing library, perhaps:
- pillow

# Image types
The image type may be:
- .jpg, .jpeg
- .webp
- .png

# Algorithms
Consider these possibilities:
- find color average for image, extract red/green/blue portions of average, and scan for pixels that have highest sum of absolute deviation from average
- find pixels with lowest/highest red, green, and blue values

From these, select the 10 most extreme examples and do this:
- record the coordinates of the anomalous pixels
- for each pixel/coordinate:
- make a new image with a circle around the anomalous pixel
- save the image as `<original-name>-<x>-<y>.<original-file-extension>`
