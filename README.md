# Image Processing Project

A desktop application for the image processing techniques from the labs, written in Python with Tkinter. It loads an image and applies each operation from its own page, showing the original and the result side by side, with histograms where they help.

## Techniques
- Image basics: grayscale conversion, RGB channel split, thresholding to a binary image
- Point operations: addition, subtraction, multiplication, division, complement and brightness
- Histogram processing: histogram, histogram stretching, image addition and weighted blending
- Filters: mean, median, minimum and maximum filters; convolution with sharpen, Laplacian, Sobel X and Sobel Y kernels; average and Gaussian smoothing
- Image restoration: adding salt & pepper noise and removing it with a median filter
- Morphology: dilation, erosion, opening and closing on a binary image
- Segmentation: Otsu thresholding and Floyd-Steinberg dithering

## Requirements
- Python 3
- numpy, matplotlib and scikit-image (see `requirements.txt`). Tkinter ships with Python.

## Run
```
pip install -r requirements.txt
python image_processing_project.py
```
Press **Load Image**, choose a page from the list on the left, then press a button. Some operations (blending) also use **Load 2nd Image**, and **Use Result as Input** feeds the last result back in.

## Files
- `image_processing_project.py`: Part 1 is the processing functions (plain NumPy, no GUI), Part 2 is the Tkinter GUI whose buttons call them.
- `requirements.txt`: the packages to install.

## Note
The processing functions are separate from the GUI: each one takes an image array and returns a new one, so they can be imported and used on their own.
