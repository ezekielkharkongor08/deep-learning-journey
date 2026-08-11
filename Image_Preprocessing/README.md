# Image Preprocessing (`Image_Preprocessing`)

**Focus:** Core computer vision preprocessing operations in **OpenCV (`cv2`)** and **NumPy**—building intuition for image arrays, color channels, spatial transformations, and region-of-interest extraction before feeding images into neural networks.

## Key Skills Demonstrated
- **Image I/O & Array Manipulation:** Loading, inspecting, slicing, and exporting image tensors via NumPy and OpenCV.
- **Color Space & Channel Engineering:** BGR-to-grayscale conversion and isolating/zeroing individual color channels.
- **Geometric Transformations:** Fixed and aspect-ratio-preserving resizing, cropping, and multi-axis flipping.

## Folder Structure

```text
Image_Preprocessing/
├── data/
│   ├── anime.png
│   ├── anime_small.png
│   └── Capybara.png
├── notebooks/
│   ├── readimage.ipynb
│   ├── resize_image.ipynb
│   ├── converting_to_grayscale.ipynb
│   ├── cropping.ipynb
│   ├── flipping.ipynb
│   ├── removing_channels.ipynb
│   └── Drawing_shapes_Text_on_images.ipynb
└── README.md
```

## Notebooks Breakdown

| Notebook | Technique | What Was Built / Learned |
| :--- | :--- | :--- |
| [readimage.ipynb](notebooks/readimage.ipynb) | **Image I/O** | Loads `../data/Capybara.png` with `cv2.imread()` and renders it in an OpenCV display window. |
| [resize_image.ipynb](notebooks/resize_image.ipynb) | **Spatial Resizing** | Resizes `../data/Capybara.png` to fixed (`512x512`) and proportional (`shape // 2`) dimensions. |
| [converting_to_grayscale.ipynb](notebooks/converting_to_grayscale.ipynb) | **Color Space Conversion** | Converts `../data/anime.png` from BGR to single-channel grayscale (`cv2.COLOR_BGR2GRAY`). |
| [cropping.ipynb](notebooks/cropping.ipynb) | **ROI Cropping** | Uses NumPy array slicing to crop `../data/anime.png` and writes `../data/anime_small.png`. |
| [flipping.ipynb](notebooks/flipping.ipynb) | **Data Augmentation Basics** | Applies vertical, horizontal, and combined axis flips to `../data/anime.png` via `cv2.flip()`. |
| [removing_channels.ipynb](notebooks/removing_channels.ipynb) | **Channel Manipulation** | Isolates and zeroes out Blue, Green, and Red channels on `../data/anime.png`. |
| [Drawing_shapes_Text_on_images.ipynb](notebooks/Drawing_shapes_Text_on_images.ipynb) | **Annotations** | Starter notebook for OpenCV shape and text overlay utilities. |
