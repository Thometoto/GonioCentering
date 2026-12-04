# GonioCentering

GonioCentering estimates the rotation center of a goniometer by tracking a sample as the χ axis rotates. It was developed for the FluoX setup, where a Basler camera observes a small fragment mounted inside a ring.

The example runs on recorded images, so you can try it without a camera or a motor.

## How it works

The script starts with the image closest to χ = 0°. It looks for the fragment inside the ring, near the horizontal centerline of the image. If automatic detection fails, click inside the fragment to select it.

SAM 2.1 then tracks the fragment across the selected views. For each successful detection, the script measures the center of the segmentation mask in pixels. It fits the horizontal and vertical positions as a function of χ to estimate the center of rotation.

The script starts with five views. If there are too few detections or the fit is inconsistent, it tries additional images from the folder, one at a time, until it finds a reliable center or runs out of images.

## Installation

The project was developed with Python 3.12. To set up the CPU environment on Windows, run these commands from the repository folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.1 numpy pillow matplotlib
```

The pretrained model is loaded from `models/sam2.1-hiera-small/`. After cloning the repository, run `git lfs pull` to retrieve the model weights. Once the dependencies and weights are installed, the analysis runs offline.

## Run the example

```powershell
python scan_from_folder.py
```

By default, the script reads `chi_20261201_142901_22zroiw5/`. This scan contains 33 images recorded from −160° to +160° in 10° steps. The first five views used for analysis are −160°, −80°, 0°, +80° and +160°.

The console prints the positions measured in each analyzed view and the estimated rotation center in pixels. The final plot shows three markers on the reference image:

- **Green outline** — the fragment segmented by SAM.
- **Green dot** — the center of the fragment at the reference angle.
- **Orange cross** — the estimated center of rotation across the scan.

## Use your own images

Place your images in a folder with an `angles.csv` file. The script reads two columns: `readback_deg`, the measured χ angle in degrees, and `image`, the filename relative to that folder. Additional columns are ignored.

```csv
readback_deg,image
-160.0,frame_01.png
-80.0,frame_02.png
0.0,frame_03.png
80.0,frame_04.png
160.0,frame_05.png
```

Set `folder` at the bottom of `scan_from_folder.py` to your folder name. Use images with the same resolution and camera framing throughout the scan. The fit requires at least four successful detections distributed around the rotation.

## Model

This project uses Meta’s pretrained [SAM 2.1 Hiera Small](https://huggingface.co/facebook/sam2.1-hiera-small) through Hugging Face Transformers.