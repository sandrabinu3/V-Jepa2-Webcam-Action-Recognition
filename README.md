# V-JEPA2 Webcam Action Recognition

This project runs a live webcam demo that uses the Hugging Face V-JEPA2 video model to classify actions in real time from a webcam stream.

The script is implemented in `vjepa2_webcam.py` and uses OpenCV for webcam capture and overlay display, while `transformers` handles the V-JEPA2 model and preprocessing.

## Features

- Live webcam capture
- Real-time sliding-window action inference
- GPU acceleration when CUDA is available
- On-screen FPS and live prediction overlay
- Press `Q` to quit
- Press `S` to save a screenshot of the current frame

## Model

The demo loads:

- `facebook/vjepa2-vitl-fpc16-256-ssv2`

This model is a V-JEPA2 video classification model trained for action recognition. The script expects a 16-frame clip and resizes each frame to 256x256 for inference.

## Requirements

- Python 3.10+
- Windows, Linux, or macOS support (the script includes Windows webcam backend fallbacks)
- CUDA-capable GPU recommended for better performance
- Webcam connected to the machine

## Python environment

A virtual environment is already included in this workspace:

- `vjepa.venv`

On Windows, activate it with:

```powershell
vjepa.venv\Scripts\Activate.ps1
```

Or use the environment's Python executable directly:

```powershell
vjepa.venv\Scripts\python.exe vjepa2_webcam.py
```

## Install dependencies

If you need to recreate the environment manually, install the main packages:

```powershell
pip install torch torchvision opencv-python transformers numpy
```

The project is already configured to use PyTorch and the Hugging Face `transformers` library.

## Run the demo

From the project root:

```powershell
python vjepa2_webcam.py
```

If using the virtual environment:

```powershell
vjepa.venv\Scripts\python.exe vjepa2_webcam.py
```

## How it works

1. The script opens a webcam and tries common index/backend combinations.
2. Frames are converted from BGR to RGB and resized.
3. A queue stores the latest 16 frames.
4. Every 8 new frames, the buffered clip is passed to the V-JEPA2 processor and model.
5. The top predicted action label and confidence are shown on the live video.

## Controls

- `Q` — quit the application
- `S` — save the current frame as a PNG image in the project directory

## Notes

- The model downloads from Hugging Face on first run, so an internet connection is required the first time.
- The script prints GPU status on startup to confirm whether CUDA is available.
- If the webcam is not detected, the script tries several OpenCV camera backends and indices before failing.

## Troubleshooting

### Webcam not opening

- Check whether another application is using the webcam.
- Try plugging the webcam into a different USB port.
- Confirm the camera index is available by adjusting the camera indices in the script.

### CUDA not detected

- Verify that your PyTorch build matches your NVIDIA driver and CUDA installation.
- The script will automatically fall back to CPU if CUDA is unavailable.

### Slow inference

- Use a GPU if available.
- Reduce frame processing frequency by increasing the stride in the script.
- Lower the input resolution if needed.

## Project files

- `vjepa2_webcam.py` — main webcam inference application
- `vjepa.venv/` — local Python virtual environment

## License

This project does not include a license file. Please check the upstream model and dependency licenses before using it in a production or commercial context.
