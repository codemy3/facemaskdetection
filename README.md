# FaceMaskDetection

A Python-based face mask detection project using TensorFlow/Keras and OpenCV. The project trains a deep learning model to classify people wearing masks vs not wearing masks and provides a real-time webcam demo.

## Features

- Image dataset structure: `dataset/with_mask`, `dataset/without_mask`
- CNN model architecture saved in `mask_detector_model.h5`
- Training and evaluation pipeline in `facemaskdetection.py`
- Real-time webcam demo in `demo_webcam.py`

## Requirements

- Python 3.8+
- tensorflow
- opencv-python
- numpy
- imutils
- scikit-learn

## Setup

1. Create and activate virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate
   ```

2. Install dependencies

   ```powershell
   pip install -r requirements.txt
   ```

3. Ensure your dataset is in:

   - `dataset/with_mask`
   - `dataset/without_mask`

## Usage

Train model:

```powershell
python facemaskdetection.py
```

Run webcam demo:

```powershell
python demo_webcam.py
```

## Model

- Trained model file: `mask_detector_model.h5`

## Notes

- Consider using `git lfs` for large binary model files in GitHub.
- Improve test robustness with additional augmentation and more data.

