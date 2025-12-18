# YOLOv11 Object Detection with ONNX

This project demonstrates how to convert a YOLOv11n (Nano) PyTorch model to ONNX format and run inference using ONNX Runtime. It includes scripts for conversion, verification, inference, and performance comparison between PyTorch and ONNX.

## 🚀 Features

- **Model Conversion**: Export YOLOv11n from PyTorch (`.pt`) to ONNX (`.onnx`).
- **ONNX Verification**: Ensure the converted model has valid structure and runs correctly.
- **Inference Pipeline**: Run object detection on images using ONNX Runtime.
- **Model Comparison**: Compare inference speed and accuracy (IoU & Confidence) between PyTorch and ONNX models.

## 🛠️ Setup

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Create a virtual environment**:

    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 📂 Scripts

| Script               | Description                                                                                   |
| :------------------- | :-------------------------------------------------------------------------------------------- |
| `convert_to_onnx.py` | Downloads the `yolo11n.pt` model (if missing) and exports it to `yolo11n.onnx`.               |
| `verify_onnx.py`     | Checks the ONNX model structure and runs a dummy inference test.                              |
| `run_inference.py`   | Runs inference on an input image and saves the result with bounding boxes.                    |
| `compare_models.py`  | Compares PyTorch vs. ONNX performance, calculating speedup and Intersection over Union (IoU). |

## 📖 Usage

### 1. Convert the Model

First, generate the ONNX model:

```bash
python convert_to_onnx.py
```

### 2. Run Inference

To detect objects in an image:

```bash
python run_inference.py
```

_Note: You may need to update the `image_path` variable in the script to point to your specific image file._

### 3. Compare Models

To see the performance difference between PyTorch and ONNX:

```bash
python compare_models.py
```

This will output a console report and save a `model_comparison.png` visualization.

## 📊 Results Explanation

- **Speed**: ONNX Runtime typically provides a significant speedup (e.g., ~2-3x faster on CPU) compared to standard PyTorch inference.
- **IoU (Intersection over Union)**: Measures the overlap between the bounding boxes predicted by PyTorch and ONNX. A value close to 1.0 indicates near-perfect alignment.

## 📄 License

MIT
