#!/usr/bin/env python3
"""
Convert YOLOv11n PyTorch model to ONNX format
"""

from ultralytics import YOLO

def convert_yolo_to_onnx():
    """
    Load YOLOv11n model and export it to ONNX format
    """
    print("Loading YOLOv11n model...")
    # Load the YOLOv11n model (will download if not present)
    model = YOLO('yolo11n.pt')
    
    print("Converting model to ONNX format...")
    # Export the model to ONNX format
    # This will create a yolo11n.onnx file
    model.export(format='onnx', 
                 dynamic=False,  # Set to True for dynamic input shapes
                 simplify=True)  # Simplify the ONNX model
    
    print("✅ Conversion complete!")
    print("Output file: yolo11n.onnx")

if __name__ == "__main__":
    convert_yolo_to_onnx()
