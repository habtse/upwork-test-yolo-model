#!/usr/bin/env python3
"""
Verify YOLOv11n ONNX model by running inference on dummy data
"""

import numpy as np
import onnxruntime as ort
import onnx

def verify_model():
    model_path = 'yolo11n.onnx'
    
    print(f"Checking model: {model_path}")
    
    # 1. Verify the ONNX model structure
    try:
        model = onnx.load(model_path)
        onnx.checker.check_model(model)
        print("✅ ONNX structure check passed")
    except Exception as e:
        print(f"❌ ONNX structure check failed: {e}")
        return

    # 2. Run inference with ONNX Runtime
    try:
        # Create inference session
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        
        # Get input details
        input_name = session.get_inputs()[0].name
        input_shape = session.get_inputs()[0].shape
        print(f"Input name: {input_name}")
        print(f"Input shape: {input_shape}")
        
        # Create dummy input data (Batch, Channels, Height, Width)
        # Random data simulating an image
        input_data = np.random.rand(*input_shape).astype(np.float32)
        
        # Run inference
        print("Running inference...")
        outputs = session.run(None, {input_name: input_data})
        
        # Check outputs
        output_name = session.get_outputs()[0].name
        output_data = outputs[0]
        
        print("✅ Inference successful!")
        print(f"Output name: {output_name}")
        print(f"Output shape: {output_data.shape}")
        
    except Exception as e:
        print(f"❌ Inference failed: {e}")

if __name__ == "__main__":
    verify_model()
