#!/usr/bin/env python3
"""
Run inference using YOLOv11n ONNX model on an image
"""

from ultralytics import YOLO

def run_inference():
    # Load the ONNX model
    # Ultralytics can load ONNX models directly and handle pre/post-processing
    print("Loading ONNX model...")
    model = YOLO('yolo11n.onnx')
    
    # Run inference on the image
    print("Running inference on image.png...")
    results = model('/Users/mac/Desktop/Yolo-object-detection/IMAGE 2025-12-18 16:03:46.jpg')
    
    # Show results
    for result in results:
        boxes = result.boxes
        print(f"✅ Detections found: {len(boxes)}")
        
        # Save the result image
        result.save(filename='result.png')
        print(f"Saved visualization to: result.png")
        
        # Print detection details
        print(f"\n{'-'*40}")
        print(f"{'Class':<15} | {'Confidence':<10} | {'Bounding Box (x1, y1, x2, y2)'}")
        print(f"{'-'*40}")
        
        for box in boxes:
            class_id = int(box.cls[0])
            class_name = result.names[class_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            coords = f"[{xyxy[0]:.1f}, {xyxy[1]:.1f}, {xyxy[2]:.1f}, {xyxy[3]:.1f}]"
            
            print(f"{class_name:<15} | {conf:<10.2f} | {coords}")
        print(f"{'-'*40}\n")

if __name__ == "__main__":
    run_inference()
