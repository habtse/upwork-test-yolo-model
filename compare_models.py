#!/usr/bin/env python3
"""
Compare predictions between PyTorch and ONNX models
"""

import matplotlib.pyplot as plt
from ultralytics import YOLO
import cv2
import numpy as np

def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    Boxes are in format [x1, y1, x2, y2]
    """
    # Determine the coordinates of the intersection rectangle
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # Compute the area of intersection
    intersection_area = max(0, x2 - x1) * max(0, y2 - y1)

    # Compute the area of both rectangles
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Compute the area of union
    union_area = box1_area + box2_area - intersection_area

    # Compute IoU
    if union_area == 0:
        return 0
    return intersection_area / union_area

def compare_models():
    image_path = '/Users/mac/Desktop/Yolo-object-detection/IMAGE 2025-12-18 16:03:46.jpg'
    
    print("Loading models...")
    pt_model = YOLO('yolo11n.pt')
    onnx_model = YOLO('yolo11n.onnx')
    
    print(f"Running inference on {image_path}...")
    
    # PyTorch Inference
    pt_results = pt_model(image_path)[0]
    
    # ONNX Inference
    onnx_results = onnx_model(image_path)[0]
    
    print("\n" + "="*80)
    print(f"{'Metric':<20} | {'PyTorch':<15} | {'ONNX':<15}")
    print("="*80)
    
    # Compare number of detections
    pt_boxes = pt_results.boxes
    onnx_boxes = onnx_results.boxes
    print(f"{'Detections':<20} | {len(pt_boxes):<15} | {len(onnx_boxes):<15}")
    
    # Compare execution speed (preprocessing + inference + postprocessing)
    pt_speed = sum(pt_results.speed.values())
    onnx_speed = sum(onnx_results.speed.values())
    print(f"{'Speed (ms)':<20} | {pt_speed:<15.2f} | {onnx_speed:<15.2f}")
    
    print("-" * 80)
    
    # Detailed comparison with IoU
    print("\nDetailed Detection Comparison:")
    print(f"{'Index':<5} | {'Class':<10} | {'PT Conf':<10} | {'ONNX Conf':<10} | {'Diff':<10} | {'IoU':<10}")
    print("-" * 80)
    
    # Convert boxes to lists for easier handling
    # We'll match boxes based on index since they are usually sorted by confidence
    # Ideally, we would run hungarian algorithm or simple greedy matching based on IoU
    
    min_len = min(len(pt_boxes), len(onnx_boxes))
    ious = []
    
    for i in range(min_len):
        cls_id = int(pt_boxes[i].cls[0])
        cls_name = pt_results.names[cls_id]
        pt_conf = float(pt_boxes[i].conf[0])
        onnx_conf = float(onnx_boxes[i].conf[0])
        diff = abs(pt_conf - onnx_conf)
        
        pt_xyxy = pt_boxes[i].xyxy[0].tolist()
        onnx_xyxy = onnx_boxes[i].xyxy[0].tolist()
        
        iou = calculate_iou(pt_xyxy, onnx_xyxy)
        ious.append(iou)
        
        print(f"{i:<5} | {cls_name:<10} | {pt_conf:<10.4f} | {onnx_conf:<10.4f} | {diff:<10.6f} | {iou:<10.6f}")

    avg_iou = sum(ious) / len(ious) if ious else 0
    print("-" * 80)
    print(f"Average IoU: {avg_iou:.6f}")
    if avg_iou > 0.95:
        print("✅ Models include nearly identical spatial predictions!")
    else:
        print("⚠️ Significant spatial deviation detected.")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    
    # Plot PyTorch results
    res_plotted_pt = pt_results.plot()
    axes[0].imshow(cv2.cvtColor(res_plotted_pt, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f'PyTorch Model\n{len(pt_boxes)} Detections', fontsize=14)
    axes[0].axis('off')
    
    # Plot ONNX results
    res_plotted_onnx = onnx_results.plot()
    axes[1].imshow(cv2.cvtColor(res_plotted_onnx, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f'ONNX Model\n{len(onnx_boxes)} Detections', fontsize=14)
    axes[1].axis('off')
    
    plt.tight_layout()
    output_file = 'model_comparison.png'
    plt.savefig(output_file)
    print(f"\n✅ Comparison visualization saved to: {output_file}")

if __name__ == "__main__":
    compare_models()
