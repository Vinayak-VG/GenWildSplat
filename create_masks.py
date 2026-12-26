"""Create binary transient-object masks (people, vehicles, animals, ...) with YOLOv8-seg.

Reads <scene_dir>/images/* and writes a same-named mask (255 = transient) to <scene_dir>/masks/.
"""
import argparse
import os

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class ids treated as transient occluders.
TARGET_CLASSES = {0, 1, 2, 3, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 56, 67, 73}

parser = argparse.ArgumentParser(description="Generate transient-object masks for a scene.")
parser.add_argument("--scene_dir", default="examples/Oidor_Chapel", help="Folder containing images/.")
parser.add_argument("--weights", default="checkpoint/yolov8x-seg.pt", help="YOLOv8 segmentation weights.")
parser.add_argument("--conf", type=float, default=0.01, help="Detection confidence; lower masks more aggressively.")
args = parser.parse_args()

input_folder = os.path.join(args.scene_dir, "images")
mask_folder = os.path.join(args.scene_dir, "masks")
os.makedirs(mask_folder, exist_ok=True)

model = YOLO(args.weights)

for filename in os.listdir(input_folder):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    result = model(os.path.join(input_folder, filename), conf=args.conf)[0]
    h, w = result.orig_img.shape[:2]

    # Fill the polygon of every detected transient instance.
    binary_mask = np.zeros((h, w), dtype=np.uint8)
    if result.masks is not None:
        for mask, cls in zip(result.masks.xy, result.boxes.cls):
            if int(cls) in TARGET_CLASSES:
                cv2.fillPoly(binary_mask, [mask.reshape(-1, 1, 2).astype(int)], 255)

    cv2.imwrite(os.path.join(mask_folder, filename), binary_mask)
