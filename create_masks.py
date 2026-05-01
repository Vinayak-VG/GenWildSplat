import os
import cv2
from ultralytics import YOLO
import numpy as np

# Paths
input_folder = 'examples/Oidor_Chapel/images'
mask_folder = 'examples/Oidor_Chapel/masks'
os.makedirs(mask_folder, exist_ok=True)

# Load YOLOv8 segmentation model
model = YOLO("checkpoints/yolov8x-seg.pt")#.to('cuda')

target_classes = {0, 1, 2, 3, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 56, 67, 73}

# Stats lists
mask_percentages = []
normalized_highest_y = []

# Process each image
for filename in os.listdir(input_folder):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(input_folder, filename)

        # Run inference
        results = model(img_path, conf=0.01)
        result = results[0]
        img = result.orig_img.copy()
        h, w = img.shape[:2]

        # Initialize binary mask
        binary_mask = np.zeros((h, w), dtype=np.uint8)

        # Overlay masks
        if result.masks is not None:
            for mask, cls in zip(result.masks.xy, result.boxes.cls):
                if int(cls) in target_classes:
                    pts = mask.reshape(-1, 1, 2).astype(int)
                    # Fill binary mask
                    cv2.fillPoly(binary_mask, [pts], 255)

        # Save overlay and mask
        cv2.imwrite(os.path.join(mask_folder, filename), binary_mask)
