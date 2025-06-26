import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from pathlib import Path
import sys

# Add SuperGlue repo path
sys.path.append("./SuperGluePretrainedNetwork")
from models.matching import Matching
from models.utils import frame2tensor

# Set device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load SuperPoint + SuperGlue
matching = Matching({
    'superpoint': {
        'nms_radius': 4,
        'keypoint_threshold': 0.005,
        'max_keypoints': 1024
    },
    'superglue': {
        'weights': 'indoor'
    }
}).eval().to(device)

print("----Models loaded.----")

# Load image paths and you have to change these paths according to your input images and you have to put 1 pair i.e. 1 thermal and 1 RGB image from the input-images folder.
thermal_path = "input-images/DJI_20250530121839_0006_T.JPG"
rgb_path = "input-images/DJI_20250530121839_0006_Z.JPG"

thermal = cv2.imread(thermal_path, cv2.IMREAD_COLOR)
rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)

if thermal is None or rgb is None:
    raise FileNotFoundError("----Thermal or RGB image not found. Check file paths.----")

target_height = 600
scale_thermal = target_height / thermal.shape[0]
scale_rgb = target_height / rgb.shape[0]
thermal = cv2.resize(thermal, (int(thermal.shape[1]*scale_thermal), target_height))
rgb = cv2.resize(rgb, (int(rgb.shape[1]*scale_rgb), target_height))
gray_thermal = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
gray_rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
tensor_thermal = frame2tensor(gray_thermal, device)
tensor_rgb = frame2tensor(gray_rgb, device)
with torch.no_grad():
    prediction = matching({
        'image0': tensor_thermal,
        'image1': tensor_rgb
    })

kpts0 = prediction['keypoints0'][0].cpu().numpy()
kpts1 = prediction['keypoints1'][0].cpu().numpy()
matches = prediction['matches0'][0].cpu().numpy()

valid = matches > -1
matched_kpts0 = kpts0[valid]
matched_kpts1 = kpts1[matches[valid]]

print(f"----Matched {len(matched_kpts0)} keypoints----")
if len(matched_kpts0) >= 4:
    H, mask = cv2.findHomography(matched_kpts0, matched_kpts1, cv2.RANSAC, 5.0)

    aligned_thermal = cv2.warpPerspective(thermal, H, (rgb.shape[1], rgb.shape[0]))
    os.makedirs("aligned_outputv2", exist_ok=True)
    cv2.imwrite("aligned_outputv2/aligned_thermal06.jpg", aligned_thermal)
    cv2.imwrite("aligned_outputv2/original_rgb06.jpg", rgb)
    overlay = cv2.addWeighted(rgb, 0.5, aligned_thermal, 0.5, 0)
    cv2.imwrite("/kaggle/working/aligned_output/blended_overlay.jpg", overlay)

    plt.figure(figsize=(20, 6))
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    plt.title("Original RGB Image")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.imshow(cv2.cvtColor(aligned_thermal, cv2.COLOR_BGR2RGB))
    plt.title("Aligned Thermal Image")
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title("Blended Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("---- Output saved to /kaggle/working/aligned_output/----")
else:
    print("---- Not enough matches found for homography.----")
