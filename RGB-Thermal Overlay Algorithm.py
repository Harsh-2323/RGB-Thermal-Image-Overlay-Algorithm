import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from pathlib import Path
import sys
import subprocess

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

input_dir = "input-images"
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

thermal_files = [f for f in os.listdir(input_dir) if f.endswith('_T.JPG')]

failed_pairs = []

for thermal_filename in thermal_files:
    prefix = thermal_filename[:-6]  # Remove '_T.JPG'
    rgb_filename = prefix + '_Z.JPG'
    thermal_path = os.path.join(input_dir, thermal_filename)
    rgb_path = os.path.join(input_dir, rgb_filename)

    if not os.path.exists(rgb_path):
        print(f"RGB image not found for {thermal_filename}, skipping.")
        continue

    thermal = cv2.imread(thermal_path, cv2.IMREAD_COLOR)
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if thermal is None or rgb is None:
        print(f"Could not read images for {thermal_filename}, skipping.")
        continue

    target_height = 600
    scale_thermal = target_height / thermal.shape[0]
    scale_rgb = target_height / rgb.shape[0]
    thermal_resized = cv2.resize(thermal, (int(thermal.shape[1]*scale_thermal), target_height))
    rgb_resized = cv2.resize(rgb, (int(rgb.shape[1]*scale_rgb), target_height))
    gray_thermal = cv2.cvtColor(thermal_resized, cv2.COLOR_BGR2GRAY)
    gray_rgb = cv2.cvtColor(rgb_resized, cv2.COLOR_BGR2GRAY)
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

    print(f"----Matched {len(matched_kpts0)} keypoints for {thermal_filename}----")
    if len(matched_kpts0) >= 4:
        H, mask = cv2.findHomography(matched_kpts0, matched_kpts1, cv2.RANSAC, 5.0)
        aligned_thermal = cv2.warpPerspective(thermal_resized, H, (rgb_resized.shape[1], rgb_resized.shape[0]))

        def get_aligned_thermal_name(thermal_filename):
            if thermal_filename.endswith('_T.JPG'):
                return thermal_filename.replace('_T.JPG', '_AT.JPG')
            return 'aligned_' + thermal_filename

        aligned_thermal_name = get_aligned_thermal_name(thermal_filename)
        cv2.imwrite(os.path.join(output_dir, aligned_thermal_name), aligned_thermal)
        cv2.imwrite(os.path.join(output_dir, rgb_filename), rgb_resized)
        overlay = cv2.addWeighted(rgb_resized, 0.5, aligned_thermal, 0.5, 0)
        blended_overlay_name = f"blended_overlay_{os.path.splitext(rgb_filename)[0]}.jpg"
        cv2.imwrite(os.path.join(output_dir, blended_overlay_name), overlay)
        print(f"Output saved for {thermal_filename}.")
    else:
        print(f"Not enough matches found for homography for {thermal_filename}.")
        failed_pairs.append((thermal_path, rgb_path))

# After all automatic processing, handle failed pairs
if failed_pairs:
    print("\nThe following pairs could not be aligned automatically:")
    for t, r in failed_pairs:
        print(f"Thermal: {t} | RGB: {r}")
    user_input = input("\nDo you want to manually align these pairs? (y/n): ").strip().lower()
    if user_input == 'y':
        for thermal_path, rgb_path in failed_pairs:
            print(f"\nLaunching manual alignment for:\nThermal: {thermal_path}\nRGB: {rgb_path}")
            try:
                subprocess.run([
                    sys.executable,
                    "RGB-Thermal Overlay Algorithm__Manual.py",
                    thermal_path,
                    rgb_path,
                    output_dir
                ], check=True)
            except Exception as e:
                print(f"Manual script failed for {thermal_path}: {e}")
    else:
        print("Manual alignment skipped.")
else:
    print("\nAll pairs were aligned automatically!")
