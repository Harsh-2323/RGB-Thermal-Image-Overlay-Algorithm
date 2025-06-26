import cv2
import numpy as np
import matplotlib.pyplot as plt
import os # For creating output directory

# Global variables to store points
thermal_points = []
rgb_points = []
current_image_idx = 0 # 0 for thermal, 1 for RGB

# Store original image references and their display versions for the callback
display_images_data = {
    'img_thermal_display': None,
    'img_rgb_display': None,
    'img_thermal_orig': None, # Store original thermal image
    'img_rgb_orig': None      # Store original RGB image
}

def click_event(event, x, y, flags, param):
    global thermal_points, rgb_points, current_image_idx

    img_thermal_display = param['img_thermal_display']
    img_rgb_display = param['img_rgb_display']
    
    # Create a temporary display copy to draw points without accumulating them on the main display object
    # This prevents points from persisting if user switches images without committing points
    temp_img_thermal_display = img_thermal_display.copy()
    temp_img_rgb_display = img_rgb_display.copy()

    # Redraw existing points on the temporary copies
    for pt in thermal_points:
        cv2.circle(temp_img_thermal_display, pt, 5, (0, 255, 0), -1) # Green for already selected

    for pt in rgb_points:
        # For RGB points, check if they fall within the RGB image's bounds in the concatenated view
        # The RGB image starts after the thermal image's width
        cv2.circle(temp_img_rgb_display, pt, 5, (0, 255, 0), -1) # Green for already selected

    if event == cv2.EVENT_LBUTTONDOWN:
        if current_image_idx == 0: # Clicking on thermal image (left)
            # Ensure click is within thermal image boundaries
            if x < img_thermal_display.shape[1]:
                thermal_points.append((x, y))
                cv2.circle(temp_img_thermal_display, (x, y), 5, (0, 0, 255), -1) # Red for newly selected
                print(f"Thermal Point {len(thermal_points)}: ({x}, {y})")
            else:
                print("Clicked outside thermal image boundary.")
        else: # Clicking on RGB image (right)
            # Adjust x-coordinate for RGB image as it's concatenated
            rgb_x = x - img_thermal_display.shape[1] 
            # Ensure click is within RGB image boundaries
            if rgb_x >= 0 and rgb_x < img_rgb_display.shape[1]:
                rgb_points.append((rgb_x, y))
                cv2.circle(temp_img_rgb_display, (rgb_x, y), 5, (0, 0, 255), -1) # Red for newly selected
                print(f"RGB Point {len(rgb_points)}: ({rgb_x}, {y})")
            else:
                print("Clicked outside RGB image boundary.")

        # Update the displayed image with the new point (if any)
        cv2.imshow("Select Points", np.hstack([temp_img_thermal_display, temp_img_rgb_display]))

def get_manual_points(thermal_path, rgb_path):
    global thermal_points, rgb_points, current_image_idx, display_images_data
    thermal_points = []
    rgb_points = []
    current_image_idx = 0

    img_thermal_orig = cv2.imread(thermal_path)
    img_rgb_orig = cv2.imread(rgb_path)

    if img_thermal_orig is None:
        print(f"Error: Could not load thermal image at {thermal_path}")
        return None, None, None, None
    if img_rgb_orig is None:
        print(f"Error: Could not load RGB image at {rgb_path}")
        return None, None, None, None

    # Define a common display height for both images
    display_height = 800 

    # --- FORCE RESIZE BOTH IMAGES TO THE COMMON DISPLAY HEIGHT ---
    # Calculate new width maintaining aspect ratio
    new_width_thermal = int(img_thermal_orig.shape[1] * (display_height / img_thermal_orig.shape[0]))
    img_thermal_display = cv2.resize(img_thermal_orig, (new_width_thermal, display_height), interpolation=cv2.INTER_AREA)

    new_width_rgb = int(img_rgb_orig.shape[1] * (display_height / img_rgb_orig.shape[0]))
    img_rgb_display = cv2.resize(img_rgb_orig, (new_width_rgb, display_height), interpolation=cv2.INTER_AREA)
    
    # Ensure both display images have 3 channels for consistent hstack
    if len(img_thermal_display.shape) == 2:
        img_thermal_display = cv2.cvtColor(img_thermal_display, cv2.COLOR_GRAY2BGR)
    if len(img_rgb_display.shape) == 2:
        img_rgb_display = cv2.cvtColor(img_rgb_display, cv2.COLOR_GRAY2BGR)

    # Store references for the callback function
    display_images_data['img_thermal_display'] = img_thermal_display
    display_images_data['img_rgb_display'] = img_rgb_display
    display_images_data['img_thermal_orig'] = img_thermal_orig
    display_images_data['img_rgb_orig'] = img_rgb_orig

    concatenated_display = np.hstack([img_thermal_display, img_rgb_display])

    cv2.imshow("Select Points", concatenated_display)
    # Pass the display_images_data to the callback
    cv2.setMouseCallback("Select Points", click_event, display_images_data)

    print("\n--- Manual Point Selection ---")
    print("Currently selecting points on the THERMAL image (left side).")
    print("Click on corresponding points in the currently active image.")
    print("Press 's' to toggle between THERMAL and RGB image selection.")
    print("Press 'q' to quit and use selected points.")
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            current_image_idx = 1 - current_image_idx # Toggle between 0 and 1
            if current_image_idx == 0:
                print("\nSwitched to selecting points on the THERMAL image (left side).")
            else:
                print("\nSwitched to selecting points on the RGB image (right side).")
        elif key == ord('q'):
            break
    
    cv2.destroyAllWindows()

    if len(thermal_points) < 4 or len(rgb_points) < 4:
        print(f"Not enough points selected. Thermal: {len(thermal_points)}, RGB: {len(rgb_points)}. Need at least 4 corresponding pairs.")
        return None, None, img_thermal_orig, img_rgb_orig
    if len(thermal_points) != len(rgb_points):
        print("Mismatched number of points selected. Please select an equal number for both images.")
        return None, None, img_thermal_orig, img_rgb_orig
    
    # Scale points back to original image resolutions
    # thermal_points are relative to img_thermal_display
    # rgb_points are relative to img_rgb_display
    
    inv_scale_factor_thermal_x = img_thermal_orig.shape[1] / img_thermal_display.shape[1]
    inv_scale_factor_thermal_y = img_thermal_orig.shape[0] / img_thermal_display.shape[0]

    inv_scale_factor_rgb_x = img_rgb_orig.shape[1] / img_rgb_display.shape[1]
    inv_scale_factor_rgb_y = img_rgb_orig.shape[0] / img_rgb_display.shape[0]

    thermal_points_orig_res = [(int(p[0] * inv_scale_factor_thermal_x), int(p[1] * inv_scale_factor_thermal_y)) for p in thermal_points]
    rgb_points_orig_res = [(int(p[0] * inv_scale_factor_rgb_x), int(p[1] * inv_scale_factor_rgb_y)) for p in rgb_points]
    
    return np.float32(thermal_points_orig_res), np.float32(rgb_points_orig_res), img_thermal_orig, img_rgb_orig


# --- Main Execution Block with Manual Selection ---
# Ensure these paths are correct
thermal_image_path = "input-images/DJI_20250530123037_0003_T.JPG" 
rgb_image_path = "input-images/DJI_20250530123037_0003_Z.jpg"     

output_rgb_filename = "output/final_output_rgb_manual_aligned.jpg" 
output_thermal_filename = "output/final_output_thermal_manual_aligned.jpg" 

print("Starting image alignment with manual point selection...")

# Step 1: Get manual points AND original images
src_pts_manual, dst_pts_manual, img_thermal_orig_main, img_rgb_orig_main = get_manual_points(thermal_image_path, rgb_image_path)

if src_pts_manual is None or dst_pts_manual is None:
    print("Manual point selection failed or insufficient points. Exiting.")
else:
    # --- DEBUGGING: VISUALIZE SCALED POINTS ON ORIGINAL IMAGES ---
    img_thermal_debug_pts = img_thermal_orig_main.copy()
    for pt in src_pts_manual:
        cv2.circle(img_thermal_debug_pts, (int(pt[0]), int(pt[1])), 10, (0, 255, 255), -1) # Yellow circles on thermal

    img_rgb_debug_pts = img_rgb_orig_main.copy()
    for pt in dst_pts_manual:
        cv2.circle(img_rgb_debug_pts, (int(pt[0]), int(pt[1])), 10, (0, 255, 255), -1) # Yellow circles on RGB

    plt.figure(figsize=(20, 10))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(img_thermal_debug_pts, cv2.COLOR_BGR2RGB))
    plt.title('Thermal Image with Scaled Points (Verify Accuracy)')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(img_rgb_debug_pts, cv2.COLOR_BGR2RGB))
    plt.title('RGB Image with Scaled Points (Verify Accuracy)')
    plt.axis('off')
    plt.show()
    # --- END DEBUGGING VISUALIZATION ---

    # Step 2: Calculate Homography using manual points
    # Consider increasing RANSAC threshold if points are still slightly off
    M, mask = cv2.findHomography(src_pts_manual, dst_pts_manual, cv2.RANSAC, 5.0) 

    if M is None:
        print("Homography estimation failed even with manual points. This is unusual, check point quality and retry with more accurate points.")
    else:
        # Step 3: Warp thermal image to align with RGB
        h_rgb, w_rgb, _ = img_rgb_orig_main.shape
        # Added borderValue for debugging, can be removed later
        aligned_thermal_final = cv2.warpPerspective(img_thermal_orig_main, M, (w_rgb, h_rgb), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)) # Black border

        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_rgb_filename)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        cv2.imwrite(output_rgb_filename, img_rgb_orig_main) 
        cv2.imwrite(output_thermal_filename, aligned_thermal_final)

        print(f"Alignment successful! Output files saved as: {output_rgb_filename} and {output_thermal_filename}")

        # Display results
        plt.figure(figsize=(18, 9))
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(img_rgb_orig_main, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title('Output RGB Image (Perfectly Aligned)')

        plt.subplot(1, 2, 2)
        plt.imshow(cv2.cvtColor(aligned_thermal_final, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title('Output Aligned Thermal Image (Perfectly Aligned)')
        plt.show()

        # Create and display a blended image for visual verification of overlay
        alpha_blend_value = 0.5 
        blended_check_image = cv2.addWeighted(img_rgb_orig_main, 1 - alpha_blend_value, aligned_thermal_final, alpha_blend_value, 0)
        
        plt.figure(figsize=(10, 10))
        plt.imshow(cv2.cvtColor(blended_check_image, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title('Blended Image for Perfect Overlay Check (Manual)')
        plt.show()
