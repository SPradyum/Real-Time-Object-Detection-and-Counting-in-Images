"""
YOLO Object Detection Script 🚗🚌🧍

This script performs object detection on a list of images using a pre-trained YOLOv3 model 
and OpenCV's Deep Neural Network (DNN) module. It specifically tracks and counts
a defined list of objects (like 'car', 'person', 'bus', etc.), draws bounding boxes 
around them, and displays the results using Matplotlib.

Prerequisites:
- OpenCV (cv2)
- NumPy
- Matplotlib (plt)
- A pre-trained YOLO model (yolov3.cfg, yolov3.weights, and coco.names)

The paths for the config files and images must be correctly set.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys # Added for cleaner error handling/exits

# --- 🛠️ CONFIGURATION FILES & PATHS 🛠️ ---
# NOTE: Update these paths to be relative or use command-line arguments 
# for better portability on GitHub. Absolute paths like 'D:\...' are not portable.
try:
    # Path to the YOLO configuration file
    config_path = r"D:\Documents\Projects\Python\Item in Image (object)\yolov3.cfg"
    # Path to the YOLO weights file (pre-trained model)
    weights_path = r"D:\Documents\Projects\Python\Item in Image (object)\yolov3.weights"
    # Path to the file containing all class names (e.g., COCO dataset names)
    names_path = r"D:\Documents\Projects\Python\Item in Image (object)\coco.names"
except NameError as e:
    print(f"[CRITICAL ERROR] Configuration path variable missing: {e}")
    sys.exit(1)


# --- 🖼️ IMAGES TO ANALYZE 🖼️ ---
# List of absolute paths for the images to be processed.
# Again, consider using relative paths for portability.
image_paths = [
    r"D:\Documents\Projects\Python\Item in Image (object)\objects_street.jpeg",
    r"D:\Documents\Projects\Python\Item in Image (object)\objects_vehicle.jpeg",
    # Add more image paths here
]
if not image_paths:
    print("[WARNING] No images provided in 'image_paths'. Exiting.")
    # sys.exit(0) # Uncomment to exit if no images are present


# --- 📜 LOAD CLASS NAMES 📜 ---
try:
    with open(names_path, "r") as f:
        # Read all class names, stripping newline characters
        classes = [line.strip() for line in f.readlines()]
except FileNotFoundError:
    print(f"[CRITICAL ERROR] Class names file not found: {names_path}")
    sys.exit(1)

# --- ⚙️ YOLO MODEL SETUP ⚙️ ---
try:
    # Load the pre-trained YOLO model using the config and weights files
    net = cv2.dnn.readNet(weights_path, config_path)
except Exception as e:
    print(f"[CRITICAL ERROR] Failed to load YOLO network: {e}")
    sys.exit(1)

# Get the names of all layers in the network
layer_names = net.getLayerNames()
# Determine the names of the output layers (unconnected layers)
# The output layers are the ones that output the detection results.
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# --- 🎯 OBJECTS TO TRACK 🎯 ---
# Define which classes we are interested in counting and drawing boxes for.
objects_to_track = ["car", "bus", "truck", "motorbike", "person"]

# --- 🔄 PROCESS EACH IMAGE 🔄 ---
# Loop through the list of image paths and perform detection on each one.
for img_path in image_paths:
    print(f"\n🔍 Analyzing: {os.path.basename(img_path)}")

    # 1. Load Image
    image = cv2.imread(img_path)
    if image is None:
        print(f"[ERROR] Could not read image: {img_path}. Skipping.")
        continue

    # Get image dimensions (height, width, channels)
    height, width, _ = image.shape

    # 2. Preprocess: Create Blob and Run Detection
    # The blob is a 4D tensor (N, C, H, W) prepared for the neural network.
    # Args: image, scale_factor, spatial_size, mean_subtraction, swap_rb, crop
    blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
    
    # Pass the blob through the network
    net.setInput(blob)
    # Perform the forward pass to get the output from the specified layers
    outs = net.forward(output_layers)

    # Initialize lists to store detection data for the current image
    boxes, confidences, class_ids = [], [], []

    # 3. Postprocess: Parse Detections
    for out in outs: # Iterate over the outputs from the three YOLO layers
        for detection in out: # Iterate over each single detected object
            scores = detection[5:] # Class scores start from the 6th element
            class_id = np.argmax(scores) # Index of the class with the highest score
            confidence = scores[class_id] # The confidence level of that class

            # Filter out weak predictions (usually 0.5 is a good starting point)
            if confidence > 0.5:
                # Bounding box coordinates (normalized to 0-1)
                center_x, center_y, w, h = detection[0:4]
                
                # Rescale coordinates back to the original image size (pixels)
                # Convert to integer coordinates for drawing
                coords_scaled = detection[0:4] * np.array([width, height, width, height])
                center_x, center_y, w, h = coords_scaled.astype(int)
                
                # Calculate top-left corner (x, y) for OpenCV rectangle
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                # Store the data for Non-Maximum Suppression (NMS)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # 4. Non-Maximum Suppression (NMS)
    # Apply NMS to suppress weak and overlapping bounding boxes.
    # The final 'indexes' array contains the indices of the boxes to keep.
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.5, nms_threshold=0.4)

    # 5. Drawing Bounding Boxes and Counting
    
    # Initialize a dictionary to hold the counts of the tracked objects
    object_counts = {obj: 0 for obj in objects_to_track}

    # 'indexes' is a list of lists or an array, flatten it for iteration
    if len(indexes) > 0:
        indexes = indexes.flatten()

    for i in indexes:
        # Get the final box, label, and confidence after NMS
        x, y, w, h = boxes[i]
        label = classes[class_ids[i]]
        confidence = confidences[i]

        # Check if the detected object is one we want to track
        if label in objects_to_track:
            # Set drawing color (BGR format: Green) and thickness
            color = (0, 255, 0)
            
            # Draw the bounding box rectangle
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            
            # Create and draw the label text (Class Name + Confidence)
            text = f"{label} {confidence:.2f}"
            cv2.putText(image, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Increment the count for the specific tracked object
            object_counts[label] += 1

    # 6. Display Result
    
    # Convert image from OpenCV's BGR to Matplotlib's RGB for correct color display
    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f"YOLOv3 Detection: {os.path.basename(img_path)}")
    plt.axis("off") # Hide axes for cleaner image display
    plt.show()

    # 7. Print Summary
    print("\n[SUMMARY] Detected objects:")
    for obj, count in object_counts.items():
        print(f"  {obj.capitalize()}: {count}")
    print(f"Total tracked objects in image: {sum(object_counts.values())}")

print("\n--- ✅ Processing complete. ---")