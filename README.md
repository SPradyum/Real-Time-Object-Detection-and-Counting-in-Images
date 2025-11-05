# 🚗 Object Detection and Classification using OpenCV & CVlib

This project demonstrates the use of **OpenCV** and **CVlib** to perform **object detection and classification** on images. It identifies and counts common objects such as cars, people, and bicycles, while visually marking them with bounding boxes. The project can process multiple images flexibly and display detection results using Matplotlib.

---

## 🧠 Features

- Detects and classifies multiple common objects in images  
- Draws bounding boxes around detected objects  
- Counts specific categories (e.g., number of cars)  
- Supports analyzing multiple images with minimal modification  
- Uses pre-trained YOLOv3 model from CVlib for accurate detection  

---

## 🖥️ Technologies Used

- **Python 3.x**  
- **OpenCV (cv2)**  
- **CVlib**  
- **NumPy**  
- **Matplotlib**  

---

## ⚙️ Installation
```bash
    pip install opencv-python cvlib tensorflow matplotlib numpy
```
---
📸 Usage

- Place your input image(s) in the project directory.
- Update the image path in the script:
  ```bash
    image_paths = [
    r"D:\Documents\Projects\Python\Item in Image (object)\objects_street.jpeg",
    r"D:\Documents\Projects\Python\Item in Image (object)\objects_vehicle.jpeg",
    # Add more image paths here
    ]
📈 Future Improvements

- Add real-time detection using webcam
- Support for custom-trained YOLO models
- Export results as CSV (object counts and positions)
