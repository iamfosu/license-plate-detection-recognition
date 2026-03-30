# 🚗 Bangladeshi License Plate Detection & Recognition System 🇧🇩

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv9](https://img.shields.io/badge/Model-YOLOv9-FF6F00?style=for-the-badge&logo=target&logoColor=white)](https://github.com/WongKinYiu/yolov9)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-blue?style=for-the-badge)](https://github.com/JaidedAI/EasyOCR)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

An advanced, end-to-end Computer Vision pipeline designed specifically for the unique fonts and layouts of **Bangladeshi Vehicle License Plates**. This project leverages state-of-the-art Object Detection (YOLOv9) and Optical Character Recognition (OCR) to automate vehicle identification.

---

## 🌟 Key Features
* **Dual-Model Detection:** Implements **YOLOv9** for high-precision detection, with **YOLOv8** benchmarks for comparison.
* **Hybrid OCR Engine:** Features **EasyOCR** (Primary) and **Tesseract** (Secondary) for robust text extraction.
* **Real-time Processing:** Supports both static high-resolution images and dynamic video streams.
* **Automated Data Logging:** Detected plate numbers are automatically timestamped and exported to `test.csv`.
* **Image Pre-processing:** Utilizes **OpenCV** for grayscale conversion, noise reduction, and perspective correction.

---

## 🛠️ Technologies Used
| Category | Tools/Libraries |
| :--- | :--- |
| **Deep Learning** | YOLOv9, YOLOv8, PyTorch |
| **Computer Vision** | OpenCV-Python, PIL |
| **OCR Engines** | EasyOCR, Tesseract-OCR |
| **Data Handling** | Pandas, CSV, NumPy |
| **Annotation** | Roboflow (Custom Bangladeshi Dataset) |

---

## 🔄 System Workflow
1.  **Input:** Image or Video frame ingestion via OpenCV.
2.  **Detection:** YOLOv9 identifies the bounding box coordinates of the license plate.
3.  **Crop & Clean:** The detected plate is cropped and pre-processed to enhance character clarity.
4.  **Recognition:** EasyOCR/Tesseract extracts the Bengali/English alphanumeric characters.
5.  **Storage:** Results are mapped to the source file name and saved into a structured CSV file.

---

## 📂 Project Structure
```text
license-plate-detection-recognition/
├── runs/detect/train/    # YOLOv9 Training logs & weights
├── sort/                 # Object tracking implementation
├── tesseractLearn2/      # Tesseract configuration & experiments
├── image/                # Test images
├── video/                # Test video files
├── main.py               # Core execution script
├── utils.py              # Helper functions for image processing
├── yolov9c.pt            # Pre-trained YOLOv9 Weights
├── yolov8m.pt            # Pre-trained YOLOv8 Weights
├── test.csv              # Output log for recognized plates
└── requirements.txt      # Dependencies


📂 Dataset Description
The model was trained on a custom-curated dataset hosted on Roboflow.

Content: 4000+ annotated images of Bangladeshi vehicles (Cars, Bikes, Trucks).

Variety: Covers diverse lighting conditions, weather, and plate angles.

Classes: Single class license-plate.
