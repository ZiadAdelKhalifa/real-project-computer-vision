# Real-World Computer Vision Projects Portfolio

A comprehensive collection of **14 applied Computer Vision & Deep Learning projects** covering **Object Detection (YOLOv8)**, **OCR (EasyOCR & Tesseract)**, **Medical Imaging (CNN)**, **Driver & Workplace Safety**, **Hand/Face Landmark Tracking (MediaPipe & Dlib)**, and **Web Deployment**.

---

## Portfolio Architecture Map

```mermaid
flowchart TD
    CV[Real-World Computer Vision Portfolio - 14 Projects]

    CV --> DET[Object Detection & Tracking - YOLOv8]
    DET --> P1[ANPR: YOLOv8 + SORT + EasyOCR]
    DET --> P2[Workplace Safety PPE: Helmets & Vests]
    DET --> P3[Smart Parking Occupancy Detection]
    DET --> P4[Face Mask Detection - Custom YOLOv8]

    CV --> OCR[OCR & Document Intelligence]
    OCR --> P5[Egyptian National ID Card OCR - Tesseract]
    OCR --> P6[Classical License Plate OCR - OpenCV]

    CV --> SAFE[Safety, Healthcare & Classification]
    SAFE --> P7[Drowsy Driver Detection + Audio Alarm]
    SAFE --> P8[Pneumonia Chest X-Ray Detection - CNN]
    SAFE --> P9[525 Bird Species Classification Web App]

    CV --> HCI[Real-Time Human-Computer Interaction]
    HCI --> P10[AI Virtual Mouse - MediaPipe]
    HCI --> P11[Gesture Volume Control - MediaPipe]
    HCI --> P12[468-Point Face Mesh - MediaPipe]
    HCI --> P13[68-Point Face Landmarks - Dlib]
    HCI --> P14[Haar Cascade Face & Eye Detection]
```

---

## Featured Projects Catalog

### 1. Object Detection, Tracking & Safety (YOLOv8)
| Project | Core Stack | Highlights |
| :--- | :--- | :--- |
| **Automatic Number Plate Recognition (ANPR)** | YOLOv8, SORT Tracker, EasyOCR, OpenCV | Full video pipeline (`main.ipynb`, `sort.py`, `util.py`, `add_missing_data.py`, `visualize.py`) tracking vehicles, reading license plates, interpolating missed frames, and rendering annotated video output. |
| **Workplace Safety PPE Detection** | Custom YOLOv8 (`best final.pt`), OpenCV | Real-time detection of industrial safety helmets and high-visibility vests (`vest_and_helmet.py`). |
| **Smart Parking Spot Detection** | YOLOv8, OpenCV | Interactive parking slot annotation (`get_spot.py`) and live occupied/free spot counting (`parking.py`). |
| **Face Mask Detection** | Custom YOLOv8 (`best.pt`), Roboflow | Custom-trained YOLOv8 model for real-time mask compliance detection on video streams. |

### 2. OCR & Document Extraction
| Project | Core Stack | Highlights |
| :--- | :--- | :--- |
| **Egyptian National ID Card OCR** | OpenCV, Tesseract OCR | Preprocessing and structured text extraction tailored to Egyptian National ID cards. |
| **Car License Plate Recognition** | OpenCV, Classical Image Processing, OCR | Contour detection, plate localization, and character recognition on vehicle images. |

### 3. Healthcare, Driver Monitoring & Image Classification
| Project | Core Stack | Highlights |
| :--- | :--- | :--- |
| **Drowsy Driver Detection** | Dlib / Facial Landmarks, OpenCV | Real-time eye-state monitoring with audio alert (`alarm 0.wav`) when driver fatigue/eye closure is detected. |
| **Pneumonia Detection (Chest X-Ray)** | Deep Learning CNN, TensorFlow/Keras | Binary medical image classification detecting pneumonia from chest X-ray scans. |
| **525 Bird Species Classification Web App** | Deep Learning, Python Web App (`birds.py`) | Large-scale fine-grained image classification across 525 bird species with an interactive web interface. |

### 4. Real-Time Tracking & Human-Computer Interaction (HCI)
| Project | Core Stack | Highlights |
| :--- | :--- | :--- |
| **AI Virtual Mouse** | MediaPipe, OpenCV | Touchless cursor control and clicking driven by live hand-landmark tracking. |
| **Gesture Volume Control** | MediaPipe, OpenCV | Controls system audio volume dynamically from thumb-to-index finger distance. |
| **Face Mesh (468 Landmarks)** | MediaPipe, OpenCV | Real-time 3D facial geometry mesh overlay. |
| **Face Detection & 68 Landmarks** | Dlib, OpenCV | High-accuracy facial feature localization using Dlib's 68-point shape predictor. |
| **Face & Eye Detection** | OpenCV Haar Cascades | Classic real-time face and eye detection using bundled XML cascade classifiers. |

---

## Repository Structure

```text
real-project-computer-vision/
├── Automatic number plate recognition using YOLOv8 and EasyOCR/
├── workplace_Saftey/
├── parking using YOLOv8/
├── Mask detection using YOLOv8 and dataset from roboflow/
├── Extract text from Egyptian National id using tesseract ocr/
├── Car plate recognation using open CV _ (OCR)  _optical character recognation)/
├── Drowsy driver detection by face landmarks/
├── Pneumonia Detection using CNN/
├── BIRDS_525_SPECIES-IMAGE_CLASSIFICATION_Web_app/
├── AI Virtual Mouse using mediapipe and openCV _ computer vision/
├── Gesture Volume Control _ OpenCV _ Computer Vision  directory/
├── Face mesh using Mediapipe/
├── face detection and landmarks using dlib/
├── eye detection/
└── README.md
```

---

## Tech Stack

- **Computer Vision & Tracking:** OpenCV, MediaPipe, Dlib, SORT, Haar Cascades
- **Object Detection & OCR:** Ultralytics YOLOv8, Roboflow, EasyOCR, Tesseract OCR
- **Deep Learning & Scientific Python:** PyTorch, TensorFlow/Keras, NumPy, Pandas, Matplotlib

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/ZiadAdelKhalifa/real-project-computer-vision.git
cd real-project-computer-vision
```

### 2. Install Common Dependencies

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install opencv-python ultralytics easyocr pytesseract mediapipe numpy matplotlib jupyter
```

### 3. Run Any Project

- **Python scripts** (e.g., `workplace_Saftey/vest_and_helmet.py`, `parking using YOLOv8/parking.py`, `BIRDS_525_SPECIES-IMAGE_CLASSIFICATION_Web_app/birds.py`): navigate into the project folder and run `python <script>.py`.
- **Jupyter notebooks** (`.ipynb`): launch `jupyter lab` or open the notebook in **VS Code / Google Colab**.
- **Tesseract OCR note**: For the Egyptian National ID OCR project, install the [Tesseract OCR binary](https://github.com/tesseract-ocr/tesseract) and add it to your system `PATH`.
