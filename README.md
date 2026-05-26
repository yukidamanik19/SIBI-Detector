# SIBI Detector

SIBI Detector is a real-time Indonesian Sign Language recognition system built using Python, Flask, OpenCV, MediaPipe, and TensorFlow Lite. This project detects SIBI hand gestures from webcam input and displays the recognition result through a web-based interface.

This project was developed as part of the Research Methodology course at Universitas Prasetiya Mulya.

---

## Overview

SIBI Detector focuses on recognizing Indonesian Sign Language hand gestures using a custom-trained gesture recognition model. The system uses webcam input, processes hand gestures with MediaPipe, and displays the predicted result in real time through a local Flask web application.

The project includes the main application script, hand detection utility, model training notebook, dependency list, dataset reference, and an example result image.

---

## Dataset

The dataset used in this project is a custom SIBI hand gesture dataset collected and prepared by the project team. The dataset has been uploaded to Kaggle and is used for training the gesture recognition model.

[View Dataset on Kaggle](https://www.kaggle.com/datasets/aprioadam/sibi-sistem-isyarat-bahasa-indonesia/data)

The dataset was cleaned and labeled manually to support real-time gesture classification using MediaPipe and TensorFlow Lite.

---

## Features

- Real-time hand gesture detection from webcam input
- MediaPipe-based hand landmark and gesture recognition workflow
- Custom-trained gesture recognition model
- Flask-based local web application
- Web interface with live camera input
- Real-time prediction display
- Training workflow documented in a Jupyter Notebook
- Example output image for project documentation

---

## Tech Stack

- Python
- Flask
- OpenCV
- MediaPipe
- TensorFlow Lite
- Jupyter Notebook
- HTML
- CSS
- JavaScript

---

## How It Works

1. The system accesses the webcam through the local web application.
2. The camera frame is processed using OpenCV and MediaPipe.
3. MediaPipe detects hand landmarks from the input frame.
4. The trained gesture recognition model classifies the detected gesture.
5. The predicted SIBI gesture is displayed in real time on the web interface.

---

## Project Structure

```text
SIBI-Detector/
├── app.py
├── main.py
├── requirements.txt
├── Training_model_mediapipe.ipynb
├── Result.png
├── README.md
└── .gitignore
```

---

## File Description

| File | Description |
|---|---|
| `app.py` | Main Flask application for running the SIBI detector |
| `main.py` | Hand detection utility using OpenCV and MediaPipe |
| `Training_model_mediapipe.ipynb` | Notebook for training and evaluating the gesture recognition model |
| `requirements.txt` | Python dependencies required to run the project |
| `Result.png` | Example output image of the web interface |
| `.gitignore` | Git ignore rules for Python cache, virtual environments, notebooks, and large dataset files |

---

## Installation

Clone this repository:

```bash
git clone https://github.com/yukidamanik19/SIBI-Detector.git
cd SIBI-Detector
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

For Windows:

```bash
.venv\Scripts\activate
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

Run the application locally:

```bash
python app.py
```

Open the application in your browser:

```text
http://localhost:5000
```

Make sure your device has an active webcam and camera permission is enabled.

---

## Screenshots

### Interface Tampilan Web

![Interface Tampilan Web](Result.png)

---

## Notes

Prediction quality may vary depending on lighting conditions, hand position, camera quality, and background complexity. For better results, use a clear background and stable hand position in front of the camera.

The full dataset is not stored directly in this repository to keep the repository lightweight. The dataset is available through the Kaggle link provided above.

---

## Acknowledgments

* [Google's MediaPipe](https://mediapipe.dev/)
* [TensorFlow Lite](https://www.tensorflow.org/lite)
* Universitas Prasetiya Mulya – Capstone Project 2025

---

## Contributors

- Yuki Resky Damanik
- Aprio Adam Triansyah