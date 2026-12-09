# Face Verification System: Model Deployment

**A Streamlit web app that verifies people's identities from an uploaded photo or a live camera capture, using face embeddings.**

![Python](https://img.shields.io/badge/python-3.x-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![dlib](https://img.shields.io/badge/face__recognition-dlib-008080)

It turns a face recognition model into an easy-to-use verification tool.

---

## Features

- **Two input modes:** upload an image, or take a photo with your webcam.
- **Embedding-based matching:** faces are encoded with `face_recognition` (dlib) and compared with a database of stored embeddings by face distance.
- **Adjustable confidence threshold:** a sidebar slider (50–100%, default 75%) controls how strict a match must be.
- **Multiple faces:** every face found in the image is checked separately.
- **Verification history:** each result is logged with a timestamp and confidence to `verification_log.csv` and shown in the app.

## How it works

1. Known faces are stored as 128-dimensional embeddings with their labels in `face_embeddings.pkl`.
2. For each detected face in the input, the app computes its embedding and finds the closest known face.
3. Confidence is calculated as `100 × (1 − distance / 0.6)`. A face is **Verified** only if its distance is below the 0.6 tolerance **and** its confidence is at or above the selected threshold. Otherwise it is reported as **Non Verified**.

## Repository structure

```
├── streamlit_app.py        # The web app
├── face_embeddings.pkl     # Known face embeddings and labels
├── verification_log.csv    # Verification history
├── requirements.txt        # Python dependencies
├── packages.txt            # System packages for Streamlit Community Cloud (dlib build)
└── logo.jpg
```

## Getting started

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

> `face_recognition` depends on **dlib**, which needs CMake and a C++ compiler to build. On Streamlit Community Cloud, `packages.txt` installs the system packages it needs.

## Tech stack

Streamlit · face_recognition (dlib) · OpenCV · NumPy · pandas · Pillow

## Author

**Nour Ezz** · [GitHub](https://github.com/nourezz123) · [LinkedIn](https://www.linkedin.com/in/nourezz)
