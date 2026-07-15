# Rainfall Cloud Classifier

A Django web application that classifies cloud images and provides a rainfall-risk advisory. The project uses a TensorFlow/Keras Xception-based model for image classification, with a lightweight fallback heuristic when the model cannot be loaded.

## Overview

This project allows users to upload an image of clouds and receive a prediction such as:

- No Rain
- Light Rain
- Heavy Rain

It also returns a confidence score and a short advisory message to help interpret the result.

## Features

- Upload cloud images through a simple web interface
- Predict rainfall risk from image input
- Display confidence scores and advisory recommendations
- Support a fallback heuristic engine if TensorFlow or the model file is unavailable
- Train a custom image classifier from a labeled dataset

## Tech Stack

- Python
- Django
- TensorFlow / Keras
- NumPy
- Pillow
- SQLite

## Project Structure

```text
mymodel_project/
├── manage.py
├── train_model.py
├── xception_rainfall_model.keras
├── media/
├── mymodel_project/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
└── predictor/
    ├── apps.py
    ├── model_pipeline.py
    ├── urls.py
    ├── views.py
    └── templates/predictor/index.html
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd mymodel_project
```

### 2. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install django numpy pillow tensorflow
```

### 4. Run the development server

```bash
python manage.py runserver
```

Then open:

```text
http://127.0.0.1:8000/
```

## How It Works

1. A user uploads a cloud image through the web app.
2. The Django view saves the image and sends it to the prediction pipeline.
3. The model predicts the rainfall category.
4. The app returns the prediction, confidence level, and a practical advisory message.

## Training the Model

To train your own model, organize your dataset into directories named after the target classes, for example:

```text
data/
├── No Rain/
├── Light Rain/
└── Heavy Rain/
```

Then run:

```bash
python train_model.py --data-dir path/to/data --output xception_rainfall_model.keras --epochs 5 --batch-size 32
```

## Notes

- The app includes a pretrained model file named `xception_rainfall_model.keras`.
- If the model file is missing or TensorFlow is unavailable, the app automatically switches to a heuristic-based fallback mode.
- For production deployments, be sure to update secret settings and disable debug mode.

## License

This project is provided for educational and demonstration purposes.
