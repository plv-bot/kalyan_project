# Plant Disease Detection

A practical starter project for plant disease detection with:

- Image upload + symptom text input UI
- Flask backend API for prediction
- TensorFlow training pipeline for image classification
- Knowledge-driven symptom parser for multiple crops and diseases
- Offline dataset expansion utility for small datasets

## Project Structure

```text
PDD/
|-- backend/
|   |-- app.py
|   |-- inference.py
|   |-- symptom_rules.py
|   |-- data/
|   |   |-- symptom_knowledge.json
|   |   `-- disease_information.csv
|   |-- ml/
|   |   |-- train_model.py
|   |   `-- expand_dataset.py
|   `-- models/
|       `-- .gitkeep
|-- frontend/
|   |-- index.html
|   |-- css/
|   |   `-- style.css
|   `-- js/
|       `-- app.js
|-- dataset/
|   |-- train/
|   `-- val/
|-- uploads/
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Setup

1. Create virtual environment:

```powershell
python -m venv venv
```

2. Activate virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset Format

Use class-wise folders (you can add any crops/classes):

```text
dataset/
  train/
    healthy/
    tomato_early_blight/
    tomato_late_blight/
    rice_leaf_blast/
    grape_powdery_mildew/
  val/
    healthy/
    tomato_early_blight/
    tomato_late_blight/
    rice_leaf_blast/
    grape_powdery_mildew/
```

## Expand Small Dataset (Optional but Recommended)

If you have very few images per class, generate augmented images locally:

```powershell
python backend/ml/expand_dataset.py --dataset-root dataset --target-per-class 40
```

## Train Model

```powershell
python backend/ml/train_model.py --dataset-dir dataset/train --val-dir dataset/val --epochs 10
```

This saves:

- `backend/models/plant_disease_model.keras`
- `backend/models/class_names.json`

## Run Backend

```powershell
python backend/app.py
```

Open:

`http://127.0.0.1:5000`

## Symptom Intelligence Data

- `backend/data/symptom_knowledge.json` contains multi-crop disease keyword knowledge.
- `backend/data/disease_information.csv` contains disease summaries and management notes.
- Update these files to support more crops, diseases, and local symptom terms.
