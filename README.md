# Fake News Detector (Python / ML)

A Fake News Detection project built using **Python + Flask** and a trained ML model.  
The app predicts whether a news text is **Fake** or **Real**.

## Features
- Predict fake/real from input text
- Trained model saved as `model.joblib`
- Flask-based web interface

## Tech Stack
Python • Flask • scikit-learn • pandas • numpy

## Project Structure
- `app.py` / `main.py` — Flask app entry
- `train.py` — training script
- `model.joblib` — trained model
- `templates/` — HTML templates

## Dataset (Not included in this repo)
The dataset files are not uploaded to GitHub because they are large (GitHub upload/size limits).

To train the model yourself:
1. Download/prepare the dataset (e.g. `Fake.csv` and `True.csv`)
2. Place them in a local folder like `data/`
3. Update dataset paths in `train.py` if needed
4. Run:
   ```bash
   python train.py
