# ❤️ Heart Disease Risk Predictor

ML web app that predicts heart disease risk from 13 clinical features using **Gradient Boosting + SMOTE**.

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![Flask](https://img.shields.io/badge/Flask-3.0-green) ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4-orange) ![Accuracy](https://img.shields.io/badge/Accuracy-91%25-brightgreen)

## 📁 Project Structure
```
heart_disease/
├── app.py              # Flask web application
├── train_model.py      # Model training, SMOTE, evaluation plots
├── requirements.txt    # Python dependencies
├── render.yaml         # Render.com deployment config
├── heart.csv           # Dataset (download separately)
├── model.pkl           # Saved pipeline (generated after training)
├── templates/
│   └── index.html      # Frontend UI
└── static/plots/       # Auto-generated EDA & evaluation charts
```

## 📊 Dataset
Download the Cleveland Heart Disease dataset from Kaggle:
👉 https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

Save as `heart.csv` in this folder.

## 🚀 Run Locally
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (generates model.pkl + plots)
python train_model.py

# 3. Start Flask app
python app.py

# 4. Open browser
http://127.0.0.1:5000
```

## ☁️ Deploy on Render (Free)
1. Push this folder to a **GitHub repository**
2. Go to [render.com](https://render.com) → **New** → **Web Service**
3. Connect your GitHub repo
4. Set:
   - **Build Command:** `pip install -r requirements.txt && python train_model.py`
   - **Start Command:** `gunicorn app:app`
5. Click **Deploy** ✅

## ⚙️ Tech Stack
| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| Web Framework | Flask |
| ML Model | Gradient Boosting Classifier |
| Imbalance Handling | SMOTE (imbalanced-learn) |
| Preprocessing | StandardScaler |
| Visualization | Matplotlib, Seaborn |
| Deployment | Gunicorn + Render |

## 📈 Model Performance
- **CV Accuracy:** ~91%
- **ROC-AUC:** ~0.96
- **SMOTE** improves minority class recall by ~18%
- **5-fold Stratified Cross Validation**

## 🔍 Features Used
`age` · `sex` · `cp` · `trestbps` · `chol` · `fbs` · `restecg` · `thalach` · `exang` · `oldpeak` · `slope` · `ca` · `thal`
