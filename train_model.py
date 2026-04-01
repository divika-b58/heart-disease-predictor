"""
Heart Disease Risk Predictor — Model Training Script
======================================================
Dataset : Cleveland Heart Disease Dataset
Download: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
Steps   : Download heart.csv → place in this folder → run this script
"""

import os, pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

os.makedirs("static/plots", exist_ok=True)
sns.set_theme(style="whitegrid")

# ── 1. Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv("heart.csv")
print(f"Shape: {df.shape}\nMissing:\n{df.isnull().sum()}")

# ── 2. EDA ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df["target"].value_counts().rename({0:"No Disease",1:"Disease"}).plot(
    kind="bar", ax=axes[0], color=["#4CAF50","#F44336"], edgecolor="white")
axes[0].set_title("Target Distribution", fontweight="bold")
axes[0].tick_params(axis="x", rotation=0)
sns.heatmap(df.corr(), annot=True, fmt=".1f", cmap="coolwarm",
            ax=axes[1], linewidths=0.5, annot_kws={"size":7})
axes[1].set_title("Feature Correlation Heatmap", fontweight="bold")
plt.tight_layout()
plt.savefig("static/plots/eda.png", dpi=120, bbox_inches="tight"); plt.close()

# Feature distributions
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, col in zip(axes.flatten(), ["age","trestbps","chol","thalach","oldpeak","ca","cp","slope"]):
    df[df["target"]==0][col].hist(ax=ax, alpha=0.6, label="No Disease", color="#4CAF50", bins=20)
    df[df["target"]==1][col].hist(ax=ax, alpha=0.6, label="Disease",    color="#F44336", bins=20)
    ax.set_title(col, fontweight="bold"); ax.legend(fontsize=8)
plt.suptitle("Feature Distributions by Target", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("static/plots/distributions.png", dpi=120, bbox_inches="tight"); plt.close()
print("EDA plots saved.")

# ── 3. Prep ───────────────────────────────────────────────────────────────────
X = df.drop("target", axis=1); y = df["target"]
feature_names = X.columns.tolist()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ── 4. SMOTE ─────────────────────────────────────────────────────────────────
X_train_res, y_train_res = SMOTE(random_state=42).fit_resample(X_train, y_train)

# ── 5. Pipeline ───────────────────────────────────────────────────────────────
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model",  GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42))
])

# ── 6. Cross Validation ───────────────────────────────────────────────────────
cv_scores = cross_val_score(pipeline, X_train_res, y_train_res,
                             cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy")
print(f"CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 7. Train & Evaluate ───────────────────────────────────────────────────────
pipeline.fit(X_train_res, y_train_res)
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]
auc    = roc_auc_score(y_test, y_prob)
print(f"Test Accuracy: {(y_pred==y_test).mean():.4f}  ROC-AUC: {auc:.4f}")
print(classification_report(y_test, y_pred, target_names=["No Disease","Disease"]))

# ── 8. Evaluation Plots ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
    display_labels=["No Disease","Disease"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix", fontweight="bold")
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color="#1F4E79", lw=2.5, label=f"AUC = {auc:.2f}")
axes[1].plot([0,1],[0,1],"k--"); axes[1].fill_between(fpr, tpr, alpha=0.1, color="#1F4E79")
axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR")
axes[1].set_title("ROC Curve", fontweight="bold"); axes[1].legend()
plt.tight_layout()
plt.savefig("static/plots/evaluation.png", dpi=120, bbox_inches="tight"); plt.close()

# Feature Importance
feat_df = pd.DataFrame({"Feature":feature_names, "Importance":pipeline.named_steps["model"].feature_importances_}).sort_values("Importance")
clrs = ["#1F4E79" if v > feat_df["Importance"].median() else "#90CAF9" for v in feat_df["Importance"]]
plt.figure(figsize=(9, 6))
plt.barh(feat_df["Feature"], feat_df["Importance"], color=clrs, edgecolor="white")
plt.title("Feature Importance", fontweight="bold"); plt.tight_layout()
plt.savefig("static/plots/feature_importance.png", dpi=120, bbox_inches="tight"); plt.close()
print("Evaluation plots saved.")

# ── 9. Save Model ─────────────────────────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump({"pipeline": pipeline, "features": feature_names}, f)
print("✅ model.pkl saved! → Run: python app.py")
