from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("PAD_Dataset.csv")
print("📥 Dataset loaded with shape:", df.shape)

# Encode labels
x = df[["LDF_BloodFlow_mL_min", "PPG", "ECG"]]
y = LabelEncoder().fit_transform(df["Group"])
print("🔢 Features and labels extracted.")

# Train-Test Split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
print("🧪 Data split into training and testing sets.")

# Feature Engineering
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train)
x_test_poly = poly.transform(x_test)
print("➕ Polynomial features added.")

# Feature Scaling
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train_poly)
x_test_scaled = scaler.transform(x_test_poly)
print("📊 Features scaled.")

# PCA
pca = PCA(n_components=0.95)
x_train_pca = pca.fit_transform(x_train_scaled)
x_test_pca = pca.transform(x_test_scaled)
print("📉 PCA applied. Retained components:", pca.n_components_)

# Models
rf_model = RandomForestClassifier(n_estimators=300, max_depth=15, class_weight='balanced', random_state=42)
xgb_model = XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=8,
                          subsample=0.8, colsample_bytree=0.8,
                          use_label_encoder=False, eval_metric='mlogloss', random_state=42)

# Training
rf_model.fit(x_train_pca, y_train)
xgb_model.fit(x_train_pca, y_train)
print("🤖 Models trained (RandomForest & XGBoost).")

# Ensemble
ensemble = VotingClassifier(estimators=[
    ('rf', rf_model),
    ('xgb', xgb_model)
], voting='soft')
ensemble.fit(x_train_pca, y_train)
print("🧠 VotingClassifier (ensemble) trained.")

# Prediction & Evaluation
y_pred = ensemble.predict(x_test_pca)
print("✅ Ensemble Accuracy:", accuracy_score(y_test, y_pred))

print("📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Non PAD", "Moderate PAD", "Severe PAD"]))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("📊 Confusion matrix saved as image.")

# PAD label converter
def convert_prediction(prediction):
    if prediction == 0:
        return "Non PAD"
    elif prediction == 1:
        return "Moderate PAD"
    elif prediction == 2:
        return "Severe PAD"
    else:
        return "Invalid Prediction"

# Flask app
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    ldf_val = ppg_val = ecg_val = ''
    if request.method == "POST":
        try:
            ldf_val = request.form["ldf"]
            ppg_val = request.form["ppg"]
            ecg_val = request.form["ecg"]

            print(f"📥 Received Input: LDF={ldf_val}, PPG={ppg_val}, ECG={ecg_val}")

            ldf = float(ldf_val)
            ppg = float(ppg_val)
            ecg = float(ecg_val)

            features = np.array([[ldf, ppg, ecg]])
            features_poly = poly.transform(features)
            features_scaled = scaler.transform(features_poly)
            features_pca = pca.transform(features_scaled)
            pred = ensemble.predict(features_pca)[0]

            prediction = convert_prediction(pred)
            print("🔮 Prediction:", prediction)

        except Exception as e:
            prediction = f"Error: {str(e)}"
            print("❌ Error during prediction:", str(e))

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    print("🚀 Starting Flask app...")
    app.run(debug=True, use_reloader=False)
