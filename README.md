# PADPredict – Non-Invasive Peripheral Artery Disease Detection

## Overview
PADPredict is a machine learning–based system for early detection and severity classification of **Peripheral Arterial Disease (PAD)** using **non-invasive physiological signals** – Laser Doppler Flowmetry (LDF), Photoplethysmography (PPG), and Electrocardiography (ECG).  
The system integrates **Random Forest** and **XGBoost** in an ensemble model, achieving **93% accuracy** and deployed via a Flask web application for real-time screening.

---

##  Features
- Uses **non-invasive signals**: LDF, PPG, ECG.
- **Ensemble ML model** (Random Forest + XGBoost) with soft voting.
- Classifies patients into **Non-PAD**, **Moderate PAD**, and **Severe PAD**.
- **Real-time web interface** for fast clinical decision support.
- Accuracy: **93%**, outperforming individual models.
