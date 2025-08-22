# Credit Card Fraud Detection

## 📌 Project Overview
This project focuses on detecting fraudulent credit card transactions using machine learning models.  
Fraud detection is challenging due to class imbalance (very few fraud cases compared to normal transactions).  
We apply **SMOTE (Synthetic Minority Oversampling Technique)** to balance the dataset and test multiple models.

---

## 🛠️ Dataset
The dataset comes from **Kaggle Credit Card Fraud Detection**, containing anonymized transaction data with features `V1, V2, ..., V28`, along with:
- `Time`
- `Amount`
- `Class` (Target: 0 = Non-Fraud, 1 = Fraud)

---

## 🔍 Workflow
1. **Data Preprocessing**
   - Checked missing values.
   - Standardized numerical features.
   - Handled class imbalance with **SMOTE**.

2. **Model Training**
   - Logistic Regression
   - Random Forest Classifier
   - Gradient Boosting Classifier  

3. **Evaluation Metrics**
   - Accuracy
   - ROC-AUC Score
   - Confusion Matrix
   - Classification Report (Precision, Recall, F1)

---

## 📊 Results
- Logistic Regression performed well on balanced data.  
- Random Forest & Gradient Boosting provided stronger performance but required more computation.  
- Final metrics included **Accuracy, ROC-AUC, and Confusion Matrices** for each model.  

---

## 🚀 Future Improvements
- Hyperparameter tuning with **GridSearchCV**.  
- Trying deep learning models like LSTMs for sequential transaction detection.  
- Exploring anomaly detection techniques.

---

## 🧑‍💻 Author
Project developed by Mahdiar with guidance from GPT.
