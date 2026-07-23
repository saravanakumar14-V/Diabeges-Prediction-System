# 🩺 Diabetes Prediction System
### A Professional Machine Learning Project

---

## 📌 Project Overview

This project builds a **machine learning system** that predicts whether a patient has diabetes based on diagnostic measurements. It uses the famous **Pima Indians Diabetes Dataset** from the UCI Machine Learning Repository.

### What this project covers:
- Exploratory Data Analysis (EDA)
- Data Cleaning & Preprocessing
- Feature Engineering
- Training Multiple ML Models
- Model Evaluation & Comparison
- Saving & Loading the Best Model
- Making Predictions on New Data

---

## 📁 Project Structure

```
diabetes_prediction/
│
├── data/
│   └── diabetes.csv              ← Dataset goes here
│
├── src/
│   ├── data_loader.py            ← Load & understand data
│   ├── preprocessor.py           ← Clean & prepare data
│   ├── eda.py                    ← Exploratory Data Analysis
│   ├── model_trainer.py          ← Train ML models
│   ├── evaluator.py              ← Evaluate model performance
│   └── predictor.py              ← Make predictions on new data
│
├── models/
│   └── best_model.pkl            ← Saved trained model (auto-generated)
│
├── reports/
│   └── model_report.txt          ← Auto-generated performance report
│
├── main.py                       ← 🚀 Run this file to train everything
├── predict_new.py                ← Use trained model for new predictions
├── requirements.txt              ← Python packages needed
└── README.md                     ← You are here!
```

---

## 🚀 How to Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Download the dataset
- Go to: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- Download `diabetes.csv` and place it in the `data/` folder

### Step 3: Train the model
```bash
python main.py
```

### Step 4: Make predictions
```bash
python predict_new.py
```

---

## 📊 Dataset Features

| Feature | Description |
|---------|-------------|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-Hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function (genetic risk) |
| Age | Age in years |
| Outcome | 1 = Diabetic, 0 = Not Diabetic (**Target**) |

---

## 🤖 Models Used

1. **Logistic Regression** - Simple, interpretable baseline
2. **Decision Tree** - Easy to visualize and explain
3. **Random Forest** - Powerful ensemble method
4. **Support Vector Machine (SVM)** - Great for classification
5. **K-Nearest Neighbors (KNN)** - Distance-based classifier
6. **XGBoost** - State-of-the-art gradient boosting

---

## 📈 Evaluation Metrics

- **Accuracy** - Overall correct predictions
- **Precision** - Of predicted diabetic, how many actually are?
- **Recall** - Of actual diabetic, how many did we catch?
- **F1-Score** - Balance between Precision and Recall
- **ROC-AUC** - Model's ability to distinguish classes
- **Confusion Matrix** - Detailed breakdown of predictions
