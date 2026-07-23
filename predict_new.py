"""
========================================================
  FILE: predict_new.py  ← Run after main.py
  PURPOSE: Use the saved model to predict for new patients

  HOW TO RUN:
      python predict_new.py

  PREREQUISITE:
      You must have run main.py first to train and save the model.
========================================================
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.predictor import load_model_artifacts, predict_patient, print_prediction_result


def main():
    print("\n" + "=" * 60)
    print("     🩺 DIABETES PREDICTION — NEW PATIENT")
    print("=" * 60)

    # ── Step 1: Load the saved model ─────────────────────────────
    print("\n📂 Loading saved model...")
    model, scaler, metadata = load_model_artifacts("models")
    feature_names = metadata['feature_names']

    # ── Step 2: Define Patient Data ──────────────────────────────
    # Edit these values to test different patients!
    # Reference ranges:
    #   Pregnancies           : Number (0-17)
    #   Glucose               : 70-200 mg/dL (>126 is diabetic range)
    #   BloodPressure         : 60-100 mmHg
    #   SkinThickness         : 10-50 mm
    #   Insulin               : 16-166 mu U/ml
    #   BMI                   : 18.5-40+ kg/m²
    #   DiabetesPedigreeFunction: 0.0-2.5 (genetic risk factor)
    #   Age                   : 21+ years

    # ── Example 1: Higher risk patient ───────────────────────────
    patient_1 = {
        'Pregnancies': 6,
        'Glucose': 148,
        'BloodPressure': 72,
        'SkinThickness': 35,
        'Insulin': 125,
        'BMI': 33.6,
        'DiabetesPedigreeFunction': 0.627,
        'Age': 50
    }

    # ── Example 2: Lower risk patient ────────────────────────────
    patient_2 = {
        'Pregnancies': 1,
        'Glucose': 89,
        'BloodPressure': 66,
        'SkinThickness': 23,
        'Insulin': 94,
        'BMI': 28.1,
        'DiabetesPedigreeFunction': 0.167,
        'Age': 21
    }

    # ── Example 3: Borderline case ───────────────────────────────
    patient_3 = {
        'Pregnancies': 3,
        'Glucose': 120,
        'BloodPressure': 70,
        'SkinThickness': 30,
        'Insulin': 100,
        'BMI': 31.0,
        'DiabetesPedigreeFunction': 0.400,
        'Age': 35
    }

    # ── Step 3: Get Predictions ───────────────────────────────────
    patients = [
        ("Patient 1 — Higher Risk Profile", patient_1),
        ("Patient 2 — Lower Risk Profile",  patient_2),
        ("Patient 3 — Borderline Profile",  patient_3),
    ]

    for label, patient in patients:
        print(f"\n{'─' * 60}")
        print(f"  {label}")
        result = predict_patient(model, scaler, feature_names, patient)
        print_prediction_result(result, patient)

    # ── Step 4: Interactive mode ─────────────────────────────────
    print("\n" + "=" * 60)
    print("  📝 ENTER YOUR OWN PATIENT DATA")
    print("=" * 60)

    try_custom = input("\nWould you like to enter custom patient data? (y/n): ").strip().lower()

    if try_custom == 'y':
        custom_patient = {}
        print("\nEnter values for each feature (press Enter for each):\n")

        prompts = {
            'Pregnancies':              "  Pregnancies (0-17): ",
            'Glucose':                  "  Glucose mg/dL (70-200): ",
            'BloodPressure':            "  Blood Pressure mmHg (60-100): ",
            'SkinThickness':            "  Skin Thickness mm (10-50): ",
            'Insulin':                  "  Insulin mu U/ml (16-166): ",
            'BMI':                      "  BMI kg/m² (18-45): ",
            'DiabetesPedigreeFunction': "  Diabetes Pedigree (0.0-2.5): ",
            'Age':                      "  Age (years): "
        }

        for feature in feature_names:
            while True:
                try:
                    value = float(input(prompts.get(feature, f"  {feature}: ")))
                    custom_patient[feature] = value
                    break
                except ValueError:
                    print("   ⚠️  Please enter a valid number.")

        result = predict_patient(model, scaler, feature_names, custom_patient)
        print_prediction_result(result, custom_patient)


if __name__ == "__main__":
    main()
