"""
========================================================
  FILE: src/predictor.py
  PURPOSE: Save/load models and make predictions on new patients
========================================================

CONCEPT FOR BEGINNERS:
  After training, we SAVE the model to disk.
  Later, we can LOAD it without retraining (which saves time).
  Then we use it to predict on brand new patient data.

  We use the 'joblib' library for saving/loading.
  Think of it like saving a Word document and opening it later.
"""

import numpy as np
import pandas as pd
import joblib
import os
from typing import Union


def save_model_artifacts(model, scaler, feature_names: list,
                         model_name: str, models_dir: str = "models") -> None:
    """
    Save the trained model, scaler, and metadata to disk.

    WHY SAVE BOTH MODEL AND SCALER?
        When predicting on new patients, we must scale their data
        using the SAME scaler that was fitted during training.
        If we use a different scaler, predictions will be wrong!

    Args:
        model: Trained ML model
        scaler: Fitted StandardScaler
        feature_names: List of feature column names
        model_name: Name of the model (used in filenames)
        models_dir: Directory to save artifacts
    """
    os.makedirs(models_dir, exist_ok=True)

    # Save the trained model
    model_path = os.path.join(models_dir, 'best_model.pkl')
    joblib.dump(model, model_path)

    # Save the scaler (CRITICAL — must use same scaler for new data)
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)

    # Save metadata
    metadata = {
        'model_name': model_name,
        'feature_names': feature_names,
        'n_features': len(feature_names)
    }
    metadata_path = os.path.join(models_dir, 'metadata.pkl')
    joblib.dump(metadata, metadata_path)

    print(f"\n💾 Model artifacts saved:")
    print(f"   • Model   : {model_path}")
    print(f"   • Scaler  : {scaler_path}")
    print(f"   • Metadata: {metadata_path}")


def load_model_artifacts(models_dir: str = "models") -> tuple:
    """
    Load the saved model, scaler, and metadata from disk.

    Returns:
        model, scaler, metadata (dict with feature_names etc.)
    """
    model_path    = os.path.join(models_dir, 'best_model.pkl')
    scaler_path   = os.path.join(models_dir, 'scaler.pkl')
    metadata_path = os.path.join(models_dir, 'metadata.pkl')

    for path in [model_path, scaler_path, metadata_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"\n❌ Model file not found: {path}\n"
                "   Please run main.py first to train and save the model.\n"
            )

    model    = joblib.load(model_path)
    scaler   = joblib.load(scaler_path)
    metadata = joblib.load(metadata_path)

    print(f"✅ Loaded model: {metadata['model_name']}")
    print(f"   Features: {metadata['feature_names']}")

    return model, scaler, metadata


def predict_patient(
    model,
    scaler,
    feature_names: list,
    patient_data: Union[dict, pd.DataFrame]
) -> dict:
    """
    Predict diabetes risk for a new patient.

    HOW IT WORKS:
        1. Convert patient data to the right format
        2. Scale the data using the trained scaler
        3. Get the model's prediction (0 or 1)
        4. Get the probability (how confident is the model?)
        5. Return a human-readable result

    Args:
        model: Loaded trained model
        scaler: Loaded fitted scaler
        feature_names: List of features the model expects
        patient_data: dict or DataFrame with patient measurements

    Returns:
        result dict with prediction, probability, and risk level
    """
    # Convert dict to DataFrame if needed
    if isinstance(patient_data, dict):
        patient_df = pd.DataFrame([patient_data])
    else:
        patient_df = patient_data.copy()

    # Ensure correct column order
    patient_df = patient_df[feature_names]

    # Scale the input data using the SAME scaler from training
    patient_scaled = scaler.transform(patient_df)

    # Get prediction (0 = no diabetes, 1 = diabetes)
    prediction = model.predict(patient_scaled)[0]

    # Get probability (confidence score)
    if hasattr(model, 'predict_proba'):
        probability = model.predict_proba(patient_scaled)[0][1]
    else:
        probability = float(prediction)

    # Determine risk level
    if probability < 0.30:
        risk_level = "🟢 LOW RISK"
        advice = "Diabetes risk is low. Maintain a healthy lifestyle."
    elif probability < 0.60:
        risk_level = "🟡 MODERATE RISK"
        advice = "Some risk indicators present. Consult a doctor and monitor health."
    else:
        risk_level = "🔴 HIGH RISK"
        advice = "High risk of diabetes. Please consult a medical professional immediately."

    result = {
        'prediction': int(prediction),
        'prediction_label': 'Diabetic' if prediction == 1 else 'Non-Diabetic',
        'probability': float(probability),
        'risk_level': risk_level,
        'advice': advice
    }

    return result


def print_prediction_result(result: dict, patient_data: dict) -> None:
    """
    Pretty-print a prediction result.
    """
    print("\n" + "=" * 60)
    print("     🩺 DIABETES PREDICTION RESULT")
    print("=" * 60)

    print("\n📋 Patient Data:")
    for key, value in patient_data.items():
        print(f"   {key:<30}: {value}")

    print("\n🎯 Prediction:")
    print(f"   Outcome       : {result['prediction_label'].upper()}")
    print(f"   Probability   : {result['probability']*100:.1f}% chance of diabetes")
    print(f"   Risk Level    : {result['risk_level']}")

    print("\n💡 Medical Advice:")
    print(f"   {result['advice']}")

    print("\n⚠️  DISCLAIMER:")
    print("   This is an AI-based prediction tool for EDUCATIONAL purposes only.")
    print("   It is NOT a substitute for professional medical diagnosis.")
    print("   Always consult a qualified doctor for medical decisions.")
    print("=" * 60 + "\n")
