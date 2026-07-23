"""
========================================================
  FILE: src/data_loader.py
  PURPOSE: Load the dataset and display basic information
========================================================

CONCEPT FOR BEGINNERS:
  Before training any model, we need to UNDERSTAND our data.
  This file loads the CSV file and shows us:
    - How many rows and columns are there?
    - What do the first few rows look like?
    - Are there any missing values?
    - What are the data types?
"""

import pandas as pd
import numpy as np
import os


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the diabetes dataset from a CSV file.

    Args:
        filepath: Path to the CSV file

    Returns:
        df: A pandas DataFrame containing the data

    WHAT IS A DATAFRAME?
        Think of it like an Excel spreadsheet in Python.
        Rows = patients, Columns = measurements/features
    """
    # Check if the file actually exists
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n❌ Dataset not found at: {filepath}\n"
            "📥 Please download 'diabetes.csv' from:\n"
            "   https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database\n"
            "   and place it in the 'data/' folder.\n"
        )

    print(f"✅ Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)
    print(f"✅ Dataset loaded successfully!\n")
    return df


def explore_data(df: pd.DataFrame) -> None:
    """
    Print a comprehensive overview of the dataset.

    This is called Exploratory Data Analysis (EDA) - Step 1 of any ML project.
    We want to answer: "What does our data look like?"
    """

    print("=" * 60)
    print("          📊 DATASET OVERVIEW")
    print("=" * 60)

    # ── Basic Shape ──────────────────────────────────────────────
    rows, cols = df.shape
    print(f"\n📐 Shape of Dataset:")
    print(f"   • Rows (patients)  : {rows}")
    print(f"   • Columns (features): {cols}")

    # ── Column Names ─────────────────────────────────────────────
    print(f"\n📋 Column Names:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i:2}. {col}")

    # ── First 5 Rows ─────────────────────────────────────────────
    print(f"\n🔍 First 5 Rows of Data:")
    print(df.head().to_string())

    # ── Data Types ───────────────────────────────────────────────
    print(f"\n🔢 Data Types of Each Column:")
    print(df.dtypes.to_string())

    # ── Missing Values ───────────────────────────────────────────
    print(f"\n❓ Missing Values Check:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("   ✅ No missing values found!")
    else:
        print(missing[missing > 0])

    # ── Basic Statistics ─────────────────────────────────────────
    print(f"\n📈 Basic Statistics (min, max, mean, etc.):")
    print(df.describe().round(2).to_string())

    # ── Target Distribution ──────────────────────────────────────
    print(f"\n🎯 Target Variable Distribution (Outcome):")
    counts = df['Outcome'].value_counts()
    total = len(df)
    print(f"   • Non-Diabetic (0): {counts[0]} patients ({counts[0]/total*100:.1f}%)")
    print(f"   • Diabetic     (1): {counts[1]} patients ({counts[1]/total*100:.1f}%)")

    # Check for class imbalance
    ratio = counts[0] / counts[1]
    if ratio > 1.5:
        print(f"\n   ⚠️  Class Imbalance detected (ratio = {ratio:.2f})")
        print("   We'll handle this during preprocessing!")
    else:
        print("\n   ✅ Classes are reasonably balanced.")

    print("\n" + "=" * 60)


def check_zero_values(df: pd.DataFrame) -> None:
    """
    Check for biologically impossible zero values.

    IMPORTANT NOTE:
        In this dataset, zeros in certain columns are NOT real zeros.
        For example: BloodPressure = 0 is medically impossible.
        These are actually MISSING VALUES disguised as zeros!
        We need to find and fix them.
    """
    print("\n🔬 Checking for Biologically Impossible Zero Values:")
    print("   (Some columns cannot be 0 in real life)\n")

    # Columns where 0 is impossible medically
    impossible_zero_cols = [
        'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI'
    ]

    for col in impossible_zero_cols:
        zero_count = (df[col] == 0).sum()
        zero_pct = zero_count / len(df) * 100
        status = "⚠️  NEEDS FIXING" if zero_count > 0 else "✅ OK"
        print(f"   {col:30}: {zero_count:3} zeros ({zero_pct:.1f}%) → {status}")

    print("\n   These zeros will be treated as missing and filled in preprocessing.")


if __name__ == "__main__":
    # Test this file independently
    df = load_data("../data/diabetes.csv")
    explore_data(df)
    check_zero_values(df)
