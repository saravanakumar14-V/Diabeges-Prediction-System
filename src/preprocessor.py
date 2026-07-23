"""
========================================================
  FILE: src/preprocessor.py
  PURPOSE: Clean and prepare data for Machine Learning
========================================================

CONCEPT FOR BEGINNERS:
  Raw data is messy. ML models need clean, well-formatted data.
  This file handles:
    1. Replacing impossible zeros with the column median
    2. Detecting and removing outliers (extreme values)
    3. Splitting data into Training and Testing sets
    4. Scaling features (making all numbers on same scale)
    5. Handling class imbalance with SMOTE
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def fix_impossible_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace biologically impossible zero values with the column median.

    WHY MEDIAN INSTEAD OF MEAN?
        Median is not affected by extreme outliers.
        For example, if most Glucose values are 100-150 but one is 500,
        the mean gets pulled high. Median stays representative.

    Args:
        df: Raw DataFrame

    Returns:
        df: DataFrame with zeros replaced by medians
    """
    print("🔧 Step 1: Fixing Impossible Zero Values...")

    # Make a copy so we don't modify the original data
    df = df.copy()

    # These columns cannot be zero in real life
    cols_with_invalid_zeros = [
        'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI'
    ]

    for col in cols_with_invalid_zeros:
        # Count zeros before fixing
        zero_count = (df[col] == 0).sum()

        if zero_count > 0:
            # Replace 0s with NaN (proper "missing" marker), then fill with median
            df[col] = df[col].replace(0, np.nan)
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

            print(f"   ✅ {col}: replaced {zero_count} zeros with median ({median_value:.2f})")

    print()
    return df


def remove_outliers(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    """
    Remove extreme outlier rows using the Z-Score method.

    WHAT IS AN OUTLIER?
        An outlier is an unusually extreme value that is very different
        from all other values. Example: BMI of 600 is clearly a data error.

    WHAT IS Z-SCORE?
        Z-Score tells us "how many standard deviations away from the mean"
        a value is. If Z > 3, it's an extreme outlier (3 sigma rule).

        Formula: Z = (value - mean) / standard_deviation

    Args:
        df: DataFrame with zeros fixed
        threshold: Z-score cutoff (default 3.0 = 3 standard deviations)

    Returns:
        df: DataFrame with outlier rows removed
    """
    print(f"🔧 Step 2: Removing Outliers (Z-score > {threshold})...")

    original_size = len(df)
    df = df.copy()

    # Only check the feature columns, not the target (Outcome)
    feature_cols = df.columns.drop('Outcome')

    # Calculate Z-scores for each value
    from scipy import stats
    z_scores = np.abs(stats.zscore(df[feature_cols]))

    # Keep rows where ALL z-scores are below the threshold
    mask = (z_scores < threshold).all(axis=1)
    df = df[mask]

    removed = original_size - len(df)
    print(f"   ✅ Removed {removed} outlier rows ({removed/original_size*100:.1f}%)")
    print(f"   📊 Remaining rows: {len(df)}\n")

    return df


def split_features_and_target(df: pd.DataFrame):
    """
    Separate the data into:
      - X: Features (inputs the model learns from)
      - y: Target (what we want to predict)

    ANALOGY:
        X = the patient's measurements (the clues)
        y = whether they have diabetes (the answer)
    """
    print("🔧 Step 3: Separating Features (X) and Target (y)...")

    X = df.drop('Outcome', axis=1)  # Everything except the target
    y = df['Outcome']               # Just the target column

    print(f"   ✅ X (Features) shape: {X.shape} → {X.shape[0]} patients, {X.shape[1]} features")
    print(f"   ✅ y (Target) shape:   {y.shape}\n")

    return X, y


def split_train_test(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Split data into Training and Testing sets.

    WHY DO WE SPLIT?
        We train the model on one portion of data (training set).
        Then we TEST it on data it has NEVER seen (test set).
        This tells us how well it will perform on real-world new patients.

    TYPICAL SPLIT: 80% training, 20% testing

    WHAT IS random_state?
        It's like a "seed" for randomness. Setting it to 42 means
        we always get the same split every time we run the code.
        This makes our experiments reproducible.

    Args:
        X: Feature matrix
        y: Target vector
        test_size: Fraction of data for testing (0.2 = 20%)
        random_state: Seed for reproducibility

    Returns:
        X_train, X_test, y_train, y_test
    """
    print("🔧 Step 4: Splitting into Train/Test Sets (80%/20%)...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Ensures both sets have the same class proportion
    )

    print(f"   ✅ Training set: {len(X_train)} patients")
    print(f"   ✅ Testing set:  {len(X_test)} patients\n")

    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Standardize features using StandardScaler.

    WHY DO WE SCALE?
        Features have very different ranges:
          - Glucose: 50–200
          - BMI: 18–70
          - Pregnancies: 0–17

        If we don't scale, models might think Glucose is more important
        just because its numbers are bigger. Scaling puts everyone on
        equal footing.

    STANDARD SCALING:
        Transforms each feature to have mean=0 and std=1.
        Formula: scaled_value = (value - mean) / std_deviation

    IMPORTANT RULE:
        Fit the scaler ONLY on training data, then transform both
        train and test. Never "fit" on test data — that would be
        data leakage (cheating)!

    Returns:
        X_train_scaled, X_test_scaled, scaler (save for new predictions)
    """
    print("🔧 Step 5: Scaling Features (StandardScaler)...")

    scaler = StandardScaler()

    # Learn mean and std from TRAINING data only
    X_train_scaled = scaler.fit_transform(X_train)

    # Apply the SAME transformation to test data
    X_test_scaled = scaler.transform(X_test)

    print("   ✅ Features scaled to mean=0, std=1")
    print(f"   📊 Scaled train shape: {X_train_scaled.shape}")
    print(f"   📊 Scaled test shape:  {X_test_scaled.shape}\n")

    return X_train_scaled, X_test_scaled, scaler


def handle_class_imbalance(X_train, y_train):
    """
    Use SMOTE to handle class imbalance.

    WHAT IS CLASS IMBALANCE?
        Our dataset has ~65% non-diabetic and ~35% diabetic.
        Models trained on imbalanced data tend to be biased toward
        the majority class (predicting everyone as non-diabetic!).

    WHAT IS SMOTE?
        Synthetic Minority Over-sampling TEchnique.
        It creates SYNTHETIC (fake but realistic) new examples
        of the minority class (diabetic patients) by interpolating
        between existing minority examples.

        This makes the classes balanced without losing data.

    Args:
        X_train: Training features (must already be scaled)
        y_train: Training labels

    Returns:
        X_resampled, y_resampled: Balanced training data
    """
    print("🔧 Step 6: Handling Class Imbalance with SMOTE...")

    before_counts = y_train.value_counts()
    print(f"   Before SMOTE → Non-Diabetic: {before_counts[0]}, Diabetic: {before_counts[1]}")

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    after_counts = pd.Series(y_resampled).value_counts()
    print(f"   After SMOTE  → Non-Diabetic: {after_counts[0]}, Diabetic: {after_counts[1]}")
    print(f"   ✅ Classes are now balanced!\n")

    return X_resampled, y_resampled


def full_preprocessing_pipeline(df: pd.DataFrame):
    """
    Run the complete preprocessing pipeline in one function.

    This is the main function you call from main.py.
    It runs all 6 steps in order.

    Returns:
        X_train, X_test, y_train, y_test: Ready-to-use data
        scaler: Fitted scaler (save for predicting new patients)
        feature_names: List of feature column names
    """
    print("\n" + "=" * 60)
    print("     🛠️  PREPROCESSING PIPELINE")
    print("=" * 60 + "\n")

    # Step 1: Fix zero values
    df = fix_impossible_zeros(df)

    # Step 2: Remove outliers
    df = remove_outliers(df)

    # Step 3: Split X and y
    X, y = split_features_and_target(df)
    feature_names = list(X.columns)

    # Step 4: Train/Test split
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    # Step 5: Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Step 6: Handle class imbalance
    X_train_balanced, y_train_balanced = handle_class_imbalance(X_train_scaled, y_train)

    print("✅ Preprocessing complete! Data is ready for model training.\n")

    return (
        X_train_balanced, X_test_scaled,
        y_train_balanced, y_test,
        scaler, feature_names
    )
