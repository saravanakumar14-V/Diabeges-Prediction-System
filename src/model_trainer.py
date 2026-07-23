"""
========================================================
  FILE: src/model_trainer.py
  PURPOSE: Train and tune multiple ML models
========================================================

CONCEPT FOR BEGINNERS:
  We train 6 different ML models and compare them.
  Each model has a different "learning strategy":

  1. Logistic Regression  → Draws a straight decision boundary
  2. Decision Tree        → Makes yes/no decisions like a flowchart
  3. Random Forest        → Combines many Decision Trees (ensemble)
  4. SVM                  → Finds the widest possible margin between classes
  5. KNN                  → Classifies based on nearest neighbors
  6. XGBoost              → Powerful boosting method (wins Kaggle competitions!)

  We also use:
  - Cross-Validation: A smarter way to evaluate models
  - Hyperparameter Tuning: Finding the best model settings
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
import warnings
warnings.filterwarnings('ignore')


def get_all_models() -> dict:
    """
    Define all 6 ML models with default settings.

    WHAT IS A HYPERPARAMETER?
        A hyperparameter is a setting that YOU control before training.
        Examples: how many trees in the forest, max depth of a tree, etc.
        They are NOT learned from data — you set them manually.

    The default values here are reasonable starting points.
    We'll tune them later with GridSearchCV.

    Returns:
        Dictionary of {model_name: model_object}
    """
    models = {
        # ── 1. Logistic Regression ────────────────────────────────
        # Despite its name, it's used for CLASSIFICATION.
        # It models the probability that a patient is diabetic.
        # C controls regularization strength (prevents overfitting).
        'Logistic Regression': LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42
        ),

        # ── 2. Decision Tree ──────────────────────────────────────
        # Splits data using yes/no questions like a flowchart.
        # Example: "Is Glucose > 127? If yes → likely diabetic"
        # max_depth prevents the tree from getting too complex (overfitting).
        'Decision Tree': DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        ),

        # ── 3. Random Forest ─────────────────────────────────────
        # Builds MANY decision trees on random subsets of data.
        # Final prediction = majority vote across all trees.
        # More robust than a single tree.
        'Random Forest': RandomForestClassifier(
            n_estimators=100,   # Number of trees
            max_depth=10,
            random_state=42,
            n_jobs=-1           # Use all CPU cores
        ),

        # ── 4. Support Vector Machine (SVM) ──────────────────────
        # Finds the hyperplane that best separates the two classes
        # with the maximum possible "margin" (gap between classes).
        # kernel='rbf' handles non-linear decision boundaries.
        'SVM': SVC(
            kernel='rbf',
            C=1.0,
            probability=True,   # Needed for ROC curve later
            random_state=42
        ),

        # ── 5. K-Nearest Neighbors (KNN) ─────────────────────────
        # To classify a new patient, find the K most similar patients
        # in training data and take a majority vote.
        # k=5 means we look at 5 nearest neighbors.
        'KNN': KNeighborsClassifier(
            n_neighbors=5,
            metric='euclidean'
        ),

        # ── 6. XGBoost ───────────────────────────────────────────
        # eXtreme Gradient Boosting — an industry favorite.
        # Builds trees SEQUENTIALLY where each tree corrects
        # the mistakes of the previous one.
        'XGBoost': XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        )
    }

    return models


def cross_validate_all_models(models: dict, X_train, y_train, cv_folds: int = 5) -> pd.DataFrame:
    """
    Evaluate all models using Stratified K-Fold Cross-Validation.

    WHAT IS CROSS-VALIDATION?
        Instead of splitting data once (train/test), we split it K times.
        Each time, a different portion is used as the "test" set.
        Final score = average of all K folds.

        This gives a more reliable estimate of model performance
        because it's tested on different portions of data.

    WHAT IS STRATIFIED K-FOLD?
        "Stratified" means each fold keeps the same class ratio
        (e.g., 65% non-diabetic, 35% diabetic in each fold).

    Args:
        models: Dictionary of models
        X_train: Training features
        y_train: Training labels
        cv_folds: Number of cross-validation folds (default 5)

    Returns:
        results_df: DataFrame with mean and std scores for each model
    """
    print("\n" + "=" * 60)
    print("     🔄 CROSS-VALIDATION (5-Fold)")
    print("=" * 60)
    print(f"   Training & evaluating {len(models)} models...\n")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = []

    for name, model in models.items():
        print(f"   🔄 Training: {name}...", end='', flush=True)

        # Calculate multiple metrics in one go
        accuracy_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                          scoring='accuracy', n_jobs=-1)
        f1_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                    scoring='f1', n_jobs=-1)
        roc_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                     scoring='roc_auc', n_jobs=-1)

        results.append({
            'Model': name,
            'CV Accuracy': accuracy_scores.mean(),
            'Accuracy Std': accuracy_scores.std(),
            'CV F1-Score': f1_scores.mean(),
            'F1 Std': f1_scores.std(),
            'CV ROC-AUC': roc_scores.mean(),
            'ROC-AUC Std': roc_scores.std()
        })

        print(f" Accuracy={accuracy_scores.mean():.4f} ± {accuracy_scores.std():.4f}")

    results_df = pd.DataFrame(results).sort_values('CV ROC-AUC', ascending=False)

    print("\n📊 Cross-Validation Results Summary:")
    print("-" * 65)
    print(f"{'Model':<25} {'Accuracy':>10} {'F1-Score':>10} {'ROC-AUC':>10}")
    print("-" * 65)
    for _, row in results_df.iterrows():
        print(f"{row['Model']:<25} {row['CV Accuracy']:>9.4f} "
              f"{row['CV F1-Score']:>10.4f} {row['CV ROC-AUC']:>10.4f}")
    print("-" * 65)

    best_model = results_df.iloc[0]['Model']
    print(f"\n🏆 Best model by ROC-AUC: {best_model}\n")

    return results_df


def tune_best_model(model_name: str, model, X_train, y_train) -> tuple:
    """
    Hyperparameter tuning using GridSearchCV.

    WHAT IS HYPERPARAMETER TUNING?
        Instead of guessing the best settings, we TRY ALL COMBINATIONS
        and pick the one that gives the best cross-validation score.

    WHAT IS GRIDSEARCHCV?
        "Grid" because we search a grid of parameter combinations.
        "CV" because it uses cross-validation to evaluate each combo.

    Example for Random Forest:
        n_estimators: [50, 100, 200] × max_depth: [5, 10, 15]
        = 3 × 3 = 9 combinations tried

    This is computationally expensive but finds the BEST settings!

    Args:
        model_name: Name of the model to tune
        model: The model object
        X_train, y_train: Training data

    Returns:
        best_model, best_params
    """
    print(f"\n🔧 Hyperparameter Tuning: {model_name}")
    print("   (This may take a few minutes...)")

    # Parameter grids for each model type
    param_grids = {
        'Logistic Regression': {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'solver': ['liblinear', 'lbfgs']
        },
        'Decision Tree': {
            'max_depth': [3, 5, 7, 10, None],
            'min_samples_split': [2, 5, 10],
            'criterion': ['gini', 'entropy']
        },
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15],
            'min_samples_split': [2, 5]
        },
        'SVM': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto']
        },
        'KNN': {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        },
        'XGBoost': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.3],
            'max_depth': [3, 5, 7]
        }
    }

    param_grid = param_grids.get(model_name, {})
    if not param_grid:
        print(f"   ⚠️  No param grid defined for {model_name}. Using default.")
        model.fit(X_train, y_train)
        return model, {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring='roc_auc',   # Optimize for ROC-AUC
        cv=cv,
        n_jobs=-1,           # Use all CPU cores for speed
        verbose=0
    )

    grid_search.fit(X_train, y_train)

    print(f"   ✅ Best parameters found: {grid_search.best_params_}")
    print(f"   ✅ Best CV ROC-AUC: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_params_


def train_final_model(model_name: str, model, X_train, y_train):
    """
    Train the final model on ALL training data.

    After tuning, we fit the model on the complete training set
    (cross-validation was for evaluation; now we use all training data).

    Args:
        model_name: Name of the model
        model: Tuned model object (from hyperparameter tuning)
        X_train, y_train: Full training data

    Returns:
        Trained model
    """
    print(f"\n🚀 Training final {model_name} on full training set...")
    model.fit(X_train, y_train)
    print(f"   ✅ Model trained successfully!")
    return model
