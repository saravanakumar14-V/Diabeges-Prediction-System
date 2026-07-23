"""
========================================================
  FILE: main.py  ← 🚀 RUN THIS FILE
  PURPOSE: Orchestrate the entire ML pipeline

  HOW TO RUN:
      python main.py

  WHAT THIS DOES:
      1. Loads and explores the data
      2. Runs EDA (generates visualizations)
      3. Preprocesses the data
      4. Trains 6 ML models with cross-validation
      5. Tunes the best model's hyperparameters
      6. Evaluates all models on the test set
      7. Generates charts and a performance report
      8. Saves the best model to disk

  AFTER RUNNING:
      - Check the 'reports/' folder for all charts and the report
      - Check the 'models/' folder for saved model files
      - Run predict_new.py to make predictions on new patients
========================================================
"""

import os
import sys

# ── Make sure Python can find our src/ modules ───────────────────
# This adds the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_data, explore_data, check_zero_values
from src.eda import run_full_eda
from src.preprocessor import full_preprocessing_pipeline
from src.model_trainer import get_all_models, cross_validate_all_models, tune_best_model, train_final_model
from src.evaluator import (
    evaluate_all_models, plot_confusion_matrices, plot_roc_curves,
    plot_metrics_comparison, plot_feature_importance, generate_text_report,
    print_classification_report
)
from src.predictor import save_model_artifacts


# ── Configuration ────────────────────────────────────────────────
DATA_PATH   = "data/diabetes.csv"
MODELS_DIR  = "models"
REPORTS_DIR = "reports"


def main():
    print("\n" + "🩺" * 30)
    print("   DIABETES PREDICTION SYSTEM — ML PIPELINE")
    print("🩺" * 30 + "\n")

    # ═══════════════════════════════════════════════════════════════
    # PHASE 1: DATA LOADING & EXPLORATION
    # ═══════════════════════════════════════════════════════════════
    print("━" * 60)
    print("  PHASE 1: DATA LOADING & EXPLORATION")
    print("━" * 60)

    df = load_data(DATA_PATH)
    explore_data(df)
    check_zero_values(df)

    # ═══════════════════════════════════════════════════════════════
    # PHASE 2: EXPLORATORY DATA ANALYSIS
    # ═══════════════════════════════════════════════════════════════
    print("━" * 60)
    print("  PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)")
    print("━" * 60)

    run_full_eda(df, reports_dir=REPORTS_DIR)

    # ═══════════════════════════════════════════════════════════════
    # PHASE 3: DATA PREPROCESSING
    # ═══════════════════════════════════════════════════════════════
    print("━" * 60)
    print("  PHASE 3: DATA PREPROCESSING")
    print("━" * 60)

    (X_train, X_test,
     y_train, y_test,
     scaler, feature_names) = full_preprocessing_pipeline(df)

    # ═══════════════════════════════════════════════════════════════
    # PHASE 4: MODEL TRAINING WITH CROSS-VALIDATION
    # ═══════════════════════════════════════════════════════════════
    print("━" * 60)
    print("  PHASE 4: CROSS-VALIDATION (Baseline Comparison)")
    print("━" * 60)

    models = get_all_models()
    cv_results = cross_validate_all_models(models, X_train, y_train, cv_folds=5)

    # ═══════════════════════════════════════════════════════════════
    # PHASE 5: HYPERPARAMETER TUNING (Best Model)
    # ═══════════════════════════════════════════════════════════════
    print("━" * 60)
    print("  PHASE 5: HYPERPARAMETER TUNING")
    print("━" * 60)

    # Get the top 2 models from cross-validation and tune them
    top_models = cv_results.head(2)['Model'].tolist()
    tuned_models = {}

    for model_name in top_models:
        print(f"\n   Tuning: {model_name}")
        base_model = get_all_models()[model_name]
        tuned_model, best_params = tune_best_model(
            model_name, base_model, X_train, y_train
        )
        tuned_models[model_name + ' (Tuned)'] = tuned_model

    # ═══════════════════════════════════════════════════════════════
    # PHASE 6: TRAIN ALL MODELS ON FULL TRAINING SET
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "━" * 60)
    print("  PHASE 6: TRAINING ALL MODELS (Final)")
    print("━" * 60)

    all_trained_models = {}

    # Train base models
    for name, model in models.items():
        print(f"   Training: {name}...", end='', flush=True)
        model.fit(X_train, y_train)
        all_trained_models[name] = model
        print(" ✅")

    # Add tuned models
    all_trained_models.update(tuned_models)
    print(f"\n   Total models trained: {len(all_trained_models)}")

    # ═══════════════════════════════════════════════════════════════
    # PHASE 7: EVALUATION ON TEST SET
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "━" * 60)
    print("  PHASE 7: EVALUATION ON TEST SET")
    print("━" * 60)

    results_df, all_preds = evaluate_all_models(
        all_trained_models, X_test, y_test, reports_dir=REPORTS_DIR
    )

    # Determine best model overall
    best_model_name = results_df.index[0]
    best_model = all_trained_models[best_model_name]

    # Detailed report for best model
    print_classification_report(
        best_model_name,
        y_test,
        all_preds[best_model_name]['y_pred']
    )

    # ═══════════════════════════════════════════════════════════════
    # PHASE 8: VISUALIZATIONS
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "━" * 60)
    print("  PHASE 8: GENERATING EVALUATION CHARTS")
    print("━" * 60)

    plot_confusion_matrices(all_trained_models, all_preds, y_test,
                            reports_dir=REPORTS_DIR)
    plot_roc_curves(all_trained_models, all_preds, y_test,
                    reports_dir=REPORTS_DIR)
    plot_metrics_comparison(results_df, reports_dir=REPORTS_DIR)
    plot_feature_importance(best_model, feature_names, best_model_name,
                            reports_dir=REPORTS_DIR)
    generate_text_report(results_df, best_model_name, reports_dir=REPORTS_DIR)

    # ═══════════════════════════════════════════════════════════════
    # PHASE 9: SAVE BEST MODEL
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "━" * 60)
    print("  PHASE 9: SAVING BEST MODEL")
    print("━" * 60)

    save_model_artifacts(
        model=best_model,
        scaler=scaler,
        feature_names=feature_names,
        model_name=best_model_name,
        models_dir=MODELS_DIR
    )

    # ═══════════════════════════════════════════════════════════════
    # DONE!
    # ═══════════════════════════════════════════════════════════════
    print("\n" + "🎉" * 30)
    print("  PIPELINE COMPLETE!")
    print("🎉" * 30)
    print(f"""
  📦 OUTPUTS:
     ✅ EDA Charts     → reports/ folder
     ✅ Model Charts   → reports/ folder
     ✅ Text Report    → reports/model_report.txt
     ✅ Best Model     → models/best_model.pkl
     ✅ Scaler         → models/scaler.pkl

  🏆 BEST MODEL: {best_model_name}
     • Accuracy : {results_df.loc[best_model_name, 'Accuracy']:.4f}
     • Recall   : {results_df.loc[best_model_name, 'Recall']:.4f}
     • ROC-AUC  : {results_df.loc[best_model_name, 'ROC-AUC']:.4f}

  🚀 NEXT STEP:
     Run: python predict_new.py
     (to predict for new patients using the saved model)
    """)


if __name__ == "__main__":
    main()
