"""
========================================================
  FILE: src/evaluator.py
  PURPOSE: Evaluate model performance with detailed metrics
========================================================

CONCEPT FOR BEGINNERS:
  After training a model, we need to measure HOW GOOD it is.
  For medical models, accuracy alone is NOT enough!

  KEY METRICS FOR MEDICAL DIAGNOSIS:

  ┌─────────────────────────────────────────────────────────┐
  │                CONFUSION MATRIX                         │
  │                                                         │
  │                 Predicted                               │
  │              No Diabetes | Diabetes                     │
  │  Actual  No |    TN      |   FP    |  (Specificity)     │
  │  Actual Yes |    FN      |   TP    |  (Sensitivity)     │
  │                                                         │
  │  TN = True Negative  (correctly predicted no diabetes)  │
  │  TP = True Positive  (correctly predicted diabetes)     │
  │  FP = False Positive (predicted diabetes, but no)       │
  │  FN = False Negative (missed real diabetes cases!) ⚠️   │
  └─────────────────────────────────────────────────────────┘

  For diabetes, FN is the WORST outcome (missing sick patients)!
  So we must optimize for RECALL (also called Sensitivity).

  METRIC FORMULAS:
    Accuracy  = (TP + TN) / Total
    Precision = TP / (TP + FP) → of predicted sick, how many are?
    Recall    = TP / (TP + FN) → of actually sick, how many caught?
    F1 Score  = 2 × (Precision × Recall) / (Precision + Recall)
    ROC-AUC   = area under the ROC curve (1.0 = perfect, 0.5 = random)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import os


COLORS = {
    'primary': '#2196F3',
    'secondary': '#F44336',
    'accent': '#4CAF50',
    'warning': '#FF9800',
    'dark': '#263238',
}


def save_plot(fig, filename: str, reports_dir: str = "reports") -> None:
    os.makedirs(reports_dir, exist_ok=True)
    path = os.path.join(reports_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def calculate_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Calculate all evaluation metrics for a model.

    Args:
        y_true: Actual labels (ground truth)
        y_pred: Model's predicted labels
        y_prob: Model's predicted probabilities (for ROC-AUC)

    Returns:
        Dictionary with all metric values
    """
    metrics = {
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1-Score':  f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        metrics['ROC-AUC'] = roc_auc_score(y_true, y_prob)
    else:
        metrics['ROC-AUC'] = None

    return metrics


def print_classification_report(model_name: str, y_true, y_pred) -> None:
    """Print a detailed classification report for one model."""
    print(f"\n📋 Classification Report — {model_name}")
    print("-" * 50)
    print(classification_report(y_true, y_pred,
                                target_names=['Non-Diabetic', 'Diabetic']))


def evaluate_all_models(models: dict, X_test, y_test,
                        reports_dir: str = "reports") -> pd.DataFrame:
    """
    Evaluate all trained models on the test set and compare them.

    Args:
        models: Dict of {model_name: trained_model}
        X_test: Test features (scaled)
        y_test: True labels for test set

    Returns:
        results_df: Comparison table of all models
    """
    print("\n" + "=" * 60)
    print("     📊 MODEL EVALUATION ON TEST SET")
    print("=" * 60 + "\n")

    all_results = []
    all_preds = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)

        # Get probability scores if model supports it
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = None

        metrics = calculate_metrics(y_test, y_pred, y_prob)
        metrics['Model'] = name
        all_results.append(metrics)
        all_preds[name] = {'y_pred': y_pred, 'y_prob': y_prob}

        print(f"   ✅ {name:<25} | Accuracy: {metrics['Accuracy']:.4f} | "
              f"Recall: {metrics['Recall']:.4f} | ROC-AUC: {metrics['ROC-AUC']:.4f}")

    results_df = pd.DataFrame(all_results).set_index('Model')
    results_df = results_df.sort_values('ROC-AUC', ascending=False)

    # Print final comparison
    print("\n" + "=" * 60)
    print("📊 Final Model Comparison Table:")
    print(results_df.round(4).to_string())
    print("=" * 60)

    best_model_name = results_df.index[0]
    print(f"\n🏆 BEST MODEL: {best_model_name}")
    print(f"   → ROC-AUC: {results_df.loc[best_model_name, 'ROC-AUC']:.4f}")
    print(f"   → Accuracy: {results_df.loc[best_model_name, 'Accuracy']:.4f}")
    print(f"   → Recall (Sensitivity): {results_df.loc[best_model_name, 'Recall']:.4f}")

    return results_df, all_preds


def plot_confusion_matrices(models: dict, all_preds: dict, y_test,
                            reports_dir: str = "reports") -> None:
    """
    Plot confusion matrices for all models in a grid.

    The confusion matrix is one of the most important tools for
    understanding WHERE a model makes mistakes.
    """
    print("\n📊 Plotting confusion matrices...")

    n = len(models)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 6))
    fig.suptitle('Confusion Matrices — All Models', fontsize=16, fontweight='bold')
    axes = axes.flatten()

    for i, (name, model) in enumerate(models.items()):
        y_pred = all_preds[name]['y_pred']
        cm = confusion_matrix(y_test, y_pred)

        ax = axes[i]
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Diabetic', 'Diabetic'],
            yticklabels=['Non-Diabetic', 'Diabetic'],
            ax=ax, linewidths=1, linecolor='white',
            cbar=False, annot_kws={'size': 14, 'weight': 'bold'}
        )
        ax.set_title(name, fontweight='bold', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label', fontsize=10)

        # Add TN, FP, FN, TP labels
        labels = [['TN', 'FP'], ['FN ⚠️', 'TP']]
        for r in range(2):
            for c in range(2):
                ax.text(c + 0.5, r + 0.75, labels[r][c],
                        ha='center', va='center',
                        fontsize=9, color='grey')

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    save_plot(fig, 'confusion_matrices.png', reports_dir)
    print(f"   💾 Saved confusion matrices to reports/")


def plot_roc_curves(models: dict, all_preds: dict, y_test,
                   reports_dir: str = "reports") -> None:
    """
    Plot ROC curves for all models.

    WHAT IS AN ROC CURVE?
        ROC = Receiver Operating Characteristic.
        It plots True Positive Rate vs False Positive Rate
        at different decision thresholds.

        The closer the curve is to the TOP-LEFT corner, the better.
        AUC (Area Under Curve) = summary score. 1.0 = perfect.
    """
    print("📊 Plotting ROC curves...")

    fig, ax = plt.subplots(figsize=(10, 8))

    # Reference line (random classifier)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier (AUC=0.50)')

    colors = plt.cm.Set1(np.linspace(0, 1, len(models)))

    for (name, _), color in zip(models.items(), colors):
        y_prob = all_preds[name]['y_prob']
        if y_prob is None:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)

        ax.plot(fpr, tpr, linewidth=2.5, color=color,
                label=f'{name} (AUC = {auc:.3f})')

    ax.fill_between([0, 1], [0, 1], alpha=0.05, color='grey')
    ax.set_title('ROC Curves — All Models\n(Higher & more left = Better)',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=12)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    save_plot(fig, 'roc_curves.png', reports_dir)
    print(f"   💾 Saved ROC curves to reports/")


def plot_metrics_comparison(results_df: pd.DataFrame,
                            reports_dir: str = "reports") -> None:
    """
    Bar chart comparing all models across all metrics.
    Makes it easy to visually pick the best model.
    """
    print("📊 Plotting metrics comparison chart...")

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    df_plot = results_df[metrics].copy()

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(df_plot.index))
    n_metrics = len(metrics)
    width = 0.13
    colors = ['#2196F3', '#4CAF50', '#F44336', '#FF9800', '#9C27B0']

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        offset = (i - n_metrics / 2) * width + width / 2
        bars = ax.bar(x + offset, df_plot[metric], width,
                      label=metric, color=color, alpha=0.85,
                      edgecolor='white', linewidth=0.5)

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison — All Metrics',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot.index, rotation=15, ha='right', fontsize=10)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim([0, 1.08])
    ax.axhline(y=0.8, color='grey', linestyle='--', linewidth=1, alpha=0.7,
               label='0.80 threshold')

    plt.tight_layout()
    save_plot(fig, 'metrics_comparison.png', reports_dir)
    print(f"   💾 Saved metrics comparison to reports/")


def plot_feature_importance(model, feature_names: list,
                            model_name: str, reports_dir: str = "reports") -> None:
    """
    Plot feature importances for tree-based models (RF, XGBoost, DT).

    WHAT IS FEATURE IMPORTANCE?
        It tells us which features the model relied on most for predictions.
        High importance = that feature strongly influences the outcome.

    Only works for tree-based models that have feature_importances_ attribute.
    """
    if not hasattr(model, 'feature_importances_'):
        return

    print(f"📊 Plotting feature importance for {model_name}...")

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.RdYlGn(sorted_importances / max(sorted_importances))
    bars = ax.barh(range(len(sorted_names)), sorted_importances,
                   color=colors, edgecolor='white', linewidth=0.5)

    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, fontsize=11)
    ax.set_xlabel('Feature Importance Score', fontsize=12)
    ax.set_title(f'Feature Importances — {model_name}\n(Higher = More Influential)',
                 fontsize=13, fontweight='bold')

    # Add value labels on bars
    for bar, val in zip(bars, sorted_importances):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=9)

    plt.tight_layout()
    save_plot(fig, f'feature_importance_{model_name.lower().replace(" ", "_")}.png',
              reports_dir)


def generate_text_report(results_df: pd.DataFrame, best_model_name: str,
                         reports_dir: str = "reports") -> None:
    """
    Generate a human-readable text report of model performance.
    Saved to reports/model_report.txt
    """
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, 'model_report.txt')

    with open(report_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("   DIABETES PREDICTION MODEL — PERFORMANCE REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write("MODEL COMPARISON TABLE:\n")
        f.write("-" * 60 + "\n")
        f.write(results_df.round(4).to_string())
        f.write("\n\n")

        f.write(f"BEST MODEL: {best_model_name}\n")
        row = results_df.loc[best_model_name]
        f.write(f"  Accuracy  : {row['Accuracy']:.4f}\n")
        f.write(f"  Precision : {row['Precision']:.4f}\n")
        f.write(f"  Recall    : {row['Recall']:.4f}\n")
        f.write(f"  F1-Score  : {row['F1-Score']:.4f}\n")
        f.write(f"  ROC-AUC   : {row['ROC-AUC']:.4f}\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write("METRIC EXPLANATIONS:\n")
        f.write("  Accuracy  = Overall correct predictions\n")
        f.write("  Precision = Of predicted diabetic, how many actually are\n")
        f.write("  Recall    = Of actual diabetic cases, how many we caught\n")
        f.write("  F1-Score  = Harmonic mean of Precision and Recall\n")
        f.write("  ROC-AUC   = Model's ability to distinguish classes (0.5=random, 1.0=perfect)\n")

    print(f"\n💾 Model report saved to: {report_path}")
