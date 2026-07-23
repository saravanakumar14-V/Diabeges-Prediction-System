"""
========================================================
  FILE: src/eda.py
  PURPOSE: Exploratory Data Analysis with visualizations
========================================================

CONCEPT FOR BEGINNERS:
  EDA = Exploratory Data Analysis
  Before building any model, data scientists spend a LOT of time
  understanding their data through charts and statistics.

  Key questions we answer:
    - What does each feature's distribution look like?
    - Are there correlations between features?
    - How do diabetic vs non-diabetic patients differ?
    - Which features are most important?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os


# ── Global Plot Style ───────────────────────────────────────────
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'primary': '#2196F3',    # Blue
    'secondary': '#F44336',  # Red
    'accent': '#4CAF50',     # Green
    'warning': '#FF9800',    # Orange
    'dark': '#263238',       # Dark blue-grey
    'light': '#ECEFF1'       # Light grey
}
CLASS_COLORS = [COLORS['primary'], COLORS['secondary']]


def save_plot(fig, filename: str, reports_dir: str = "reports") -> None:
    """Save a plot to the reports directory."""
    os.makedirs(reports_dir, exist_ok=True)
    path = os.path.join(reports_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"   💾 Saved: {path}")
    plt.close(fig)


def plot_target_distribution(df: pd.DataFrame, reports_dir: str = "reports") -> None:
    """
    Plot the distribution of the target variable.
    Shows how many patients are diabetic vs non-diabetic.
    """
    print("\n📊 Plotting target distribution...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Target Variable Distribution (Diabetic vs Non-Diabetic)',
                 fontsize=16, fontweight='bold', y=1.02)

    counts = df['Outcome'].value_counts()
    labels = ['Non-Diabetic (0)', 'Diabetic (1)']

    # Bar chart
    bars = ax1.bar(labels, counts.values, color=CLASS_COLORS, width=0.5,
                   edgecolor='white', linewidth=2)
    ax1.set_title('Count of Each Class', fontweight='bold')
    ax1.set_ylabel('Number of Patients')
    for bar, count in zip(bars, counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 str(count), ha='center', va='bottom', fontweight='bold', fontsize=12)

    # Pie chart
    wedges, texts, autotexts = ax2.pie(
        counts.values, labels=labels, colors=CLASS_COLORS,
        autopct='%1.1f%%', startangle=90,
        wedgeprops=dict(edgecolor='white', linewidth=2)
    )
    for text in autotexts:
        text.set_fontweight('bold')
        text.set_fontsize(12)
    ax2.set_title('Proportion of Each Class', fontweight='bold')

    plt.tight_layout()
    save_plot(fig, 'target_distribution.png', reports_dir)


def plot_feature_distributions(df: pd.DataFrame, reports_dir: str = "reports") -> None:
    """
    Plot histogram for each feature, split by diabetic/non-diabetic.

    This helps us see: Does the feature value differ between classes?
    If yes, that feature is a GOOD predictor!
    """
    print("📊 Plotting feature distributions by class...")

    feature_cols = df.columns.drop('Outcome')
    n_cols = 2
    n_rows = (len(feature_cols) + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 4))
    fig.suptitle('Feature Distributions: Diabetic vs Non-Diabetic',
                 fontsize=16, fontweight='bold', y=1.01)
    axes = axes.flatten()

    for i, col in enumerate(feature_cols):
        ax = axes[i]

        # Plot separately for each class
        for outcome, color, label in zip(
            [0, 1], CLASS_COLORS, ['Non-Diabetic', 'Diabetic']
        ):
            data = df[df['Outcome'] == outcome][col]
            ax.hist(data, bins=25, alpha=0.6, color=color, label=label,
                    edgecolor='white', linewidth=0.5)
            ax.axvline(data.mean(), color=color, linestyle='--', linewidth=2)

        ax.set_title(f'{col}', fontweight='bold', fontsize=12)
        ax.set_xlabel(col)
        ax.set_ylabel('Count')
        ax.legend(fontsize=9)

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    save_plot(fig, 'feature_distributions.png', reports_dir)


def plot_correlation_heatmap(df: pd.DataFrame, reports_dir: str = "reports") -> None:
    """
    Plot a correlation heatmap.

    WHAT IS CORRELATION?
        Correlation measures how two features move together.
        Range: -1 to +1
          +1 = perfectly positively correlated (both go up together)
          -1 = perfectly negatively correlated (one goes up, other goes down)
           0 = no correlation

    WHY DOES THIS MATTER?
        Highly correlated features are redundant.
        We can sometimes remove one of them.
    """
    print("📊 Plotting correlation heatmap...")

    fig, ax = plt.subplots(figsize=(11, 9))

    corr_matrix = df.corr()

    # Create a mask for the upper triangle (avoid duplicate info)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,          # Show numbers in cells
        fmt='.2f',           # 2 decimal places
        cmap='coolwarm',     # Color: blue=negative, red=positive
        center=0,            # Center colormap at 0
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
        cbar_kws={'shrink': 0.8}
    )

    ax.set_title('Feature Correlation Heatmap\n(Values close to ±1 = strongly correlated)',
                 fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()
    save_plot(fig, 'correlation_heatmap.png', reports_dir)


def plot_boxplots(df: pd.DataFrame, reports_dir: str = "reports") -> None:
    """
    Box plots to visualize feature spread and outliers.

    WHAT IS A BOX PLOT?
        The box shows the middle 50% of data.
        The line inside is the median.
        The whiskers extend to reasonable extremes.
        Dots beyond the whiskers are OUTLIERS.
    """
    print("📊 Plotting box plots...")

    feature_cols = df.columns.drop('Outcome')
    n_cols = 2
    n_rows = (len(feature_cols) + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 4))
    fig.suptitle('Box Plots by Class (Outlier Detection)',
                 fontsize=16, fontweight='bold', y=1.01)
    axes = axes.flatten()

    for i, col in enumerate(feature_cols):
        ax = axes[i]

        data_by_class = [
            df[df['Outcome'] == 0][col].values,
            df[df['Outcome'] == 1][col].values
        ]

        bp = ax.boxplot(
            data_by_class,
            patch_artist=True,
            labels=['Non-Diabetic', 'Diabetic'],
            medianprops=dict(color='white', linewidth=2)
        )

        for patch, color in zip(bp['boxes'], CLASS_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(f'{col}', fontweight='bold')
        ax.set_ylabel(col)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    save_plot(fig, 'boxplots.png', reports_dir)


def plot_pairplot(df: pd.DataFrame, reports_dir: str = "reports") -> None:
    """
    Pair plot of the most important features.
    Shows relationship between every pair of features.
    """
    print("📊 Plotting pair plot (top features)...")

    # Use top features only (pair plot gets crowded with all)
    top_features = ['Glucose', 'BMI', 'Age', 'Insulin', 'Outcome']
    subset = df[top_features].copy()
    subset['Outcome'] = subset['Outcome'].map({0: 'Non-Diabetic', 1: 'Diabetic'})

    g = sns.pairplot(
        subset,
        hue='Outcome',
        palette={'Non-Diabetic': COLORS['primary'], 'Diabetic': COLORS['secondary']},
        diag_kind='kde',
        plot_kws={'alpha': 0.5, 's': 30},
        corner=True
    )
    g.fig.suptitle('Pair Plot of Top Features', fontsize=14, fontweight='bold', y=1.02)

    save_plot(g.fig, 'pairplot.png', reports_dir)


def run_full_eda(df: pd.DataFrame, reports_dir: str = "reports") -> None:
    """
    Run all EDA visualizations.
    Call this from main.py to generate all charts.
    """
    print("\n" + "=" * 60)
    print("     🔭 EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)

    os.makedirs(reports_dir, exist_ok=True)

    plot_target_distribution(df, reports_dir)
    plot_feature_distributions(df, reports_dir)
    plot_correlation_heatmap(df, reports_dir)
    plot_boxplots(df, reports_dir)
    plot_pairplot(df, reports_dir)

    print(f"\n✅ All EDA plots saved to the '{reports_dir}/' folder!\n")
