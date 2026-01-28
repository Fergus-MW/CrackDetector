"""
Crack Usage Binary Classifier - Training Pipeline
================================================
TensorFlow-based binary classification pipeline optimized for Apple Silicon
to predict crack cocaine usage from demographic and personality data.

Usage:
    python main.py
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf

# Check for Apple Silicon GPU
print("=" * 60)
print("DEVICE CONFIGURATION")
print("=" * 60)
print(f"TensorFlow version: {tf.__version__}")
print(f"Available devices: {[d.name for d in tf.config.list_physical_devices()]}")

# Enable mixed precision for Apple Silicon
try:
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    print("Mixed precision enabled (float16)")
except Exception as e:
    print(f"Mixed precision not available: {e}")

print("=" * 60)

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    "data_path": "Drug_Consumption.csv",
    "plots_dir": "plots",
    "input_data_dir": "plots/input_data",
    "feature_importance_dir": "plots/feature_importance",
    "model_dir": "models",
    "random_state": 42,
    "test_size": 0.2,
    "validation_split": 0.2,
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 0.001,
    "early_stopping_patience": 15,
    "lr_reduce_patience": 5,
}

# Create output directories
Path(CONFIG["plots_dir"]).mkdir(exist_ok=True)
Path(CONFIG["input_data_dir"]).mkdir(exist_ok=True)
Path(CONFIG["feature_importance_dir"]).mkdir(exist_ok=True)
Path(CONFIG["model_dir"]).mkdir(exist_ok=True)

# Visualization settings
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

# Color palette for binary classes
CLASS_PALETTE = {0: "#2ecc71", 1: "#e74c3c"}
CLASS_LABELS = {0: "Never Used", 1: "Used"}


# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================


def load_and_preprocess_data(filepath: str) -> pd.DataFrame:
    """Load data and perform initial preprocessing."""
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records with {len(df.columns)} columns")

    # Drug columns to drop (all except Crack)
    drug_columns = [
        "Alcohol",
        "Amphet",
        "Amyl",
        "Benzos",
        "Caff",
        "Cannabis",
        "Choc",
        "Coke",
        "Ecstasy",
        "Heroin",
        "Ketamine",
        "Legalh",
        "LSD",
        "Meth",
        "Mushrooms",
        "Nicotine",
        "Semer",
        "VSA",
    ]

    # Drop ID and drug columns
    df = df.drop(columns=["ID"] + drug_columns)
    print(f"After dropping drug columns: {len(df.columns)} columns remaining")

    # Convert Crack to binary (CL0 = Never Used = 0, else = Used = 1)
    df["Crack"] = df["Crack"].apply(lambda x: 0 if x == "CL0" else 1)
    print(f"Target distribution:\n{df['Crack'].value_counts()}")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features."""
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    df = df.copy()

    # 1. Risk Score: combination of risk-related traits
    df["Risk_Score"] = df["Impulsive"] + df["SS"] - df["Cscore"]
    print("Created: Risk_Score (Impulsive + SS - Cscore)")

    # 2. Emotional Stability: inverse neuroticism + agreeableness
    df["Emotional_Stability"] = -df["Nscore"] + df["AScore"]
    print("Created: Emotional_Stability (-Nscore + AScore)")

    # 3. Impulsive × SS interaction
    df["Impulsive_SS"] = df["Impulsive"] * df["SS"]
    print("Created: Impulsive_SS (Impulsive × SS)")

    # 4. Openness × Sensation Seeking
    df["Open_SS"] = df["Oscore"] * df["SS"]
    print("Created: Open_SS (Oscore × SS)")

    # 5. Personality cluster using K-Means on Big Five
    big_five = ["Nscore", "Escore", "Oscore", "AScore", "Cscore"]
    scaler = StandardScaler()
    big_five_scaled = scaler.fit_transform(df[big_five])

    kmeans = KMeans(n_clusters=4, random_state=CONFIG["random_state"], n_init=10)
    df["Personality_Cluster"] = kmeans.fit_predict(big_five_scaled)
    print("Created: Personality_Cluster (K-Means on Big Five, k=4)")

    return df


# =============================================================================
# EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================


def run_eda(df: pd.DataFrame) -> None:
    """Generate all EDA visualizations."""
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    output_dir = CONFIG["input_data_dir"]
    
    # Create palette list for hue (seaborn expects list when using hue_order)
    hue_palette = [CLASS_PALETTE[0], CLASS_PALETTE[1]]

    # 1. Target Distribution
    print("Generating: Target Distribution...")
    fig, ax = plt.subplots(figsize=(8, 6))
    counts = df["Crack"].value_counts().sort_index()
    # Use list of colors in order [0, 1] for the countplot
    bars = sns.countplot(data=df, x="Crack", palette=[CLASS_PALETTE[0], CLASS_PALETTE[1]], order=[0, 1], ax=ax)
    ax.set_xticklabels([CLASS_LABELS[0], CLASS_LABELS[1]])
    ax.set_title("Crack Usage Distribution (Target Variable)")
    ax.set_xlabel("Crack Usage")
    ax.set_ylabel("Count")

    # Add percentage labels
    total = len(df)
    for i, val in enumerate([0, 1]):
        count = counts.get(val, 0)
        ax.text(i, count + 20, f"{count} ({count/total*100:.1f}%)", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/eda_target_distribution.png")
    plt.close()

    # 2. Demographic Features
    print("Generating: Demographic Features...")
    categorical_cols = ["Age", "Gender", "Education", "Country", "Ethnicity"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, col in enumerate(categorical_cols):
        if col == "Education":
            # Horizontal for long labels
            order = df[col].value_counts().index
            sns.countplot(data=df, y=col, hue="Crack", hue_order=[0, 1], palette=hue_palette, ax=axes[i], order=order)
        else:
            order = df[col].value_counts().index
            sns.countplot(data=df, x=col, hue="Crack", hue_order=[0, 1], palette=hue_palette, ax=axes[i], order=order)
            if col in ["Age", "Country"]:
                axes[i].tick_params(axis="x", rotation=45)

        axes[i].set_title(f"{col} by Crack Usage")
        axes[i].legend(title="Crack", labels=["Never Used", "Used"])

    # Remove empty subplot
    axes[5].axis("off")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/eda_demographics.png")
    plt.close()

    # 3. Personality Score Distributions
    print("Generating: Personality Score Distributions...")
    personality_cols = ["Nscore", "Escore", "Oscore", "AScore", "Cscore"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, col in enumerate(personality_cols):
        sns.histplot(data=df, x=col, hue="Crack", hue_order=[0, 1], kde=True, palette=hue_palette, ax=axes[i], alpha=0.6)
        axes[i].set_title(f"{col} Distribution")
        axes[i].legend(title="Crack", labels=["Never Used", "Used"])

    axes[5].axis("off")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/eda_personality_dist.png")
    plt.close()

    # 4. Behavioral Scores (Impulsive & SS)
    print("Generating: Behavioral Scores...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for i, col in enumerate(["Impulsive", "SS"]):
        sns.kdeplot(data=df, x=col, hue="Crack", hue_order=[0, 1], fill=True, palette=hue_palette, ax=axes[i], alpha=0.5)
        axes[i].set_title(f"{col} Distribution by Crack Usage")
        axes[i].legend(title="Crack", labels=["Never Used", "Used"])

    plt.tight_layout()
    plt.savefig(f"{output_dir}/eda_behavioral_scores.png")
    plt.close()

    # 5. Correlation Heatmap
    print("Generating: Correlation Heatmap...")
    numerical_cols = ["Nscore", "Escore", "Oscore", "AScore", "Cscore", "Impulsive", "SS", 
                      "Risk_Score", "Emotional_Stability", "Impulsive_SS", "Open_SS", "Crack"]
    corr_matrix = df[numerical_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        cmap="RdBu_r",
        center=0,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix - Numerical Features")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/eda_correlation_heatmap.png")
    plt.close()

    # 6. Pairplot for Key Features
    print("Generating: Pairplot (this may take a moment)...")
    key_features = ["Nscore", "Cscore", "Impulsive", "SS", "Crack"]
    pairplot_df = df[key_features].copy()
    pairplot_df["Crack"] = pairplot_df["Crack"].map(CLASS_LABELS)

    g = sns.pairplot(
        pairplot_df,
        hue="Crack",
        palette={"Never Used": CLASS_PALETTE[0], "Used": CLASS_PALETTE[1]},
        diag_kind="kde",
        corner=True,
    )
    g.fig.suptitle("Pairplot - Key Features", y=1.02)
    plt.savefig(f"{output_dir}/eda_pairplot.png")
    plt.close()

    # 7. Boxplots
    print("Generating: Boxplots...")
    numerical_features = ["Nscore", "Escore", "Oscore", "AScore", "Cscore", "Impulsive", "SS"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.flatten()

    for i, col in enumerate(numerical_features):
        sns.boxplot(data=df, x="Crack", y=col, order=[0, 1], palette=hue_palette, ax=axes[i])
        axes[i].set_xticklabels([CLASS_LABELS[0], CLASS_LABELS[1]])
        axes[i].set_title(f"{col} by Crack Usage")

    axes[7].axis("off")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/eda_boxplots.png")
    plt.close()

    # 8. Violin Plots
    print("Generating: Violin Plots...")
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.flatten()

    for i, col in enumerate(numerical_features):
        sns.violinplot(data=df, x="Crack", y=col, order=[0, 1], palette=hue_palette, ax=axes[i], split=False)
        axes[i].set_xticklabels([CLASS_LABELS[0], CLASS_LABELS[1]])
        axes[i].set_title(f"{col} Distribution")

    axes[7].axis("off")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/eda_violins.png")
    plt.close()

    print(f"EDA plots saved to {output_dir}/")


# =============================================================================
# DATA PREPARATION FOR TRAINING
# =============================================================================


def prepare_data(df: pd.DataFrame) -> tuple:
    """Prepare data for training with preprocessing pipeline."""
    print("\n" + "=" * 60)
    print("DATA PREPARATION")
    print("=" * 60)

    # Separate features and target
    X = df.drop(columns=["Crack"])
    y = df["Crack"].values

    # Define column types
    categorical_cols = ["Age", "Gender", "Education", "Country", "Ethnicity"]
    numerical_cols = [
        "Nscore", "Escore", "Oscore", "AScore", "Cscore", "Impulsive", "SS",
        "Risk_Score", "Emotional_Stability", "Impulsive_SS", "Open_SS"
    ]
    # Personality_Cluster is categorical but numeric - handle separately
    cluster_col = ["Personality_Cluster"]

    # Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), categorical_cols),
            ("cluster", OneHotEncoder(drop="first", sparse_output=False), cluster_col),
        ]
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CONFIG["test_size"], random_state=CONFIG["random_state"], stratify=y
    )
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Fit and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Get feature names
    num_features = numerical_cols
    cat_features = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols).tolist()
    cluster_features = preprocessor.named_transformers_["cluster"].get_feature_names_out(cluster_col).tolist()
    feature_names = num_features + cat_features + cluster_features

    print(f"Total features after preprocessing: {len(feature_names)}")

    # Calculate class weights for imbalanced data
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    class_weights = {0: 1.0, 1: n_neg / n_pos}
    print(f"Class weights: {class_weights}")

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        feature_names,
        class_weights,
        preprocessor,
    )


# =============================================================================
# MODEL BUILDING
# =============================================================================


def build_model(input_dim: int) -> tf.keras.Model:
    """Build the neural network model."""
    print("\n" + "=" * 60)
    print("BUILDING MODEL")
    print("=" * 60)

    model = tf.keras.Sequential(
        [
            # Input layer
            tf.keras.layers.Input(shape=(input_dim,)),
            # Hidden Layer 1
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            # Hidden Layer 2
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            # Hidden Layer 3
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            # Output layer (float32 for numerical stability with mixed precision)
            tf.keras.layers.Dense(1, activation="sigmoid", dtype="float32"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CONFIG["learning_rate"]),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    model.summary()
    return model


# =============================================================================
# TRAINING
# =============================================================================


def train_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weights: dict,
) -> tf.keras.callbacks.History:
    """Train the model with callbacks."""
    print("\n" + "=" * 60)
    print("TRAINING MODEL")
    print("=" * 60)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            patience=CONFIG["early_stopping_patience"],
            restore_best_weights=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=CONFIG["lr_reduce_patience"],
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            f"{CONFIG['model_dir']}/best_model.keras",
            monitor="val_auc",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=CONFIG["validation_split"],
        epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"],
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    return history


def plot_training_history(history: tf.keras.callbacks.History) -> None:
    """Plot training history."""
    print("\nGenerating: Training History...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Loss
    axes[0, 0].plot(history.history["loss"], label="Train")
    axes[0, 0].plot(history.history["val_loss"], label="Validation")
    axes[0, 0].set_title("Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    # Accuracy
    axes[0, 1].plot(history.history["accuracy"], label="Train")
    axes[0, 1].plot(history.history["val_accuracy"], label="Validation")
    axes[0, 1].set_title("Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].legend()

    # AUC
    axes[1, 0].plot(history.history["auc"], label="Train")
    axes[1, 0].plot(history.history["val_auc"], label="Validation")
    axes[1, 0].set_title("AUC")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("AUC")
    axes[1, 0].legend()

    # Precision & Recall
    axes[1, 1].plot(history.history["precision"], label="Train Precision")
    axes[1, 1].plot(history.history["val_precision"], label="Val Precision")
    axes[1, 1].plot(history.history["recall"], label="Train Recall")
    axes[1, 1].plot(history.history["val_recall"], label="Val Recall")
    axes[1, 1].set_title("Precision & Recall")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Score")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(f"{CONFIG['feature_importance_dir']}/training_history.png")
    plt.close()


# =============================================================================
# EVALUATION
# =============================================================================


def evaluate_model(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Evaluate the model and generate metrics visualizations."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    # Get predictions
    y_pred_proba = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Never Used", "Used"]))

    # ROC-AUC
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC-AUC Score: {roc_auc:.4f}")

    # PR-AUC
    pr_auc = average_precision_score(y_test, y_pred_proba)
    print(f"PR-AUC Score: {pr_auc:.4f}")

    # Plot ROC and PR curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    axes[0].plot(fpr, tpr, color="#e74c3c", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    axes[0].fill_between(fpr, tpr, alpha=0.3, color="#e74c3c")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend(loc="lower right")

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    axes[1].plot(recall, precision, color="#3498db", lw=2, label=f"PR (AUC = {pr_auc:.3f})")
    axes[1].fill_between(recall, precision, alpha=0.3, color="#3498db")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="lower left")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Never Used", "Used"],
        yticklabels=["Never Used", "Used"],
        ax=axes[2],
    )
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")
    axes[2].set_title("Confusion Matrix")

    plt.tight_layout()
    plt.savefig(f"{CONFIG['feature_importance_dir']}/evaluation_metrics.png")
    plt.close()


# =============================================================================
# FEATURE IMPORTANCE
# =============================================================================


from sklearn.base import BaseEstimator, ClassifierMixin


class KerasClassifierWrapper(ClassifierMixin, BaseEstimator):
    """Wrapper to make Keras model compatible with sklearn's permutation_importance."""

    def __init__(self, model=None):
        self.model = model
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        """Dummy fit method - model is already trained."""
        return self

    def predict(self, X):
        return (self.model.predict(X, verbose=0).flatten() >= 0.5).astype(int)

    def predict_proba(self, X):
        proba = self.model.predict(X, verbose=0).flatten()
        return np.column_stack([1 - proba, proba])


def compute_permutation_importance(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
) -> pd.DataFrame:
    """Compute and plot permutation importance."""
    print("\n" + "=" * 60)
    print("PERMUTATION IMPORTANCE")
    print("=" * 60)

    wrapper = KerasClassifierWrapper(model)

    result = permutation_importance(
        wrapper,
        X_test,
        y_test,
        n_repeats=30,
        random_state=CONFIG["random_state"],
        scoring="roc_auc",
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    ).sort_values("importance", ascending=False)

    # Plot top 20 features
    top_n = min(20, len(importance_df))
    plot_df = importance_df.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(
        range(len(plot_df)),
        plot_df["importance"],
        xerr=plot_df["std"],
        color=sns.color_palette("viridis", len(plot_df)),
        edgecolor="black",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Importance (ROC-AUC decrease)")
    ax.set_title("Permutation Feature Importance (Top 20)")
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)

    plt.tight_layout()
    plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_permutation.png")
    plt.close()

    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10).to_string(index=False))

    return importance_df


def compute_shap_importance(
    model: tf.keras.Model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
) -> pd.DataFrame:
    """Compute and plot SHAP values."""
    print("\n" + "=" * 60)
    print("SHAP ANALYSIS")
    print("=" * 60)

    try:
        import shap

        # Use a subset for efficiency
        background = X_train[:100]
        test_subset = X_test[:200]

        print("Computing SHAP values (this may take a moment)...")
        
        # Use GradientExplainer for better compatibility with TensorFlow
        explainer = shap.GradientExplainer(model, background)
        shap_values = explainer.shap_values(test_subset)
        
        # Handle output format (might be list or array)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        # Calculate mean absolute SHAP for each feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        # Create importance DataFrame
        shap_df = pd.DataFrame({
            "feature": feature_names,
            "importance": mean_abs_shap,
        }).sort_values("importance", ascending=False)

        # 2.2 Summary plot (beeswarm)
        print("Generating: SHAP Summary Plot (Beeswarm)...")
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            test_subset,
            feature_names=feature_names,
            max_display=15,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_shap_summary.png")
        plt.close()

        # 2.3 Bar plot (mean absolute)
        print("Generating: SHAP Bar Plot...")
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values,
            test_subset,
            feature_names=feature_names,
            plot_type="bar",
            max_display=15,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_shap_bar.png")
        plt.close()

        # 2.4 Dependence plots for top features
        print("Generating: SHAP Dependence Plots...")
        top_indices = np.argsort(mean_abs_shap)[-4:][::-1]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()

        for i, idx in enumerate(top_indices):
            plt.sca(axes[i])
            shap.dependence_plot(
                idx,
                shap_values,
                test_subset,
                feature_names=feature_names,
                show=False,
                ax=axes[i],
            )

        plt.tight_layout()
        plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_shap_dependence.png")
        plt.close()

        # 2.5 Force Plot for individual predictions
        print("Generating: SHAP Force Plots (Individual Predictions)...")
        
        # Get predictions for the test subset
        y_pred_proba = model.predict(test_subset, verbose=0).flatten()
        y_test_subset = y_test[:200]
        
        # Find interesting samples: one true positive, one true negative, one false prediction
        tp_mask = (y_test_subset == 1) & (y_pred_proba >= 0.5)
        tn_mask = (y_test_subset == 0) & (y_pred_proba < 0.5)
        fp_mask = (y_test_subset == 0) & (y_pred_proba >= 0.5)
        fn_mask = (y_test_subset == 1) & (y_pred_proba < 0.5)
        
        # Select sample indices
        sample_indices = []
        sample_labels = []
        
        if np.any(tp_mask):
            idx = np.where(tp_mask)[0][0]
            sample_indices.append(idx)
            sample_labels.append(f"True Positive (prob={y_pred_proba[idx]:.2f})")
        if np.any(tn_mask):
            idx = np.where(tn_mask)[0][0]
            sample_indices.append(idx)
            sample_labels.append(f"True Negative (prob={y_pred_proba[idx]:.2f})")
        if np.any(fp_mask):
            idx = np.where(fp_mask)[0][0]
            sample_indices.append(idx)
            sample_labels.append(f"False Positive (prob={y_pred_proba[idx]:.2f})")
        elif np.any(fn_mask):
            idx = np.where(fn_mask)[0][0]
            sample_indices.append(idx)
            sample_labels.append(f"False Negative (prob={y_pred_proba[idx]:.2f})")
        
        # Create waterfall-style force plots using matplotlib
        if sample_indices:
            n_samples_plot = len(sample_indices)
            fig, axes = plt.subplots(n_samples_plot, 1, figsize=(14, 5 * n_samples_plot))
            if n_samples_plot == 1:
                axes = [axes]
            
            for ax, idx, label in zip(axes, sample_indices, sample_labels):
                sample_shap = shap_values[idx]
                
                # Get top contributing features (positive and negative)
                sorted_idx = np.argsort(np.abs(sample_shap))[::-1][:10]
                top_features = [feature_names[i] for i in sorted_idx]
                top_shap = [sample_shap[i] for i in sorted_idx]
                
                colors = ['#e74c3c' if v > 0 else '#3498db' for v in top_shap]
                
                y_pos = np.arange(len(top_features))
                ax.barh(y_pos, top_shap, color=colors, edgecolor='black', linewidth=0.5)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(top_features)
                ax.invert_yaxis()
                ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.8)
                ax.set_xlabel('SHAP Value (impact on prediction)')
                ax.set_title(f'{label}\nRed = pushes toward "Used", Blue = pushes toward "Never Used"')
            
            plt.tight_layout()
            plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_shap_force.png")
            plt.close()

        print("SHAP analysis complete!")
        
        return shap_df

    except ImportError:
        print("SHAP not installed. Skipping SHAP analysis.")
        print("Install with: pip install shap")
        return None
    except Exception as e:
        print(f"SHAP analysis failed: {e}")
        print("Skipping SHAP visualizations.")
        return None


def compute_integrated_gradients(
    model: tf.keras.Model,
    X_test: np.ndarray,
    feature_names: list,
    n_samples: int = 50,
    n_steps: int = 50,
) -> pd.DataFrame:
    """Compute Integrated Gradients for feature attribution."""
    print("\n" + "=" * 60)
    print("INTEGRATED GRADIENTS")
    print("=" * 60)

    @tf.function
    def compute_gradients(inputs):
        with tf.GradientTape() as tape:
            tape.watch(inputs)
            outputs = model(inputs)
        return tape.gradient(outputs, inputs)

    # Baseline (zeros)
    baseline = tf.zeros((1, X_test.shape[1]))
    test_subset = X_test[:n_samples]

    attributions_list = []

    print(f"Computing attributions for {n_samples} samples...")
    for i in range(n_samples):
        input_tensor = tf.convert_to_tensor(test_subset[i : i + 1], dtype=tf.float32)

        # Interpolate between baseline and input
        alphas = tf.linspace(0.0, 1.0, n_steps + 1)
        interpolated = baseline + alphas[:, tf.newaxis] * (input_tensor - baseline)

        # Compute gradients
        gradients = compute_gradients(interpolated)

        # Approximate integral using trapezoidal rule
        avg_gradients = tf.reduce_mean(gradients[:-1] + gradients[1:], axis=0) / 2
        integrated_grads = (input_tensor - baseline) * avg_gradients

        attributions_list.append(integrated_grads.numpy().flatten())

    attributions = np.array(attributions_list)

    # Mean absolute attribution per feature
    mean_attributions = np.abs(attributions).mean(axis=0)

    # Create DataFrame and sort
    ig_df = pd.DataFrame(
        {"feature": feature_names, "importance": mean_attributions}
    ).sort_values("importance", ascending=False)

    # 2.6a Bar plot - Top 20 features
    print("Generating: Integrated Gradients Bar Plot...")
    top_n = min(20, len(ig_df))
    plot_df = ig_df.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(
        range(len(plot_df)),
        plot_df["importance"],
        color=sns.color_palette("magma", len(plot_df)),
        edgecolor="black",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Mean |Attribution|")
    ax.set_title("Integrated Gradients Feature Attribution (Top 20)")

    plt.tight_layout()
    plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_integrated_gradients_bar.png")
    plt.close()

    # 2.6b Heatmap - Per-sample attributions for top features
    print("Generating: Integrated Gradients Heatmap...")
    
    # Select top 15 features for the heatmap
    top_feature_indices = [feature_names.index(f) for f in ig_df.head(15)["feature"]]
    top_feature_names = ig_df.head(15)["feature"].tolist()
    
    # Get attributions for top features (absolute values for visualization)
    heatmap_data = np.abs(attributions[:, top_feature_indices])
    
    # Normalize per sample for better visualization
    heatmap_normalized = heatmap_data / (heatmap_data.max(axis=1, keepdims=True) + 1e-10)
    
    # Select a subset of samples for readability (every nth sample)
    n_display = min(30, n_samples)
    sample_step = max(1, n_samples // n_display)
    display_indices = list(range(0, n_samples, sample_step))[:n_display]
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    sns.heatmap(
        heatmap_normalized[display_indices, :],
        xticklabels=top_feature_names,
        yticklabels=[f"Sample {i+1}" for i in display_indices],
        cmap="Reds",
        ax=ax,
        cbar_kws={"label": "Normalized Attribution"},
    )
    
    ax.set_xlabel("Feature")
    ax.set_ylabel("Sample")
    ax.set_title("Integrated Gradients - Per-Sample Feature Attribution Heatmap\n(Top 15 Features, Normalized)")
    plt.xticks(rotation=45, ha="right")
    
    plt.tight_layout()
    plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_integrated_gradients_heatmap.png")
    plt.close()

    print("\nTop 10 Features by Integrated Gradients:")
    print(ig_df.head(10).to_string(index=False))
    
    return ig_df


def compare_importance_methods(
    perm_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    ig_df: pd.DataFrame,
    feature_names: list,
) -> None:
    """Compare feature importance rankings across all three methods."""
    print("\n" + "=" * 60)
    print("IMPORTANCE METHOD COMPARISON")
    print("=" * 60)

    # Create rankings for each method
    perm_ranking = perm_df.copy()
    perm_ranking["perm_rank"] = range(1, len(perm_ranking) + 1)
    perm_ranking = perm_ranking.rename(columns={"importance": "perm_importance"})
    
    # Handle cases where SHAP or IG might be None
    if shap_df is not None:
        shap_ranking = shap_df.copy()
        shap_ranking["shap_rank"] = range(1, len(shap_ranking) + 1)
        shap_ranking = shap_ranking.rename(columns={"importance": "shap_importance"})
    else:
        shap_ranking = None
    
    if ig_df is not None:
        ig_ranking = ig_df.copy()
        ig_ranking["ig_rank"] = range(1, len(ig_ranking) + 1)
        ig_ranking = ig_ranking.rename(columns={"importance": "ig_importance"})
    else:
        ig_ranking = None
    
    # Merge all rankings
    comparison_df = perm_ranking[["feature", "perm_importance", "perm_rank"]].copy()
    
    if shap_ranking is not None:
        comparison_df = comparison_df.merge(
            shap_ranking[["feature", "shap_importance", "shap_rank"]], 
            on="feature", 
            how="left"
        )
    
    if ig_ranking is not None:
        comparison_df = comparison_df.merge(
            ig_ranking[["feature", "ig_importance", "ig_rank"]], 
            on="feature", 
            how="left"
        )
    
    # Calculate average rank
    rank_cols = ["perm_rank"]
    if shap_ranking is not None:
        rank_cols.append("shap_rank")
    if ig_ranking is not None:
        rank_cols.append("ig_rank")
    
    comparison_df["avg_rank"] = comparison_df[rank_cols].mean(axis=1)
    comparison_df = comparison_df.sort_values("avg_rank")
    
    # Select top 15 features by average rank
    top_15 = comparison_df.head(15).copy()
    
    # 2.7a Grouped Bar Chart - Rankings Comparison
    print("Generating: Method Comparison Bar Chart...")
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(top_15))
    width = 0.25
    
    # Plot bars for each method
    bars1 = ax.bar(x - width, top_15["perm_rank"], width, label="Permutation", color="#3498db", edgecolor="black", linewidth=0.5)
    
    if shap_ranking is not None:
        bars2 = ax.bar(x, top_15["shap_rank"], width, label="SHAP", color="#e74c3c", edgecolor="black", linewidth=0.5)
    
    if ig_ranking is not None:
        offset = width if shap_ranking is not None else 0
        bars3 = ax.bar(x + offset, top_15["ig_rank"], width, label="Integrated Gradients", color="#2ecc71", edgecolor="black", linewidth=0.5)
    
    ax.set_xlabel("Feature")
    ax.set_ylabel("Rank (lower is more important)")
    ax.set_title("Feature Importance Ranking Comparison Across Methods\n(Top 15 Features by Average Rank)")
    ax.set_xticks(x)
    ax.set_xticklabels(top_15["feature"], rotation=45, ha="right")
    ax.legend()
    ax.invert_yaxis()  # Lower rank = more important, so invert
    
    plt.tight_layout()
    plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_method_comparison_bars.png")
    plt.close()
    
    # 2.7b Heatmap - Rankings Table
    print("Generating: Method Comparison Heatmap...")
    
    # Create rank matrix for heatmap
    rank_matrix = top_15[["feature"] + rank_cols].set_index("feature")
    rank_matrix.columns = ["Permutation", "SHAP", "Integrated Gradients"][:len(rank_cols)]
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    sns.heatmap(
        rank_matrix,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn_r",  # Red=high rank (bad), Green=low rank (good)
        ax=ax,
        cbar_kws={"label": "Rank"},
        linewidths=0.5,
    )
    
    ax.set_title("Feature Importance Rankings by Method\n(Lower rank = More important)")
    ax.set_xlabel("Method")
    ax.set_ylabel("Feature")
    
    plt.tight_layout()
    plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_method_comparison_heatmap.png")
    plt.close()
    
    # 2.7c Summary Table with Average Rank
    print("Generating: Method Comparison Summary Table...")
    
    # Create a visual summary table
    summary_df = top_15[["feature", "avg_rank"] + rank_cols].copy()
    summary_df["avg_rank"] = summary_df["avg_rank"].round(1)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis("off")
    
    # Prepare table data
    col_labels = ["Feature", "Avg Rank", "Perm Rank"]
    if shap_ranking is not None:
        col_labels.append("SHAP Rank")
    if ig_ranking is not None:
        col_labels.append("IG Rank")
    
    table_data = []
    for _, row in summary_df.iterrows():
        row_data = [row["feature"], f"{row['avg_rank']:.1f}", int(row["perm_rank"])]
        if shap_ranking is not None:
            row_data.append(int(row["shap_rank"]) if pd.notna(row.get("shap_rank")) else "-")
        if ig_ranking is not None:
            row_data.append(int(row["ig_rank"]) if pd.notna(row.get("ig_rank")) else "-")
        table_data.append(row_data)
    
    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    
    # Style header
    for i in range(len(col_labels)):
        table[(0, i)].set_facecolor("#3498db")
        table[(0, i)].set_text_props(color="white", fontweight="bold")
    
    # Alternate row colors
    for i in range(1, len(table_data) + 1):
        for j in range(len(col_labels)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor("#ecf0f1")
    
    ax.set_title("Feature Importance Summary - All Methods\n(Sorted by Average Rank)", 
                 fontsize=14, fontweight="bold", pad=20)
    
    plt.tight_layout()
    plt.savefig(f"{CONFIG['feature_importance_dir']}/fi_method_comparison_table.png")
    plt.close()
    
    # Save comprehensive CSV
    comparison_df.to_csv(f"{CONFIG['feature_importance_dir']}/feature_importance_all_methods.csv", index=False)
    
    # Also save permutation importance separately for backward compatibility
    perm_df.to_csv(f"{CONFIG['feature_importance_dir']}/feature_importance_permutation.csv", index=False)
    
    print(f"\nFeature importance saved to {CONFIG['feature_importance_dir']}/")
    print("\nTop 10 Features by Average Rank:")
    print(comparison_df[["feature", "avg_rank"] + rank_cols].head(10).to_string(index=False))


# =============================================================================
# MAIN PIPELINE
# =============================================================================


def main():
    """Run the complete training pipeline."""
    print("\n" + "=" * 60)
    print("CRACK USAGE BINARY CLASSIFIER - TRAINING PIPELINE")
    print("=" * 60)

    # 1. Load and preprocess data
    df = load_and_preprocess_data(CONFIG["data_path"])

    # 2. Engineer features
    df = engineer_features(df)

    # 3. Run EDA
    run_eda(df)

    # 4. Prepare data for training
    (
        X_train,
        X_test,
        y_train,
        y_test,
        feature_names,
        class_weights,
        preprocessor,
    ) = prepare_data(df)

    # 5. Build model
    model = build_model(X_train.shape[1])

    # 6. Train model
    history = train_model(model, X_train, y_train, class_weights)

    # 7. Plot training history
    plot_training_history(history)

    # 8. Evaluate model
    evaluate_model(model, X_test, y_test)

    # 9. Feature importance analysis
    perm_df = compute_permutation_importance(model, X_test, y_test, feature_names)
    shap_df = compute_shap_importance(model, X_train, X_test, y_test, feature_names)
    ig_df = compute_integrated_gradients(model, X_test, feature_names)
    compare_importance_methods(perm_df, shap_df, ig_df, feature_names)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nOutputs saved to:")
    print(f"  - Models: {CONFIG['model_dir']}/")
    print(f"  - Input Data Plots: {CONFIG['input_data_dir']}/")
    print(f"  - Feature Importance Plots: {CONFIG['feature_importance_dir']}/")
    print("\nGenerated files:")
    print(f"\n  {CONFIG['input_data_dir']}/")
    for f in sorted(Path(CONFIG["input_data_dir"]).glob("*.png")):
        print(f"    - {f.name}")
    print(f"\n  {CONFIG['feature_importance_dir']}/")
    for f in sorted(Path(CONFIG["feature_importance_dir"]).glob("*.png")):
        print(f"    - {f.name}")


if __name__ == "__main__":
    main()
