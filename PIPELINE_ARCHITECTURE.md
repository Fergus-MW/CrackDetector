# Crack Usage Binary Classifier - Training Pipeline Architecture

## Overview

A TensorFlow-based binary classification pipeline optimized for Apple Silicon (M1/M2/M3) to predict crack cocaine usage from demographic and personality data.

## Dataset

**Source**: `Drug_Consumption.csv` (1,885 records)

### Features to Keep
| Feature | Type | Description |
|---------|------|-------------|
| Age | Categorical | Age ranges (18-24, 25-34, 35-44, 45-54, 55-64, 65+) |
| Gender | Categorical | M/F |
| Education | Categorical | Education level |
| Country | Categorical | Country of residence |
| Ethnicity | Categorical | Ethnic background |
| Nscore | Continuous | Neuroticism (Big Five) |
| Escore | Continuous | Extraversion (Big Five) |
| Oscore | Continuous | Openness (Big Five) |
| AScore | Continuous | Agreeableness (Big Five) |
| Cscore | Continuous | Conscientiousness (Big Five) |
| Impulsive | Continuous | Impulsivity score |
| SS | Continuous | Sensation Seeking score |

### Target Variable
- **Crack**: Binary classification (CL0 = "Never Used" → 0, CL1-CL6 = "Used" → 1)

### Features to Drop
All other drug columns: Alcohol, Amphet, Amyl, Benzos, Caff, Cannabis, Choc, Coke, Ecstasy, Heroin, Ketamine, Legalh, LSD, Meth, Mushrooms, Nicotine, Semer, VSA

---

## Pipeline Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    DATA PIPELINE ARCHITECTURE                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐    ┌──────────────────┐    ┌────────────────────────┐     │
│  │   Raw CSV   │───▶│  Data Cleaning   │───▶│  Feature Engineering   │     │
│  │   Loading   │    │  & Filtering     │    │  & Transformation      │     │
│  └─────────────┘    └──────────────────┘    └────────────────────────┘     │
│                                                        │                    │
│                                                        ▼                    │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    FEATURE ENGINEERING LAYER                         │   │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐  │   │
│  │  │  Categorical    │  │   Numerical     │  │   Interaction       │  │   │
│  │  │  Encoding       │  │   Scaling       │  │   Features          │  │   │
│  │  │  (One-Hot)      │  │   (Standard)    │  │   (Polynomial)      │  │   │
│  │  └─────────────────┘  └─────────────────┘  └─────────────────────┘  │   │
│  │  ┌─────────────────┐  ┌─────────────────┐                           │   │
│  │  │  Personality    │  │   Risk Score    │                           │   │
│  │  │  Clusters       │  │   Composite     │                           │   │
│  │  │  (K-Means)      │  │   Features      │                           │   │
│  │  └─────────────────┘  └─────────────────┘                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                   │                                         │
│                                   ▼                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    TENSORFLOW KERAS MODEL                            │   │
│  │                    (Apple Silicon Optimized)                         │   │
│  │  ┌──────────────────────────────────────────────────────────────┐   │   │
│  │  │  Input Layer (Preprocessed Features)                          │   │   │
│  │  │       ↓                                                       │   │   │
│  │  │  Dense(128, relu) + BatchNorm + Dropout(0.3)                  │   │   │
│  │  │       ↓                                                       │   │   │
│  │  │  Dense(64, relu) + BatchNorm + Dropout(0.3)                   │   │   │
│  │  │       ↓                                                       │   │   │
│  │  │  Dense(32, relu) + BatchNorm + Dropout(0.2)                   │   │   │
│  │  │       ↓                                                       │   │   │
│  │  │  Output Dense(1, sigmoid) → Binary Classification             │   │   │
│  │  └──────────────────────────────────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                   │                                         │
│                                   ▼                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    FEATURE IMPORTANCE ANALYSIS                       │   │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐  │   │
│  │  │  Permutation    │  │   SHAP Values   │  │   Integrated        │  │   │
│  │  │  Importance     │  │   (DeepExplainer)│  │   Gradients         │  │   │
│  │  └─────────────────┘  └─────────────────┘  └─────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Component Details

### 1. Data Loading & Cleaning

```python
# Load data
df = pd.read_csv('Drug_Consumption.csv')

# Drop ID and all drug columns except Crack
drug_columns = ['Alcohol', 'Amphet', 'Amyl', 'Benzos', 'Caff', 'Cannabis', 
                'Choc', 'Coke', 'Ecstasy', 'Heroin', 'Ketamine', 'Legalh', 
                'LSD', 'Meth', 'Mushrooms', 'Nicotine', 'Semer', 'VSA']
df = df.drop(columns=['ID'] + drug_columns)

# Convert Crack to binary (CL0 = 0, else = 1)
df['Crack'] = df['Crack'].apply(lambda x: 0 if x == 'CL0' else 1)
```

### 2. Feature Engineering

#### Categorical Encoding
- **One-Hot Encoding** for: Age, Gender, Education, Country, Ethnicity
- Creates sparse binary features for each category

#### Numerical Scaling
- **StandardScaler** for personality scores (zero mean, unit variance)
- Features: Nscore, Escore, Oscore, AScore, Cscore, Impulsive, SS

#### Engineered Features

| Feature | Formula | Rationale |
|---------|---------|-----------|
| Risk Score | `Impulsive + SS - Cscore` | Combines risk-related traits |
| Emotional Stability | `-(Nscore) + AScore` | Inverse neuroticism + agreeableness |
| Personality Cluster | K-Means on Big Five | Captures personality archetypes |
| Impulsive × SS | `Impulsive * SS` | Interaction of risk factors |
| Age-Education Combo | Encoded interaction | Demographic interaction |

### 3. Class Imbalance Strategy

Crack usage is typically rare in the population. Strategies to handle:

1. **Class Weights**: Inverse frequency weighting
   ```python
   class_weights = {0: 1.0, 1: (n_negative / n_positive)}
   ```

2. **SMOTE**: Synthetic Minority Oversampling (optional)
   ```python
   from imblearn.over_sampling import SMOTE
   X_resampled, y_resampled = SMOTE().fit_resample(X_train, y_train)
   ```

3. **Focal Loss**: Emphasize hard examples (alternative to binary cross-entropy)

### 4. Model Architecture

```python
import tensorflow as tf

def build_model(input_dim):
    model = tf.keras.Sequential([
        # Input
        tf.keras.layers.Input(shape=(input_dim,)),
        
        # Hidden Layer 1
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        
        # Hidden Layer 2
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        
        # Hidden Layer 3
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        
        # Output
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model
```

### 5. Apple Silicon Optimization

```python
# Install tensorflow-metal for GPU acceleration
# pip install tensorflow-metal

# Verify Metal GPU is available
print("Devices:", tf.config.list_physical_devices())

# Enable mixed precision for faster training
tf.keras.mixed_precision.set_global_policy('mixed_float16')
```

### 6. Training Configuration

```python
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_auc', 
        patience=15, 
        restore_best_weights=True,
        mode='max'
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=5
    ),
    tf.keras.callbacks.ModelCheckpoint(
        'best_model.keras',
        monitor='val_auc',
        save_best_only=True,
        mode='max'
    )
]

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks
)
```

---

## Feature Importance Methods

### 1. Permutation Importance (Model-Agnostic)
```python
from sklearn.inspection import permutation_importance

result = permutation_importance(model, X_test, y_test, 
                                 n_repeats=30, random_state=42,
                                 scoring='roc_auc')
```

### 2. SHAP Values (Deep Learning Specific)
```python
import shap

explainer = shap.DeepExplainer(model, X_train[:100])
shap_values = explainer.shap_values(X_test[:100])
shap.summary_plot(shap_values, X_test[:100], feature_names=feature_names)
```

### 3. Integrated Gradients (TensorFlow Native)
```python
import tensorflow as tf

@tf.function
def integrated_gradients(model, baseline, input_tensor, steps=50):
    # Interpolate between baseline and input
    alphas = tf.linspace(0.0, 1.0, steps)
    interpolated = baseline + alphas[:, tf.newaxis] * (input_tensor - baseline)
    
    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        predictions = model(interpolated)
    
    gradients = tape.gradient(predictions, interpolated)
    avg_gradients = tf.reduce_mean(gradients, axis=0)
    integrated_grads = (input_tensor - baseline) * avg_gradients
    
    return integrated_grads
```

---

## Evaluation Metrics

| Metric | Purpose |
|--------|---------|
| **ROC-AUC** | Overall discriminative ability |
| **PR-AUC** | Performance on imbalanced classes |
| **Precision** | Minimize false positives |
| **Recall** | Minimize false negatives |
| **F1-Score** | Harmonic mean of precision/recall |
| **Confusion Matrix** | Visual breakdown of predictions |

---

## Dependencies

```txt
tensorflow>=2.13.0
tensorflow-metal>=1.0.0  # Apple Silicon GPU
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
shap>=0.42.0
imbalanced-learn>=0.11.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## Directory Structure

```
vibeDataAnalysis/
├── Drug_Consumption.csv          # Raw data
├── Drug_Consumption_Quantified.csv
├── main.py                       # Training pipeline
├── PIPELINE_ARCHITECTURE.md      # This document
├── pyproject.toml
├── models/
│   └── best_model.keras          # Saved model
├── outputs/
│   ├── feature_importance.png
│   ├── shap_summary.png
│   └── training_history.png
└── README.md
```
