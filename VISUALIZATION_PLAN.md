# Visualization Plan - EDA & Feature Importance

## Overview

This document outlines the visualization strategy for:
1. **Exploratory Data Analysis (EDA)** - Understanding input features before training
2. **Feature Importance Visualization** - Interpreting model decisions after training

---

## Part 1: Exploratory Data Analysis (EDA)

### 1.1 Target Variable Distribution

```
┌─────────────────────────────────────────────────────────────┐
│                 CRACK USAGE DISTRIBUTION                     │
│  ┌─────────────────────────────────────────────────────┐    │
│  │                                                     │    │
│  │   ████████████████████████████████  Never Used     │    │
│  │   ████                              Used           │    │
│  │                                                     │    │
│  │   Countplot showing class imbalance                │    │
│  │   + Percentage annotations                         │    │
│  │                                                     │    │
│  └─────────────────────────────────────────────────────┘    │
│  Plot: sns.countplot() with value annotations               │
└─────────────────────────────────────────────────────────────┘
```

**Purpose**: Visualize class imbalance between "Never Used" (CL0) and "Used" (CL1-CL6)

---

### 1.2 Demographic Feature Distributions

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    DEMOGRAPHIC FEATURES (Categorical)                        │
│                                                                              │
│  ┌───────────────────────┐  ┌───────────────────────┐  ┌─────────────────┐  │
│  │   AGE DISTRIBUTION    │  │  GENDER DISTRIBUTION  │  │    COUNTRY      │  │
│  │   ┌─┐                 │  │                       │  │                 │  │
│  │   │ │ ┌─┐             │  │    ████  M            │  │   UK ████████   │  │
│  │   │ │ │ │ ┌─┐         │  │    ████  F            │  │   USA ███       │  │
│  │   │ │ │ │ │ │ ┌─┐     │  │                       │  │   Other ██      │  │
│  │  18-24 25-34 ...      │  │                       │  │                 │  │
│  └───────────────────────┘  └───────────────────────┘  └─────────────────┘  │
│                                                                              │
│  ┌───────────────────────────────────┐  ┌─────────────────────────────────┐ │
│  │      EDUCATION LEVEL              │  │        ETHNICITY                │ │
│  │   Horizontal bar chart            │  │   Horizontal bar chart          │ │
│  │   (long labels need horizontal)   │  │                                 │ │
│  └───────────────────────────────────┘  └─────────────────────────────────┘ │
│                                                                              │
│  Plot: sns.countplot() with hue='Crack' for each                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Plots**:
| Feature | Plot Type | Configuration |
|---------|-----------|---------------|
| Age | Countplot (vertical) | `hue='Crack'`, ordered by age range |
| Gender | Countplot (vertical) | `hue='Crack'` |
| Education | Countplot (horizontal) | `hue='Crack'`, long labels |
| Country | Countplot (horizontal) | `hue='Crack'` |
| Ethnicity | Countplot (horizontal) | `hue='Crack'` |

---

### 1.3 Personality Score Distributions

```
┌─────────────────────────────────────────────────────────────────────────────┐
│              PERSONALITY SCORES - Big Five (Continuous)                      │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                     DISTRIBUTION GRID (2x3)                          │    │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                  │    │
│  │  │  Nscore     │  │  Escore     │  │  Oscore     │                  │    │
│  │  │  ~~~∩~~~    │  │  ~~~∩~~~    │  │  ~~~∩~~~    │                  │    │
│  │  │ Neuroticism │  │ Extraversion│  │  Openness   │                  │    │
│  │  └─────────────┘  └─────────────┘  └─────────────┘                  │    │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                  │    │
│  │  │  AScore     │  │  Cscore     │  │             │                  │    │
│  │  │  ~~~∩~~~    │  │  ~~~∩~~~    │  │  (empty)    │                  │    │
│  │  │Agreeableness│  │Conscientious│  │             │                  │    │
│  │  └─────────────┘  └─────────────┘  └─────────────┘                  │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: sns.histplot() with kde=True, hue='Crack'                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Compare distribution of Big Five personality traits between crack users and non-users

---

### 1.4 Behavioral Score Distributions

```
┌─────────────────────────────────────────────────────────────────────────────┐
│              BEHAVIORAL SCORES (Impulsive & Sensation Seeking)               │
│                                                                              │
│  ┌──────────────────────────────┐  ┌──────────────────────────────┐         │
│  │       IMPULSIVE SCORE        │  │    SENSATION SEEKING (SS)    │         │
│  │                              │  │                              │         │
│  │      ▄▄▄▄                    │  │         ▄▄▄▄                 │         │
│  │    ▄█████▄    Never Used     │  │       ▄██████▄               │         │
│  │  ▄█████████▄  ────           │  │     ▄██████████▄             │         │
│  │▄█████████████▄ Used          │  │   ▄██████████████▄           │         │
│  │               ----           │  │                              │         │
│  └──────────────────────────────┘  └──────────────────────────────┘         │
│                                                                              │
│  Plot: sns.kdeplot() with fill=True, hue='Crack', alpha=0.5                 │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Impulsivity and sensation seeking are key predictors - show separation between classes

---

### 1.5 Correlation Heatmap

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    CORRELATION MATRIX - Numerical Features                   │
│                                                                              │
│           Nscore  Escore  Oscore  AScore  Cscore  Impulsive  SS   Crack     │
│  Nscore   [ 1.0 ] [-0.3 ] [ 0.1 ] [-0.2 ] [-0.3 ] [  0.2  ] [0.1] [0.15]   │
│  Escore   [-0.3 ] [ 1.0 ] [ 0.2 ] [ 0.1 ] [ 0.1 ] [ -0.1  ] [0.3] [-0.05]  │
│  Oscore   [ 0.1 ] [ 0.2 ] [ 1.0 ] [ 0.0 ] [-0.1 ] [  0.1  ] [0.4] [0.10]   │
│  AScore   [-0.2 ] [ 0.1 ] [ 0.0 ] [ 1.0 ] [ 0.2 ] [ -0.2  ] [-0.1][-0.08]  │
│  Cscore   [-0.3 ] [ 0.1 ] [-0.1 ] [ 0.2 ] [ 1.0 ] [ -0.4  ] [-0.2][-0.12]  │
│  Impulsive[ 0.2 ] [-0.1 ] [ 0.1 ] [-0.2 ] [-0.4 ] [  1.0  ] [0.5] [0.18]   │
│  SS       [ 0.1 ] [ 0.3 ] [ 0.4 ] [-0.1 ] [-0.2 ] [  0.5  ] [1.0] [0.20]   │
│  Crack    [0.15 ] [-0.05] [0.10 ] [-0.08] [-0.12] [ 0.18  ] [0.2] [1.0 ]   │
│                                                                              │
│  Plot: sns.heatmap() with annot=True, cmap='RdBu_r', center=0               │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Identify multicollinearity and initial feature-target correlations

---

### 1.6 Pairplot for Key Features

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PAIRPLOT - High-Impact Features                           │
│                                                                              │
│  Features: Nscore, Cscore, Impulsive, SS (top correlated with Crack)        │
│                                                                              │
│  ┌─────────┬─────────┬─────────┬─────────┐                                  │
│  │ Nscore  │    ●    │    ●    │    ●    │                                  │
│  │  hist   │  ●  ●   │   ● ●   │  ●   ●  │                                  │
│  ├─────────┼─────────┼─────────┼─────────┤                                  │
│  │   ●  ●  │ Cscore  │    ●    │    ●    │                                  │
│  │  ● ● ●  │  hist   │   ●●    │   ● ●   │                                  │
│  ├─────────┼─────────┼─────────┼─────────┤                                  │
│  │    ●●   │   ● ●   │Impulsive│    ●    │                                  │
│  │   ●  ●  │  ●   ●  │  hist   │  ●● ●   │                                  │
│  ├─────────┼─────────┼─────────┼─────────┤                                  │
│  │   ●  ●  │  ●  ●   │   ● ●   │   SS    │                                  │
│  │  ●   ●● │ ●    ●  │  ●   ●  │  hist   │                                  │
│  └─────────┴─────────┴─────────┴─────────┘                                  │
│                                                                              │
│  Plot: sns.pairplot(hue='Crack', diag_kind='kde', corner=True)              │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Visualize pairwise relationships and class separability

---

### 1.7 Boxplots by Target Class

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    BOXPLOTS - Features by Crack Usage                        │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │  Nscore    ├──[██████|████]──┤    ├──[████████|██████████]──┤      │    │
│  │  Escore    ├──[████|██████]──┤    ├──[██████|████]──┤              │    │
│  │  Oscore    ├──[██████|████]──┤    ├──[████████|██████]──┤          │    │
│  │  AScore    ├──[██████|████]──┤    ├──[████|██████]──┤              │    │
│  │  Cscore    ├──[████████|████]─┤   ├──[████|██████]──┤              │    │
│  │  Impulsive ├──[████|██████]──┤    ├──[██████████|████████]──┤      │    │
│  │  SS        ├──[████|██████]──┤    ├──[████████████|██████████]──┤  │    │
│  │                                                                     │    │
│  │            Never Used (0)              Used (1)                    │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: sns.boxplot() with x='Crack', y=feature (in subplot grid)            │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Compare feature distributions between classes, identify separability

---

### 1.8 Violin Plots for Detailed Distribution

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    VIOLIN PLOTS - Distribution Shape by Class                │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │         Never Used              Used                               │    │
│  │            ╭──╮                ╭────╮                               │    │
│  │           ╱    ╲              ╱      ╲                              │    │
│  │    SS    │      │            │        │                             │    │
│  │           ╲    ╱              ╲      ╱                              │    │
│  │            ╰──╯                ╰────╯                               │    │
│  │                                                                     │    │
│  │            ╭──╮                ╭──────╮                             │    │
│  │           ╱    ╲              ╱        ╲                            │    │
│  │ Impulsive│      │            │          │                           │    │
│  │           ╲    ╱              ╲        ╱                            │    │
│  │            ╰──╯                ╰──────╯                             │    │
│  │                                                                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: sns.violinplot(x='Crack', y=feature, split=True)                     │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Show full distribution shape, not just quartiles

---

## Part 2: Feature Importance Visualization (Post-Training)

### 2.1 Permutation Importance Bar Chart

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PERMUTATION IMPORTANCE                                    │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │  SS              ████████████████████████████████  0.045 ± 0.008   │    │
│  │  Impulsive       ██████████████████████████        0.038 ± 0.006   │    │
│  │  Nscore          ████████████████████              0.028 ± 0.005   │    │
│  │  Cscore          ██████████████████                0.025 ± 0.004   │    │
│  │  Age_25-34       ████████████                      0.015 ± 0.003   │    │
│  │  Oscore          ██████████                        0.012 ± 0.003   │    │
│  │  Education_...   ████████                          0.010 ± 0.002   │    │
│  │  Gender_M        ██████                            0.008 ± 0.002   │    │
│  │  Country_UK      ████                              0.005 ± 0.001   │    │
│  │  ...             ██                                0.002 ± 0.001   │    │
│  │                                                                     │    │
│  │  ◄──────────────────────────────────────────────────────────────►  │    │
│  │  0.00                    Importance Score                    0.05  │    │
│  │                                                                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: sns.barplot() with error bars, sorted descending                     │
│  Show top 15-20 features                                                    │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Code**:
```python
from sklearn.inspection import permutation_importance

result = permutation_importance(model, X_test, y_test, n_repeats=30, 
                                 scoring='roc_auc', random_state=42)

# Create DataFrame for plotting
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': result.importances_mean,
    'std': result.importances_std
}).sort_values('importance', ascending=False).head(20)

# Plot
fig, ax = plt.subplots(figsize=(10, 8))
sns.barplot(data=importance_df, x='importance', y='feature', 
            xerr=importance_df['std'], ax=ax, palette='viridis')
ax.set_title('Permutation Feature Importance (ROC-AUC)')
```

---

### 2.2 SHAP Summary Plot

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    SHAP SUMMARY PLOT (Beeswarm)                              │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │  SS           ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●                    │    │
│  │               Low ◄─────────────────────────► High                 │    │
│  │                                                                     │    │
│  │  Impulsive    ●●●●●●●●●●●●●●●●●●●●●●●●●●●                          │    │
│  │                                                                     │    │
│  │  Nscore       ●●●●●●●●●●●●●●●●●●●●●●                               │    │
│  │                                                                     │    │
│  │  Cscore       ●●●●●●●●●●●●●●●●●●                                   │    │
│  │                                                                     │    │
│  │  Oscore       ●●●●●●●●●●●●●●                                       │    │
│  │                                                                     │    │
│  │               ◄──────────────────────────────────────────────────► │    │
│  │               -0.3          SHAP Value (impact)           +0.3    │    │
│  │                                                                     │    │
│  │  Color: Feature Value (Blue=Low, Red=High)                         │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: shap.summary_plot(shap_values, X_test, feature_names)                │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Code**:
```python
import shap

# Create explainer
explainer = shap.DeepExplainer(model, X_train[:100])
shap_values = explainer.shap_values(X_test[:200])

# Summary plot (beeswarm)
shap.summary_plot(shap_values, X_test[:200], feature_names=feature_names,
                  max_display=15, show=False)
plt.tight_layout()
plt.savefig('outputs/shap_summary.png', dpi=150)
```

---

### 2.3 SHAP Bar Plot (Mean Absolute)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    SHAP FEATURE IMPORTANCE (Mean |SHAP|)                     │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │  SS              ████████████████████████████████████████          │    │
│  │  Impulsive       ██████████████████████████████████                │    │
│  │  Nscore          ████████████████████████████                      │    │
│  │  Cscore          ██████████████████████████                        │    │
│  │  Oscore          ████████████████████                              │    │
│  │  AScore          ██████████████████                                │    │
│  │  Escore          ████████████████                                  │    │
│  │  Age_25-34       ██████████████                                    │    │
│  │  Risk_Score      ████████████                                      │    │
│  │  ...             ██████████                                        │    │
│  │                                                                     │    │
│  │               ◄──────────────────────────────────────────────────► │    │
│  │               0.00             mean(|SHAP value|)            0.15  │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: shap.summary_plot(shap_values, plot_type='bar')                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 2.4 SHAP Dependence Plots

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    SHAP DEPENDENCE PLOTS (Top 4 Features)                    │
│                                                                              │
│  ┌───────────────────────────┐  ┌───────────────────────────┐               │
│  │  SS vs SHAP Value         │  │  Impulsive vs SHAP Value  │               │
│  │         ●●●               │  │              ●●●          │               │
│  │       ●●●●●●              │  │           ●●●●●●          │               │
│  │     ●●●●●●●●●             │  │         ●●●●●●●●          │               │
│  │   ●●●●●●●●●●●             │  │       ●●●●●●●●●●          │               │
│  │  ●●●●●●●●●●●●●            │  │     ●●●●●●●●●●●●●         │               │
│  │    (colored by Impulsive) │  │    (colored by SS)        │               │
│  └───────────────────────────┘  └───────────────────────────┘               │
│                                                                              │
│  ┌───────────────────────────┐  ┌───────────────────────────┐               │
│  │  Nscore vs SHAP Value     │  │  Cscore vs SHAP Value     │               │
│  │       ●●●●●               │  │  ●●●●●                    │               │
│  │     ●●●●●●●●              │  │    ●●●●●●●                │               │
│  │   ●●●●●●●●●●●             │  │      ●●●●●●●●             │               │
│  │  ●●●●●●●●●●●●●            │  │        ●●●●●●●●●          │               │
│  │    (colored by AScore)    │  │    (colored by Impulsive) │               │
│  └───────────────────────────┘  └───────────────────────────┘               │
│                                                                              │
│  Plot: shap.dependence_plot(feature, shap_values, X_test)                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Show how feature values relate to SHAP contributions, with interaction coloring

---

### 2.5 SHAP Force Plot (Individual Predictions)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    SHAP FORCE PLOT (Single Prediction)                       │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │  Base value = 0.12                      Prediction = 0.78           │    │
│  │       │                                        │                    │    │
│  │       ▼                                        ▼                    │    │
│  │  ┌────────────────────────────────────────────────────────────┐    │    │
│  │  │ SS=1.8 ▶▶▶▶ Impulsive=0.9 ▶▶▶ Nscore=0.7 ▶▶ Cscore=-1.2 ◀ │    │    │
│  │  │    +0.25        +0.18          +0.12       -0.08           │    │    │
│  │  └────────────────────────────────────────────────────────────┘    │    │
│  │                                                                     │    │
│  │  Red = pushes prediction higher (toward "Used")                    │    │
│  │  Blue = pushes prediction lower (toward "Never Used")              │    │
│  │                                                                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: shap.force_plot(explainer.expected_value, shap_values[i], X_test[i]) │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Explain individual predictions - useful for model interpretability

---

### 2.6 Integrated Gradients Heatmap

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    INTEGRATED GRADIENTS - Feature Attribution                │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │  Sample │ Nscore│Escore│Oscore│AScore│Cscore│Impuls│  SS  │ Age...│    │
│  │  ───────┼───────┼──────┼──────┼──────┼──────┼──────┼──────┼───────│    │
│  │    1    │ ░░░░░ │ ░░░  │ ░░░░ │ ░░   │ ▓▓▓▓ │ ████ │ ████ │ ░░░  │    │
│  │    2    │ ████  │ ░░   │ ░░░  │ ░░░  │ ░░░░ │ ████ │ ████ │ ░░   │    │
│  │    3    │ ░░░░  │ ░░░░ │ ████ │ ░░   │ ▓▓▓▓ │ ░░░░ │ ████ │ ░░░  │    │
│  │    4    │ ░░░   │ ░░░░ │ ░░   │ ████ │ ░░░░ │ ████ │ ░░░░ │ ████ │    │
│  │   ...   │  ...  │ ...  │ ...  │ ...  │ ...  │ ...  │ ...  │ ...  │    │
│  │                                                                     │    │
│  │  Color: Attribution magnitude (darker = more important)            │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: sns.heatmap(attributions, cmap='Reds', annot=False)                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 2.7 Feature Importance Comparison

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    METHOD COMPARISON - Feature Rankings                      │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │  Feature     │ Permutation │   SHAP    │  Integrated │  Average   │    │
│  │              │    Rank     │   Rank    │   Gradients │   Rank     │    │
│  │  ────────────┼─────────────┼───────────┼─────────────┼────────────│    │
│  │  SS          │      1      │     1     │      1      │    1.0     │    │
│  │  Impulsive   │      2      │     2     │      2      │    2.0     │    │
│  │  Nscore      │      3      │     4     │      3      │    3.3     │    │
│  │  Cscore      │      4      │     3     │      4      │    3.7     │    │
│  │  Oscore      │      5      │     5     │      6      │    5.3     │    │
│  │  ...         │     ...     │    ...    │     ...     │    ...     │    │
│  │                                                                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  Plot: Grouped bar chart or heatmap showing rank consistency                │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Purpose**: Validate feature importance consistency across methods

---

## Output Files

| Visualization | Filename | Purpose |
|---------------|----------|---------|
| Target Distribution | `outputs/eda_target_distribution.png` | Class imbalance |
| Demographics Grid | `outputs/eda_demographics.png` | Categorical features |
| Personality Distributions | `outputs/eda_personality_dist.png` | Big Five by class |
| Behavioral Scores | `outputs/eda_behavioral_scores.png` | Impulsive & SS |
| Correlation Heatmap | `outputs/eda_correlation_heatmap.png` | Feature correlations |
| Pairplot | `outputs/eda_pairplot.png` | Pairwise relationships |
| Boxplots | `outputs/eda_boxplots.png` | Feature by class |
| Violin Plots | `outputs/eda_violins.png` | Distribution shapes |
| Permutation Importance | `outputs/fi_permutation.png` | Model-agnostic importance |
| SHAP Summary | `outputs/fi_shap_summary.png` | SHAP beeswarm |
| SHAP Bar | `outputs/fi_shap_bar.png` | Mean absolute SHAP |
| SHAP Dependence | `outputs/fi_shap_dependence.png` | Feature interactions |
| SHAP Force | `outputs/fi_shap_force.html` | Individual explanations |
| Integrated Gradients | `outputs/fi_integrated_gradients.png` | TF-native attributions |
| Method Comparison | `outputs/fi_method_comparison.png` | Ranking consistency |

---

## Visualization Settings

```python
# Global style settings
import seaborn as sns
import matplotlib.pyplot as plt

# Set style
sns.set_theme(style='whitegrid', palette='husl')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Color palette for binary classes
CLASS_PALETTE = {0: '#2ecc71', 1: '#e74c3c'}  # Green=Never Used, Red=Used
CLASS_LABELS = {0: 'Never Used', 1: 'Used'}
```

---

## Execution Order

### Phase 1: EDA (Before Training)
1. Load and preprocess data
2. Generate all EDA plots
3. Save to `outputs/eda_*.png`
4. Review for data quality issues

### Phase 2: Feature Importance (After Training)
1. Train model
2. Compute permutation importance
3. Generate SHAP values
4. Compute integrated gradients
5. Create comparison analysis
6. Save to `outputs/fi_*.png`
