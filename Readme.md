# Readme — Common ML Imports & Quick Reference

This document collects commonly used imports, concise explanations, and quick how-to steps for common data‑science tasks so you can get started fast.

## Table of contents
- Quick start
- Common imports
- Tasks (1–10): definition, quick steps, expected outputs
- Tips & checklist
- Follow

## Quick start
1. Create a virtual environment:
    ```bash
    # macOS / Linux (bash, zsh)
    python -m venv .venv
    source .venv/bin/activate

    # Windows (Command Prompt)
    python -m venv .venv
    .venv\Scripts\activate

    # Windows (PowerShell)
    python -m venv .venv
    .venv\Scripts\Activate.ps1

    # One‑line examples:
    # macOS/Linux: python -m venv .venv && source .venv/bin/activate
    # Windows (CMD): python -m venv .venv && .venv\Scripts\activate
    ```
2. Install dependencies:
    pip install -r requirements.txt
3. Open the Readme and follow the short task recipes below.

## Common imports
```python
# Standard libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Scikit-learn & SciPy
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, r2_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn import svm
from scipy.cluster.hierarchy import dendrogram, linkage
```

## Tasks (concise recipes)

1) Data Cleaning
- Definition: Remove incorrect/duplicate/incomplete rows and standardize names.
- How to:
  - df = df.drop_duplicates()
  - df = df.dropna() or df.fillna(value)
  - df.drop(columns=['col_to_remove'], inplace=True)
  - df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
- Result: Clean DataFrame ready for analysis.

2) Data Transformation
- Definition: Convert raw values to ML-friendly formats.
- How to:
  - df['cat'] = df['cat'].map(mapping_dict)
  - cat_cols = df.select_dtypes(include=['object']).columns
  - df[cat_cols].nunique(), df[cat_cols].value_counts()
- Result: Numerically encoded data for models.

3) Data Reduction (PCA)
- Definition: Reduce feature dimensionality while preserving variance.
- How to:
  - X = StandardScaler().fit_transform(X)
  - pca = PCA(n_components=2).fit_transform(X)
  - plt.scatter(pca[:,0], pca[:,1], c=y)
- Result: Lower‑dimensional visualization and features.

4) Feature Extraction
- Definition: Create informative features from raw data (e.g., image filters).
- How to:
  - Use scipy.ndimage.filters for Gaussian/Sobel
  - Visualize with plt.imshow()
- Result: New features highlighting patterns.

5) Decision Tree Classification
- Definition: Tree-based classifier using splitting rules.
- How to:
  - X_train, X_test, y_train, y_test = train_test_split(X, y)
  - model = DecisionTreeClassifier().fit(X_train, y_train)
  - preds = model.predict(X_test); print(accuracy_score(y_test, preds))
- Result: Accuracy, confusion matrix.

6) Support Vector Machine (SVM)
- Definition: Finds boundaries that separate classes.
- How to:
  - model = svm.SVC(kernel='rbf').fit(X_train, y_train)
  - Plot decision boundary with contourf for 2D data.
- Result: Decision boundary plots and metrics.

7) Multilayer Perceptron (MLP)
- Definition: Feedforward neural network for classification.
- How to:
  - model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300).fit(X_train, y_train)
  - Evaluate with classification_report(confusion_matrix)
- Result: Performance metrics.

8) Regression
- Definition: Predict continuous targets.
- How to:
  - reg = LinearRegression().fit(X_train, y_train)
  - preds = reg.predict(X_test); print(r2_score(y_test, preds))
  - plt.scatter(X_test[:,0], y_test); plt.plot(X_test[:,0], preds)
- Result: Trend line and r².

9) K-Means Clustering
- Definition: Partition data into K clusters.
- How to:
  - km = KMeans(n_clusters=K).fit(X)
  - Use elbow method: plot inertia for different K
  - plt.scatter(X[:,0], X[:,1], c=km.labels_)
- Result: Cluster assignments and visuals.

10) Hierarchical Clustering
- Definition: Builds a dendrogram of nested clusters.
- How to:
  - Z = linkage(X, method='ward')
  - dendrogram(Z); plt.show()
- Result: Dendrogram showing cluster hierarchy.

## Tips & checklist
- Always inspect df.head(), df.info(), df.describe() first.
- Scale features for PCA, SVM, K-Means.
- Use stratify in train_test_split for imbalanced classes.
- Save preprocessing pipeline (e.g., sklearn Pipeline) for reproducibility.

If you want this README customized to your dataset or need short runnable examples for any task above, ask and provide a small sample of your data.

Follow me on GitHub for more snippets and updates.
