# === Fairness Audit: COMPAS Dataset ===


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# --- AIF360 imports ---
from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing

# Load COMPAS dataset
compas = CompasDataset()
print("Features:", len(compas.feature_names))
print("Instances:", compas.features.shape[0])

# Define privileged and unprivileged groups
# Note: in AIF360’s default COMPAS, race=1 indicates Caucasian, race=0 non-Caucasian
privileged_groups = [{'race': 1}]
unprivileged_groups = [{'race': 0}]

# --- Step 1: Dataset-level fairness metrics ---
metric_orig = BinaryLabelDatasetMetric(
    compas,
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)
print("\n=== Original Dataset Fairness ===")
print("Mean difference:", metric_orig.mean_difference())
print("Disparate impact ratio:", metric_orig.disparate_impact())

# --- Step 2: Train a classifier ---
df, _ = compas.convert_to_dataframe()
X = df.drop(columns=['two_year_recid'])
y = df['two_year_recid']

# Encode categorical features
for col in X.select_dtypes(include='object').columns:
    X[col] = LabelEncoder().fit_transform(X[col])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.3, random_state=42
)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# --- Step 3: Build BinaryLabelDatasets for fairness metrics ---
from aif360.datasets import BinaryLabelDataset

# AIF360 expects protected attribute in the dataset
X_test_df = X_test.copy()
X_test_df['two_year_recid'] = y_test.values
X_test_df['race'] = compas.convert_to_dataframe()[0].loc[X_test_df.index, 'race']

test_bld = BinaryLabelDataset(
    df=X_test_df,
    label_names=['two_year_recid'],
    protected_attribute_names=['race']
)

# Copy for predicted labels
pred_bld = test_bld.copy()
pred_bld.labels = y_pred.reshape(-1, 1)

# --- Step 4: Fairness metrics on classifier output ---
classified_metric = ClassificationMetric(
    test_bld, pred_bld,
    unprivileged_groups=unprivileged_groups,
    privileged_groups=privileged_groups
)

print("\n=== Classifier Fairness Metrics ===")
print("False Positive Rate Difference:", classified_metric.false_positive_rate_difference())
print("False Negative Rate Difference:", classified_metric.false_negative_rate_difference())
print("Statistical Parity Difference:", classified_metric.statistical_parity_difference())

# --- Step 5: Visualization ---
fpr_priv = classified_metric.false_positive_rate(privileged=True)
fpr_unpriv = classified_metric.false_positive_rate(privileged=False)

plt.figure(figsize=(6,4))
plt.bar(['Privileged (White)', 'Unprivileged (Non-White)'], [fpr_priv, fpr_unpriv])
plt.ylabel('False Positive Rate')
plt.title('False Positive Rate by Race')
plt.show()

# --- Step 6: Optional Reweighing ---
rw = Reweighing(unprivileged_groups=unprivileged_groups,
                privileged_groups=privileged_groups)
rw.fit(compas)
compas_transf = rw.transform(compas)
print("\nAfter reweighing, dataset weights adjusted to reduce bias.")
