import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load dataset (German Credit Data: 1000 samples, 20 features, binary target)
data = fetch_openml(name='credit-g', version=1, as_frame=True)
df = data.frame

# Target: 'class' (1 = good credit, 2 = bad credit; convert to 0/1 for binary classification)
df['class'] = df['class'].map({1: 0, 2: 1})  # 0 = good (low risk), 1 = bad (high risk)

# Features and target
X = df.drop('class', axis=1)
y = df['class']

# Preprocessing pipeline: Scale numerical features, encode categorical
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)  # Drop first to avoid multicollinearity
    ])

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Model: Logistic Regression (interpretable and effective for credit scoring)
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_processed, y_train)

# Predictions and probabilities
y_pred = model.predict(X_test_processed)
y_pred_proba = model.predict_proba(X_test_processed)[:, 1]

# Evaluation Metrics
print("=== Credit Scoring Model Results ===")
print("Accuracy:", model.score(X_test_processed, y_test))
print("AUC-ROC:", roc_auc_score(y_test, y_pred_proba))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Good Credit (Low Risk)', 'Bad Credit (High Risk)']))

# Cross-validation for robustness
cv_scores = cross_val_score(model, X_train_processed, y_train, cv=5, scoring='roc_auc')
print(f"Cross-Validation AUC-ROC (mean): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Good', 'Bad'], yticklabels=['Good', 'Bad'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y_test, y_pred_proba):.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()

# Feature Importance (coefficients from logistic regression)
feature_names = preprocessor.get_feature_names_out()
coefficients = model.coef_[0]
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': coefficients})
importance_df = importance_df.sort_values(by='Importance', ascending=False)
print("\nTop 10 Feature Importances:")
print(importance_df.head(10))