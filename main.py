import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Generate synthetic wine quality data
np.random.seed(42)
n_samples = 150
data = {
    'fixed_acidity': np.random.uniform(4, 16, n_samples),
    'volatile_acidity': np.random.uniform(0.1, 1.6, n_samples),
    'citric_acid': np.random.uniform(0, 1, n_samples),
    'residual_sugar': np.random.uniform(1, 16, n_samples),
    'chlorides': np.random.uniform(0.01, 0.6, n_samples),
    'free_sulfur_dioxide': np.random.uniform(1, 72, n_samples),
    'total_sulfur_dioxide': np.random.uniform(6, 290, n_samples),
    'density': np.random.uniform(0.98, 1.01, n_samples),
    'pH': np.random.uniform(2.7, 4, n_samples),
    'sulphates': np.random.uniform(0.3, 1.1, n_samples),
    'alcohol': np.random.uniform(8.4, 14, n_samples),
    'quality': np.random.randint(3, 9, n_samples) # Wine quality scale (3-8)
}

wine_df = pd.DataFrame(data)

# Data Exploration (optional, but good practice)
# print(wine_df.head())
# print(wine_df.describe())

# Prepare the data
X = wine_df.drop('quality', axis=1)
y = wine_df['quality']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# Feature Importance (optional)
importances = model.feature_importances_
feature_names = X.columns
indices = np.argsort(importances)

plt.figure(figsize=(10, 6))
plt.title('Feature Importances')
plt.barh(range(len(indices)), importances[indices], color='b', align='center')
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.xlabel('Relative Importance')
plt.show()