import pandas as pd
import numpy as np  
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Load and clean data
data = pd.read_csv("C://Users//akjee//Documents//ML//Titanic-Dataset.csv")
print("Data Size:", data.shape)
data.dropna(inplace=True)
data.drop_duplicates(inplace=True)
print(data.head())

# Drop columns that don't help prediction
data = data.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], errors='ignore')

# One-hot encode categorical variables
data = pd.get_dummies(data, drop_first=True)

# Split features and target
X = data.drop(columns=['Survived'])  # Independent variables
y = data['Survived']   # Dependent variable

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)
print(f"X Train shape is :{X_train.shape}")
print(f"X Test shape is :{X_test.shape}")
print(f"Y Train shape is :{y_train.shape}")
print(f"Y Test shape is :{y_test.shape}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Hyperparameter tuning using RandomizedSearchCV
param_dist = {
    'n_neighbors': np.arange(1, 30),
    'weights': ['distance'],
    'metric': ['euclidean', 'manhattan', 'minkowski']
}

random_search = RandomizedSearchCV(
    KNeighborsClassifier(),
    param_distributions=param_dist,
    n_iter=100,  # Number of random combinations to try
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1,
    random_state=42
)
random_search.fit(X_train_scaled, y_train)

# Best parameters
print("Best Parameters:", random_search.best_params_)
best_knn = random_search.best_estimator_
print(best_knn)

# Predictions
y_pred = best_knn.predict(X_test_scaled)
print("Predictions:", y_pred)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_knn.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()

# Classification report and accuracy
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Model Accuracy:", random_search.score(X_test_scaled, y_test))

# Plot K values vs mean cross-validated accuracy
results = pd.DataFrame(random_search.cv_results_)
k_values = results['param_n_neighbors']
mean_scores = results['mean_test_score']

plt.figure(figsize=(10, 6))
plt.scatter(k_values, mean_scores, c='blue', label='Mean CV Accuracy', marker='o')
plt.plot(k_values, mean_scores, linestyle='--', alpha=0.5)
plt.title("K Values vs. Mean Cross-Validated Accuracy")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Mean CV Accuracy")
plt.xticks(np.arange(1, 30))
plt.grid(True)
plt.show()