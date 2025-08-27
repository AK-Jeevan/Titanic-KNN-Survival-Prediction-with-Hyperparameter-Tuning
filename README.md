# Titanic KNN Survival Prediction with Hyperparameter Tuning

This project applies the **K-Nearest Neighbors (KNN)** algorithm to predict whether a passenger survived the Titanic disaster. The model is trained on the classic Titanic dataset and optimized using hyperparameter tuning.

## 📊 Dataset
The dataset includes features such as:
- `Pclass`: Ticket class  
- `Sex`: Gender  
- `Age`: Age of passenger  
- `SibSp`: Number of siblings/spouses aboard  
- `Parch`: Number of parents/children aboard  
- `Fare`: Ticket fare  
- `Embarked`: Port of embarkation  
- `Survived`: Target variable (0 = Did not survive, 1 = Survived)

## ⚙️ Model
- **Algorithm**: K-Nearest Neighbors (KNN)
- **Hyperparameter Tuning**: Random Search with cross-validation to find the best `k`
- **Library**: scikit-learn

## 📈 Evaluation Metrics
- Accuracy  
- Precision  
- Recall  
- F1-score  
- Confusion Matrix

## 🚀 How to Run

### Prerequisites

pip install pandas numpy scikit-learn matplotlib seaborn

Clone the repository:

git clone https://github.com/AK-Jeevan/Titanic-KNN-Survival-Prediction-with-Hyperparameter-Tuning.git
cd Titanic-KNN-Survival-Prediction-with-Hyperparameter-Tuning

Run the script:
python titanic_knn_classifier.py

📂 Files

Titanic-Dataset.csv: Dataset
titanic_knn_classifier.py: Model training and evaluation
README.md: Project overview

📌 Highlights

Classic dataset for binary classification
Hyperparameter tuning for optimal performance
Visualizations of confusion matrix and survival distribution

📜 License

This project is open-source under the MIT License.
