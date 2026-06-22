# ❤️ Heart Disease Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on predicting the presence of heart disease using Machine Learning techniques. The objective is to analyze patient health data and classify whether a patient is likely to have heart disease.

The project includes data preprocessing, exploratory data analysis, feature engineering, model training, evaluation, comparison, and deployment using Python.

---

## 🎯 Objectives

- Predict heart disease using machine learning algorithms.
- Compare the performance of multiple classification models.
- Identify important health factors that contribute to heart disease.
- Develop a simple prediction system for user input.

---

## 📊 Dataset

The dataset used in this project is the Heart Disease Dataset obtained from Kaggle/UCI Machine Learning Repository.

### Dataset Features

| Feature | Description |
|----------|-------------|
| age | Age of the patient |
| sex | Gender |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Cholesterol level |
| fbs | Fasting blood sugar |
| restecg | Resting ECG results |
| thalach | Maximum heart rate achieved |
| exang | Exercise induced angina |
| oldpeak | ST depression |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels |
| thal | Thalassemia |
| target | Heart disease presence (0/1) |

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

---

## 🤖 Machine Learning Models

The following classification algorithms were implemented:

### 1. Logistic Regression
- Simple and efficient classification algorithm.
- Used as a baseline model.

### 2. K-Nearest Neighbors (KNN)
- Instance-based learning algorithm.
- Classifies based on nearest neighbors.

### 3. Random Forest
- Ensemble learning algorithm.
- Provides high accuracy and robustness.

---

## 📈 Project Workflow

1. Data Collection
2. Data Exploration (EDA)
3. Data Preprocessing
4. Feature Engineering
5. Model Training
6. Model Evaluation
7. Model Comparison
8. Deployment
9. Prediction

---

## 📊 Visualizations

The project includes:

- Age Distribution Graph
- Heart Disease Distribution Graph
- Correlation Heatmap
- Feature Importance Graph
- Confusion Matrix
- Accuracy Comparison Graph

---

## 📋 Evaluation Metrics

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## 🏆 Results

The models were evaluated and compared based on performance metrics.

| Model | Accuracy |
|---------|---------|
| Logistic Regression | 79% |
| KNN | 83% |
| Random Forest | 98% |

Random Forest achieved the highest accuracy and was selected as the final model.

---

## 🚀 How to Run the Project

### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Heart-Disease-Prediction.git
```

### 2. Open Project Folder

```bash
cd Heart-Disease-Prediction
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 4. Run Model Training

```bash
python main.py
```

### 5. Run Prediction System

```bash
python predict.py
```

---

## 📂 Project Structure

```text
Heart-Disease-Prediction/

│
├── heart.csv
├── main.py
├── predict.py
├── README.md
│
├── screenshots/
│   ├── age_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── prediction_output.png
│
└── report/
    └── Heart_Disease_Prediction_Report.pdf
```

---

## 📷 Sample Output

### Model Accuracy

- Logistic Regression: 79%
- KNN: 83%
- Random Forest: 98%

### Prediction Output

```text
===== Heart Disease Prediction System =====

Age: 55
Sex: 1
Chest Pain Type: 2
Blood Pressure: 140
Cholesterol: 250

Result:
Heart Disease Detected
```

---

## 👨‍💻 Team Members

- Student 1: [Your Name]
- Student 2: [Member Name]
- Student 3: [Member Name]

---

## 📚 References

- UCI Machine Learning Repository
- Kaggle Heart Disease Dataset
- Scikit-learn Documentation
- Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow

---

## 📄 License

This project was developed for academic and educational purposes only.

---

### ❤️ Heart Disease Prediction Using Machine Learning
Developed as part of the Machine Learning Coursework.
