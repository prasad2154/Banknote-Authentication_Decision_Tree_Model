# 🌳 Banknote Authentication Using Decision Tree

A machine learning classification project that uses a **Decision Tree Classifier** to determine whether a banknote belongs to one of two classes based on statistical features extracted from banknote images.

The project includes **data analysis, visualization, model training, performance evaluation, hyperparameter tuning, feature importance analysis, and a Streamlit web application for real-time prediction**.

---

## 📌 Project Overview

Banknote authentication is a binary classification problem where the objective is to classify banknotes into two classes based on measurements obtained from images of banknotes.

In this project, a **Decision Tree Classification algorithm** is implemented using Python and Scikit-learn.

The trained model analyzes four numerical features:

* **Variance**
* **Skewness**
* **Curtosis**
* **Entropy**

and predicts the corresponding **Class**.

The complete project follows a typical machine learning workflow:

```text
Dataset
   ↓
Data Cleaning
   ↓
Exploratory Data Analysis
   ↓
Feature & Target Selection
   ↓
Train-Test Split
   ↓
Decision Tree Model
   ↓
Model Training
   ↓
Prediction
   ↓
Performance Evaluation
   ↓
Hyperparameter Tuning
   ↓
Final Model
   ↓
Streamlit Deployment
```

---

## 🎯 Objective

The main objective of this project is to build an effective Decision Tree classification model capable of predicting banknote classes using statistical features.

The project also demonstrates how a machine learning model can be converted into an interactive web application using **Streamlit**.

---

## ✨ Key Features

### Machine Learning

* Decision Tree Classification
* Gini Impurity
* Entropy
* Train-Test Split
* Cross Validation
* Hyperparameter Tuning
* GridSearchCV
* Feature Importance
* Decision Tree Visualization

### Model Evaluation

The project evaluates the model using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report
* ROC-AUC Score
* ROC Curve
* 5-Fold Cross Validation

### Streamlit Application

The web application provides:

* 📊 Dashboard
* 🔍 Dataset Explorer
* 📈 Exploratory Data Analysis
* 🌳 Decision Tree Visualization
* 🌟 Feature Importance
* 📋 Model Evaluation
* 🔮 Single Banknote Prediction
* 📊 Prediction Probability
* ⚙️ Adjustable Decision Tree parameters

---

## 📂 Dataset

The dataset contains **1077 records and 5 columns**.

### Features

| Feature  | Description                                    |
| -------- | ---------------------------------------------- |
| Variance | Variance of the image wavelet-transformed data |
| Skewness | Skewness of the image wavelet-transformed data |
| Curtosis | Curtosis of the image wavelet-transformed data |
| Entropy  | Entropy of the image                           |
| Class    | Target variable                                |

The target variable is:

```text
Class
```

This is a **binary classification problem**.

---

## 🧠 Why Decision Tree?

A Decision Tree is a supervised machine learning algorithm used for both classification and regression.

For classification, the algorithm repeatedly divides the dataset into smaller groups based on feature conditions.

For example:

```text
Variance <= threshold?
       │
   ┌───┴───┐
  Yes      No
   │        │
Feature   Feature
Decision  Decision
```

The final leaf node represents the predicted class.

### Advantages

* Easy to understand
* Easy to visualize
* Does not require feature scaling
* Handles numerical features well
* Provides feature importance
* Useful for interpretable classification problems

### Disadvantages

* Can overfit easily
* Sensitive to small changes in data
* Deep trees can become complex
* May perform worse than ensemble methods on some datasets

---

# 🛠️ Technologies Used

| Technology   | Purpose                   |
| ------------ | ------------------------- |
| Python       | Programming language      |
| Pandas       | Data manipulation         |
| NumPy        | Numerical computation     |
| Matplotlib   | Data visualization        |
| Seaborn      | Statistical visualization |
| Scikit-learn | Machine learning          |
| Joblib       | Model serialization       |
| Streamlit    | Web application           |
| Git & GitHub | Version control           |

---

# 📁 Project Structure

```text
Banknote_Decision_Tree/
│
├── app.py
├── banknotes (1).csv
├── decision_tree_model.pkl
├── requirements.txt
└── README.md
```

### File Description

**`app.py`**

Main Streamlit application containing:

* Dataset loading
* Model training
* Evaluation
* Visualization
* Prediction interface

**`banknotes (1).csv`**

Dataset used for training and testing the Decision Tree model.

**`decision_tree_model.pkl`**

Serialized trained machine learning model.

**`requirements.txt`**

Contains the Python libraries required to run the project.

**`README.md`**

Project documentation.

---

# 🔬 Machine Learning Workflow

## 1. Import Libraries

The project uses Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
```

---

## 2. Load Dataset

```python
df = pd.read_csv("banknotes (1).csv")
```

The dataset is then inspected using:

```python
df.head()
df.shape
df.info()
df.describe()
```

---

## 3. Data Quality Check

Missing values are checked using:

```python
df.isnull().sum()
```

Duplicate records are checked using:

```python
df.duplicated().sum()
```

This helps ensure that the dataset is suitable for model training.

---

## 4. Exploratory Data Analysis

The project performs EDA to understand:

* Feature distributions
* Target class distribution
* Correlations
* Outliers
* Relationships between features and target

Example:

```python
sns.countplot(x="Class", data=df)
plt.show()
```

Correlation analysis:

```python
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True
)
plt.show()
```

---

# 🎯 Feature Selection

The independent variables are:

```python
X = df.drop("Class", axis=1)
```

The dependent variable is:

```python
y = df["Class"]
```

Therefore:

```text
X → Variance, Skewness, Curtosis, Entropy

y → Class
```

---

# ✂️ Train-Test Split

The dataset is divided into training and testing data.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

### Split

```text
80% → Training
20% → Testing
```

`stratify=y` is used to maintain a similar class distribution in both training and testing datasets.

---

# 🌳 Decision Tree Model

The initial model is created using:

```python
dt_model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)
```

The model is trained using:

```python
dt_model.fit(X_train, y_train)
```

Predictions are generated using:

```python
y_pred = dt_model.predict(X_test)
```

---

# 📊 Performance Metrics

The model is evaluated using several classification metrics.

## Accuracy

```python
accuracy_score(y_test, y_pred)
```

Accuracy measures the percentage of correctly classified observations.

---

## Precision

```python
precision_score(y_test, y_pred)
```

Precision answers:

> Out of all samples predicted as a particular positive class, how many were actually positive?

---

## Recall

```python
recall_score(y_test, y_pred)
```

Recall answers:

> Out of all actual positive samples, how many were correctly identified?

---

## F1 Score

```python
f1_score(y_test, y_pred)
```

F1 Score is the harmonic mean of precision and recall.

---

## Confusion Matrix

```python
confusion_matrix(y_test, y_pred)
```

The confusion matrix contains:

```text
                 Predicted
              0          1

Actual 0      TN         FP

Actual 1      FN         TP
```

It helps identify the types of classification errors made by the model.

---

## Classification Report

```python
classification_report(
    y_test,
    y_pred
)
```

This provides:

* Precision
* Recall
* F1 Score
* Support

for each class.

---

# 📈 ROC-AUC

The model also calculates the ROC-AUC score.

```python
y_prob = dt_model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(
    y_test,
    y_prob
)
```

ROC-AUC measures how well the model separates the two classes.

A value closer to **1.0** generally indicates better class separation.

---

# 🔄 Cross Validation

To obtain a more reliable estimate of model performance, 5-fold cross validation is used.

```python
cv_scores = cross_val_score(
    dt_model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)
```

The mean score is calculated using:

```python
cv_scores.mean()
```

This helps determine whether the model performs consistently across different subsets of the dataset.

---

# ⚙️ Hyperparameter Tuning

Decision Trees can easily overfit.

To improve the model, hyperparameter tuning is performed using `GridSearchCV`.

Parameters considered include:

```python
param_grid = {
    "criterion": [
        "gini",
        "entropy"
    ],

    "max_depth": [
        3,
        5,
        7,
        10,
        None
    ],

    "min_samples_split": [
        2,
        5,
        10
    ],

    "min_samples_leaf": [
        1,
        2,
        4
    ]
}
```

GridSearchCV evaluates different combinations and identifies the best configuration.

```python
grid_search = GridSearchCV(
    DecisionTreeClassifier(
        random_state=42
    ),
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
```

Best parameters:

```python
grid_search.best_params_
```

Best cross-validation score:

```python
grid_search.best_score_
```

---

# 🌟 Feature Importance

Decision Trees provide feature importance values.

```python
model.feature_importances_
```

These values indicate how useful each feature was for making the tree's decisions.

The project visualizes feature importance using a bar chart.

Example interpretation:

```text
Feature       Importance
------------------------
Variance        High
Skewness        Medium
Curtosis        High
Entropy         Low
```

The actual importance values depend on the trained model.

---

# 🌳 Decision Tree Visualization

The trained tree is visualized using:

```python
from sklearn.tree import plot_tree

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Class 0", "Class 1"],
    filled=True,
    rounded=True
)
```

This allows us to understand how the model makes decisions.

---

# 🔮 Prediction System

The Streamlit application allows users to enter:

```text
Variance
Skewness
Curtosis
Entropy
```

The application sends these values to the trained Decision Tree.

Example:

```python
input_data = pd.DataFrame({
    "Variance": [variance],
    "Skewness": [skewness],
    "Curtosis": [curtosis],
    "Entropy": [entropy]
})
```

Prediction:

```python
prediction = model.predict(input_data)
```

Probability:

```python
probability = model.predict_proba(input_data)
```

The application displays both the predicted class and model confidence.

---

# 🖥️ Streamlit Application

The application contains the following sections:

### 🏠 Dashboard

Displays:

* Total records
* Number of features
* Number of classes
* Missing values
* Dataset preview
* Project overview

### 🔍 Dataset Explorer

Allows users to inspect:

* Complete dataset
* Column information
* Data types
* Missing values
* Unique values
* Statistical summary
* Duplicate records

### 📊 EDA

Provides:

* Class distribution
* Feature distributions
* Correlation heatmap
* Feature vs Class analysis

### 🌳 Decision Tree

Displays:

* Tree depth
* Number of leaves
* Number of nodes
* Decision Tree visualization
* Feature importance
* Decision rules

### 📈 Model Evaluation

Displays:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC
* Confusion Matrix
* Classification Report
* ROC Curve
* Cross-validation results

### 🔮 Prediction

Allows users to enter new banknote measurements and receive a prediction.

---

# 🚀 Installation

## 1. Clone the Repository

```bash
git clone https://github.com/prasad2154/Banknote_Decision_Tree.git
```

Replace the repository URL with your actual GitHub repository URL if the repository name is different.

Navigate to the project directory:

```bash
cd Banknote_Decision_Tree
```

---

## 2. Create Virtual Environment

Windows:

```bash
py -m venv .venv
```

Activate:

```bash
.venv\Scripts\activate
```

---

## 3. Install Dependencies

```bash
py -m pip install -r requirements.txt
```

---

# ▶️ Run Streamlit Application

Run:

```bash
streamlit run app.py
```

The application will open in your browser.

Usually Streamlit provides a local address similar to:

```text
http://localhost:8501
```

---

# 📦 Requirements

The project requires:

```text
streamlit
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
```

You can install them using:

```bash
py -m pip install streamlit pandas numpy matplotlib seaborn scikit-learn joblib
```

---

# 💾 Saving the Model

The trained model can be saved using Joblib:

```python
joblib.dump(
    best_dt_model,
    "decision_tree_model.pkl"
)
```

Load it later using:

```python
model = joblib.load(
    "decision_tree_model.pkl"
)
```

---

# 📊 Expected Results

The exact performance depends on:

* Train-test split
* Random state
* Decision Tree parameters
* Hyperparameter tuning
* Dataset version

Therefore, the metrics should be generated directly by the application rather than hard-coded in the README.

The main metrics to report are:

| Metric           | Purpose                              |
| ---------------- | ------------------------------------ |
| Accuracy         | Overall correct predictions          |
| Precision        | Correct positive predictions         |
| Recall           | Detection of actual positives        |
| F1 Score         | Balance between precision and recall |
| ROC-AUC          | Class separation capability          |
| Cross Validation | Model consistency                    |

---

# ⚠️ Overfitting Consideration

Decision Trees are prone to overfitting, especially when the tree becomes very deep.

For example:

```python
DecisionTreeClassifier(
    max_depth=None
)
```

can create a very complex tree.

To control overfitting, parameters such as:

```python
max_depth
min_samples_split
min_samples_leaf
```

can be adjusted.

Hyperparameter tuning with `GridSearchCV` helps identify a better configuration.

---

# 🔐 Data Preprocessing

Unlike algorithms such as KNN, SVM, or Logistic Regression, Decision Trees generally **do not require feature scaling**.

Therefore, this project does not apply:

```text
StandardScaler
MinMaxScaler
Normalizer
```

The tree makes decisions using feature thresholds rather than calculating distances between observations.

---

# 💡 Key Learning Outcomes

Through this project, I learned how to:

* Perform exploratory data analysis
* Understand classification datasets
* Separate features and target variables
* Split data into training and testing sets
* Build a Decision Tree Classifier
* Understand Gini impurity and entropy
* Generate predictions
* Evaluate classification models
* Interpret confusion matrices
* Calculate precision, recall and F1 score
* Analyze ROC-AUC
* Perform cross validation
* Perform hyperparameter tuning
* Analyze feature importance
* Visualize Decision Trees
* Save trained ML models
* Build an interactive Streamlit application
* Integrate a machine learning model into a user interface

---

# 🎓 Interview Explanation

If asked to explain this project in an interview:

> **"I developed a Banknote Authentication classification project using a Decision Tree algorithm. I first performed data cleaning and exploratory data analysis, then separated the features and target and used an 80-20 stratified train-test split. I trained a Decision Tree classifier and evaluated it using accuracy, precision, recall, F1 score, confusion matrix and ROC-AUC. To improve the model and control overfitting, I used cross-validation and GridSearchCV for hyperparameter tuning. I also analyzed feature importance and visualized the decision tree. Finally, I integrated the trained model into a Streamlit application where users can enter banknote measurements and get real-time predictions."**

---

# 🔮 Future Improvements

Possible improvements include:

* Compare Decision Tree with Random Forest
* Compare Decision Tree with SVM
* Compare Decision Tree with KNN
* Compare multiple classification algorithms
* Add batch CSV prediction
* Add model comparison dashboard
* Add model explainability using SHAP
* Deploy the Streamlit application online
* Add automated model retraining
* Add experiment tracking
* Add Docker support
* Add CI/CD pipeline

---

# 📌 Conclusion

This project demonstrates an end-to-end machine learning workflow for banknote classification using a Decision Tree.

It combines:

```text
Python
   +
Data Analysis
   +
Machine Learning
   +
Model Evaluation
   +
Hyperparameter Tuning
   +
Streamlit
   +
GitHub
```

The project is designed to demonstrate practical understanding of **supervised machine learning, classification, model evaluation, hyperparameter optimization, and ML application development**.

---

## 👨‍💻 Author

**Prasad Savale**

Computer Science | Python | Machine Learning | AI/ML

GitHub: `prasad2154`

---

## ⭐ If You Find This Project Useful

If this project helped you understand Decision Tree classification, feel free to ⭐ the repository and explore the code.
"# Banknote-Authentication_Decision_Tree_Model" 
