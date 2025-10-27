# Breast Cancer Diagnosis Classification using Decision Trees

## 📖 Project Overview
This project implements a **Decision Tree Classifier** to predict the diagnosis of breast cancer tumors as either **Malignant (M)** or **Benign (B)**. The model is trained on the widely-used [Breast Cancer Wisconsin (Diagnostic) Dataset](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)), which contains features computed from digitized images of fine needle aspirates (FNA) of breast masses.

The goal is to demonstrate a clear end-to-end machine learning pipeline, from data loading and preprocessing to model training, evaluation, and visualization.

## 🗂️ Dataset
- **Source:** `data.csv` (Breast Cancer Wisconsin Diagnostic Dataset)
- **Samples:** 569
- **Features:** 30 numerical features (like radius, texture, perimeter, area, smoothness, etc.)
- **Target Variable:** `diagnosis` (M = Malignant, B = Benign)
- **Key Characteristics:** The dataset includes features for mean, standard error, and "worst" values of these measurements.

## 🛠️ Tech Stack & Libraries
- **Language:** Python 3
- **Libraries:**
  - `pandas`, `numpy` (Data Manipulation)
  - `matplotlib`, `seaborn` (Data Visualization - *Note: Imported but not used in the current notebook*)
  - `scikit-learn` (Machine Learning: `DecisionTreeClassifier`, `train_test_split`, `confusion_matrix`, `LabelEncoder`)
  - `graphviz` (Decision Tree Visualization)

## 🚀 Workflow & Implementation
The project follows a standard ML pipeline:

1.  **Environment Setup:** Import necessary libraries and mount Google Drive to access the dataset.
2.  **Data Loading & Inspection:** Load the dataset and perform initial exploration using `.head()` and `.info()`.
3.  **Data Preprocessing:**
    - **Handling Missing Values:** Identified and dropped the entirely null column `'Unnamed: 32'`.
    - **Label Encoding:** Converted the categorical target variable `diagnosis` (M/B) into numerical values (1/0) using `LabelEncoder`.
4.  **Data Splitting:** Split the data into training (80%) and testing (20%) sets using `train_test_split`.
5.  **Model Training:** Instantiated and trained a `DecisionTreeClassifier` on the training data.
6.  **Model Evaluation:** Made predictions on the test set and evaluated performance using a **Confusion Matrix**.
7.  **Model Visualization:** Exported the trained decision tree to a `.dot` file and rendered it using Graphviz for interpretability.

## 📊 Model Performance
The initial model achieved the following results on the test set:

**Confusion Matrix:**
|                 | Predicted: Benign | Predicted: Malignant |
|-----------------|-------------------|-----------------------|
| **Actual: Benign**      | 67 (TN)           | 4 (FP)                |
| **Actual: Malignant** | 4 (FN)            | 39 (TP)               |

- **Accuracy:** `(67 + 39) / (67 + 4 + 4 + 39) = 106 / 114 ≈ 92.98%`

*Note: This is a baseline model. Performance can be improved with hyperparameter tuning and cross-validation.*

## 🌳 Visualizing the Decision Tree
The trained Decision Tree is visualized to understand the model's decision-making process. The image shows the hierarchical splitting of data based on the most informative features (like `concave points_mean` and `radius_worst`).

![Decision Tree Visualization](data.png) 
*(You will need to save the rendered tree as an image file like `data.png` and upload it to your repo for this link to work)*

## 🔮 Future Improvements & Suggestions
- **Hyperparameter Tuning:** Use `GridSearchCV` or `RandomizedSearchCV` to find the optimal `max_depth`, `min_samples_split`, and `criterion` for the Decision Tree to prevent overfitting.
- **Feature Importance:** Plot the feature importance scores from the Decision Tree to identify the most critical factors in diagnosis.
- **Alternative Models:** Compare the performance with other classifiers like `RandomForest`, `SVM`, or `Logistic Regression`.
- **Cross-Validation:** Implement K-Fold Cross-Validation for a more robust estimate of model performance.
- **Exploratory Data Analysis (EDA):** Use the imported `seaborn` and `matplotlib` to create visualizations (e.g., correlation heatmaps, pairplots) to better understand the data before modeling.
- **Class Imbalance Check:** Verify if the classes (Benign vs. Malignant) are balanced and apply techniques like SMOTE if necessary.
- **Pipeline:** Create a `sklearn.pipeline` to streamline preprocessing and modeling steps.
