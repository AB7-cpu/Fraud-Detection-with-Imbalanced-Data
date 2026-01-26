# Credit Card Fraud Detection with Imbalanced Data

This project implements a modular machine learning pipeline to detect fraudulent credit card transactions. It specifically addresses the challenge of extreme class imbalance using techniques like SMOTE and cost-sensitive learning (XGBoost).

## 📌 Project Overview

The goal is to build a robust fraud detection system that minimizes financial losses. Since fraud cases are rare (highly imbalanced dataset), standard accuracy is misleading. This project focuses on:
-   **Exploratory Data Analysis (EDA)** to understand feature distributions.
-   **Preprocessing** & Scaling (RobustScaler) to handle outliers.
-   **Baseline Models** (Logistic Regression, Random Forest) for performance benchmarking.
-   **Imbalance Handling** using **SMOTE** (Synthetic Minority Over-sampling Technique) and **XGBoost's `scale_pos_weight`**.
-   **Cost-Sensitive Evaluation** to optimize the decision threshold based on real-world financial impact (e.g., cost of false positives vs. false negatives).

## 📂 Project Structure

```
├── dataset/                # Contains the dataset (creditcard.csv)
├── models/                 # Saved models (e.g., xgboost_fraud_model.joblib)
├── notebooks/              # Jupyter notebooks for each step of the pipeline
│   ├── 01_eda.ipynb                # Data exploration and visualization
│   ├── 02_preprocessing.ipynb      # Scaling and splitting data
│   ├── 03_baseline_models.ipynb    # Training initial baseline models
│   ├── 04_imbalance_handling.ipynb # Comparing SMOTE vs. Class Weights
│   ├── 05_evaluation.ipynb         # Final model training and cost optimization
├── venv/                   # Python virtual environment
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## 📊 Dataset

The dataset contains credit card transactions made by European cardholders in September 2013.
-   **Features**: `V1` to `V28` (PCA substituted features), `Time`, `Amount`.
-   **Target**: `Class` (0 = Normal, 1 = Fraud).
-   **Imbalance**: Fraud transactions account for only **0.172%** of all transactions.

## 🚀 Installation & Usage

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Set up a virtual environment** (optional but recommended):
    ```bash
    python -m venv venv
    # Activate:
    # Windows: venv\Scripts\activate
    # Mac/Linux: source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Notebooks**:
    Launch Jupyter Notebook and execute the notebooks in order:
    ```bash
    jupyter notebook
    ```
    -   Start with `notebooks/01_eda.ipynb` to visualize the data.
    -   Proceed through the pipeline to `05_evaluation.ipynb` for the final results.

## 📈 Methodology & Results

### 1. Exploratory Data Analysis
-   Analyzed class imbalance.
-   Visualized transaction amounts and time distributions.
-   Checked correlations between PCA features.

### 2. Preprocessing
-   Used `RobustScaler` to scale `Amount` and `Time` features, reducing the impact of outliers.
-   Split data into training and testing sets with stratification.

### 3. Model Training
-   **Baselines**: Tested Logistic Regression and Random Forest.
-   **Advanced**: Trained **XGBoost** with `scale_pos_weight` to penalize missing fraud cases.

### 4. Cost Optimization
-   Instead of using the default 0.5 threshold, we calculated the **total business cost** for different thresholds.
-   **Assumption**: Investigation cost per False Positive = $10. False Negative cost = Transaction Amount.
-   **Result**: Optimized threshold minimizes total financial loss.

## 🛠 Dependencies

-   `pandas`
-   `numpy`
-   `scikit-learn`
-   `matplotlib`
-   `seaborn`
-   `xgboost`
-   `imbalanced-learn`
-   `joblib`
-   `jupyter`
