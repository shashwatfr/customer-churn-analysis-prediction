# 📊 Customer Churn Analysis & Prediction

<div align="center">
  <img src="outputs/churn_pie.png" alt="Customer Churn" width="400"/>
</div>

## 📖 Project Overview
Customer attrition (churn) is one of the most critical metrics for any subscription-based business. Retaining an existing customer is significantly cheaper than acquiring a new one.

In this project, I performed an end-to-end data analysis and machine learning pipeline to **predict customer churn** for a Telecommunications company. The goal is to uncover behavioral patterns of customers who leave and to build a predictive model that identifies high-risk customers, allowing the business to proactively intervene.

---

## 💾 Dataset Source
The dataset used in this project is the **IBM Telco Customer Churn** dataset.
- **Source:** [Kaggle / IBM Sample DataSets](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Description:** 7,043 rows and 21 columns containing customer demographics, account information (contract, payment method, monthly charges), and whether the customer churned or not.

---

## 🛠️ Tools & Libraries Used
- **Python 3.x**
- **Data Manipulation:** `pandas`, `numpy`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (Logistic Regression, Decision Tree, Random Forest)
- **Environment:** Jupyter Notebook

---

## 🚀 Project Workflow

1. **Data Cleaning & Preprocessing:**
   - Handled missing and blank values in `TotalCharges`.
   - Converted data types appropriately.
   - Dropped irrelevant columns (e.g., `customerID`).
   - Mapped the target variable `Churn` to binary (1 for Yes, 0 for No).
2. **Exploratory Data Analysis (EDA):**
   - Analyzed the distribution of churn across various demographics and services.
   - Visualized the impact of Contracts, Tenure, and Monthly Charges on churn rate.
3. **Feature Engineering:**
   - Applied One-Hot Encoding (`pd.get_dummies()`) to categorical variables.
   - Scaled numerical features using `StandardScaler`.
4. **Machine Learning Modeling:**
   - Split data into Training (80%) and Testing (20%) sets.
   - Trained three models: Logistic Regression, Decision Tree, and Random Forest.
5. **Model Evaluation:**
   - Evaluated models using Accuracy, Precision, Recall, and F1-Score.
   - Extracted feature importance to identify the key drivers of churn.

---

## 💡 Key Business Insights

Based on the EDA and Feature Importance extracted from the models, we found:

1. **Contract Type is the Biggest Driver:** Customers on **Month-to-Month** contracts churn at a drastically higher rate than those on 1-year or 2-year contracts.
2. **Tenure Matters:** The highest rate of churn occurs within the first **1 to 6 months**. If a customer stays beyond the first year, their likelihood of churning drops significantly.
3. **Price Sensitivity:** Higher **Monthly Charges** are strongly correlated with an increased probability of churn.
4. **Internet Service:** Customers with Fiber Optic internet have a surprisingly high churn rate, suggesting potential issues with service quality or pricing compared to competitors.

### 📈 Recommendations
- **Incentivize Annual Contracts:** Offer discounts or premium features to encourage month-to-month users to upgrade to 1-year or 2-year plans.
- **Improve Early Engagement:** Since most churn happens early on, implement a strong onboarding process and early-check-in campaigns.
- **Targeted Retention Campaigns:** Use the predictive model to flag high-risk customers and offer them tailored discounts or loyalty rewards before they cancel.

---

## 📊 Visualizations & Screenshots

### 1. Contract vs Churn
<img src="outputs/contract_vs_churn.png" alt="Contract vs Churn" width="600"/>

### 2. Tenure Distribution
<img src="outputs/tenure_histogram.png" alt="Tenure Histogram" width="600"/>

### 3. Feature Importance (Random Forest)
<img src="outputs/feature_importance.png" alt="Feature Importance" width="600"/>

---

## 🤖 Model Results

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **80.7%** | 65.8% | 56.7% | **60.9%** |
| **Random Forest** | 79.8% | **66.8%** | 47.3% | 55.4% |
| **Decision Tree** | 79.4% | 63.0% | 54.5% | 58.5% |

*Logistic Regression provided the best overall balance of Accuracy and F1 Score for this dataset.*

---

## ⚙️ How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/customer-churn-analysis.git
   cd customer-churn-analysis-prediction
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Analysis Script:**
   ```bash
   python src/churn_analysis.py
   ```
   *This will generate all plots in the `outputs/` folder and output the model metrics.*

4. **View the Jupyter Notebook:**
   ```bash
   jupyter notebook notebooks/customer_churn_analysis.ipynb
   ```

---
*If you liked this project, feel free to ⭐ the repository!*
