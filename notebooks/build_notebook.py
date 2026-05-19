import nbformat as nbf
import os

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    cells = []
    
    # Title and Introduction
    cells.append(nbf.v4.new_markdown_cell("""# 📊 Customer Churn Analysis & Prediction

Welcome to this end-to-end Data Analysis and Machine Learning project! 

In this notebook, we analyze the **IBM Telco Customer Churn** dataset. The goal is to uncover business insights regarding why customers leave and to build predictive models that identify high-risk customers before they churn.

### 🎯 Objectives
1. **Data Cleaning**: Handle missing values and format data appropriately.
2. **Exploratory Data Analysis (EDA)**: Discover trends and business insights.
3. **Machine Learning**: Train models (Logistic Regression, Decision Tree, Random Forest) to predict churn.
4. **Business Recommendations**: Provide actionable insights based on the findings.
"""))

    # Imports
    cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('deep')
import warnings
warnings.filterwarnings('ignore')"""))

    # Load Data
    cells.append(nbf.v4.new_markdown_cell("""## 1. Data Loading"""))
    cells.append(nbf.v4.new_code_cell("""# Load the dataset
df = pd.read_csv('../dataset/Telco-Customer-Churn.csv')
df.head()"""))

    cells.append(nbf.v4.new_code_cell("""df.info()"""))

    # Data Cleaning
    cells.append(nbf.v4.new_markdown_cell("""## 2. Data Cleaning
We notice that `TotalCharges` is an object type when it should be numeric. Let's fix that and handle missing values."""))
    cells.append(nbf.v4.new_code_cell("""# Replace blank spaces with NaN
df['TotalCharges'] = df['TotalCharges'].replace(" ", np.nan)
df['TotalCharges'] = df['TotalCharges'].astype(float)

# Fill missing values with the median
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Drop customerID as it doesn't add value to the analysis
df.drop('customerID', axis=1, inplace=True)

# Check for null values again
df.isnull().sum().sum()"""))

    # EDA
    cells.append(nbf.v4.new_markdown_cell("""## 3. Exploratory Data Analysis (EDA)
Let's explore the data to extract business insights."""))

    cells.append(nbf.v4.new_code_cell("""# Overall Churn Percentage
plt.figure(figsize=(6, 6))
churn_counts = df['Churn'].value_counts()
plt.pie(churn_counts, labels=['Retained', 'Churned'], autopct='%1.1f%%', colors=['#4C72B0', '#C44E52'], startangle=90)
plt.title('Overall Customer Churn')
plt.show()"""))

    cells.append(nbf.v4.new_markdown_cell("""**Insight:** Over 26% of customers have churned. This is a significantly high churn rate that requires immediate attention."""))

    cells.append(nbf.v4.new_code_cell("""# Churn by Contract Type
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='Contract', hue='Churn')
plt.title('Churn by Contract Type')
plt.show()"""))

    cells.append(nbf.v4.new_markdown_cell("""**Insight:** Customers on Month-to-Month contracts have a drastically higher churn rate compared to those on 1-year or 2-year contracts."""))

    cells.append(nbf.v4.new_code_cell("""# Tenure Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack', bins=30)
plt.title('Customer Tenure Distribution')
plt.show()"""))

    cells.append(nbf.v4.new_markdown_cell("""**Insight:** Most churn occurs within the first few months. If a customer stays beyond the first year, they are much more likely to be retained."""))

    # Feature Engineering
    cells.append(nbf.v4.new_markdown_cell("""## 4. Feature Engineering & Preprocessing
We'll convert the target variable to binary (1/0) and One-Hot Encode the categorical variables for the Machine Learning models."""))
    cells.append(nbf.v4.new_code_cell("""# Map Target to 1/0
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# One-hot encode categorical features
df_encoded = pd.get_dummies(df, drop_first=True)

# Separate Features (X) and Target (y)
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# Train-Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)"""))

    # Modeling
    cells.append(nbf.v4.new_markdown_cell("""## 5. Machine Learning Models
We will train three models and compare their performance:
1. Logistic Regression (Baseline)
2. Decision Tree
3. Random Forest (Ensemble)"""))

    cells.append(nbf.v4.new_code_cell("""models = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=7)
}

results = []

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1
    })
    
results_df = pd.DataFrame(results)
results_df.sort_values(by='Accuracy', ascending=False)"""))

    # Feature Importance
    cells.append(nbf.v4.new_markdown_cell("""## 6. Feature Importance
Let's see which features the Random Forest model found most important for predicting churn."""))
    cells.append(nbf.v4.new_code_cell("""rf_model = models['Random Forest']
feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns)

plt.figure(figsize=(10, 6))
feature_importances.nlargest(10).sort_values().plot(kind='barh', color='#4C72B0')
plt.title('Top 10 Drivers of Customer Churn')
plt.xlabel('Importance Score')
plt.show()"""))

    # Business Recommendations
    cells.append(nbf.v4.new_markdown_cell("""## 7. Business Recommendations

Based on the data analysis and predictive modeling, we recommend the following actions to reduce customer churn:

1. **Incentivize Long-Term Contracts**: Month-to-month contracts are the biggest driver of churn. Offer discounts or premium features for customers who upgrade to 1-year or 2-year plans.
2. **Focus on the First 6 Months**: A large portion of churn happens early on. Implement a robust onboarding process and early-engagement campaigns to ensure customers see value immediately.
3. **Review Pricing Strategies**: High monthly charges are strongly correlated with churn. Consider offering tailored packages or loyalty discounts for high-value but at-risk customers.
4. **Proactive Intervention**: Use the Random Forest model to flag high-risk customers every month and have the retention team reach out with personalized offers before they cancel.

---
*Created for Data Analyst Portfolio.*"""))

    nb['cells'] = cells
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    notebook_path = os.path.join(base_dir, 'notebooks', 'customer_churn_analysis.ipynb')
    
    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print(f"Successfully generated {notebook_path}")

if __name__ == '__main__':
    create_notebook()
