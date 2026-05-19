import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Configure plot styling for a professional portfolio look
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('deep')

def main():
    # 1. Setup paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, 'dataset', 'Telco-Customer-Churn.csv')
    outputs_dir = os.path.join(base_dir, 'outputs')
    os.makedirs(outputs_dir, exist_ok=True)
    
    # 2. Load Dataset
    print("Loading dataset...")
    df = pd.read_csv(dataset_path)
    
    # 3. Data Cleaning
    print("Cleaning data...")
    # Replace empty spaces with NaN in TotalCharges
    df['TotalCharges'] = df['TotalCharges'].replace(" ", np.nan)
    df['TotalCharges'] = df['TotalCharges'].astype(float)
    # Fill NaN values with median
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    
    # Drop customerID as it's not useful for prediction
    df.drop('customerID', axis=1, inplace=True)
    
    # Convert Target variable 'Churn' to binary
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # 4. Exploratory Data Analysis (EDA)
    print("Generating EDA visualizations...")
    
    # A. Churn Count Plot
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Churn')
    plt.title('Customer Churn Distribution')
    plt.xticks([0, 1], ['No Churn', 'Churn'])
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'churn_count.png'), dpi=300)
    plt.close()
    
    # B. Churn Pie Chart
    plt.figure(figsize=(6, 6))
    churn_counts = df['Churn'].value_counts()
    plt.pie(churn_counts, labels=['No Churn', 'Churn'], autopct='%1.1f%%', colors=['#4C72B0', '#C44E52'], startangle=90)
    plt.title('Overall Churn Percentage')
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'churn_pie.png'), dpi=300)
    plt.close()
    
    # C. Contract vs Churn
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='Contract', hue='Churn')
    plt.title('Churn by Contract Type')
    plt.legend(title='Churn', labels=['No', 'Yes'])
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'contract_vs_churn.png'), dpi=300)
    plt.close()
    
    # D. Tenure Histogram
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='tenure', hue='Churn', multiple='stack', bins=30)
    plt.title('Tenure Distribution by Churn')
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'tenure_histogram.png'), dpi=300)
    plt.close()
    
    # E. Monthly Charges Boxplot
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x='Churn', y='MonthlyCharges')
    plt.title('Monthly Charges Distribution by Churn')
    plt.xticks([0, 1], ['No', 'Yes'])
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'monthly_charges_boxplot.png'), dpi=300)
    plt.close()
    
    # F. Correlation Heatmap
    # First, encode categorical variables to numeric for correlation
    df_encoded = pd.get_dummies(df, drop_first=True)
    plt.figure(figsize=(12, 10))
    corr = df_encoded.corr()
    # Mask to show only correlation with Churn for simplicity, or overall if we filter top correlations
    top_corr_features = corr.index[abs(corr["Churn"]) > 0.1]
    sns.heatmap(df_encoded[top_corr_features].corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title('Correlation Heatmap (Highly Correlated Features)')
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'correlation_heatmap.png'), dpi=300)
    plt.close()
    
    # 5. Data Preprocessing for Modeling
    print("Preparing data for modeling...")
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 6. Model Building & Evaluation
    print("Training models...")
    models = {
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
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(os.path.join(outputs_dir, f'cm_{name.replace(" ", "_").lower()}.png'), dpi=300)
        plt.close()
        
    results_df = pd.DataFrame(results)
    print("\n--- Model Evaluation Results ---")
    print(results_df.to_string(index=False))
    
    # Save results to csv
    results_df.to_csv(os.path.join(outputs_dir, 'model_results.csv'), index=False)
    
    # 7. Feature Importance (Random Forest)
    print("Generating Feature Importance Chart...")
    rf_model = models['Random Forest']
    feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns)
    
    plt.figure(figsize=(10, 6))
    feature_importances.nlargest(10).sort_values().plot(kind='barh', color='#4C72B0')
    plt.title('Top 10 Feature Importances (Random Forest)')
    plt.xlabel('Importance Score')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'feature_importance.png'), dpi=300)
    plt.close()
    
    print("\nAll tasks completed successfully. Outputs saved in /outputs folder.")

if __name__ == "__main__":
    main()
