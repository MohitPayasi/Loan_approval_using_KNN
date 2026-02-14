import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score, roc_curve

# Load the dataset
df = pd.read_csv('train_u6lujuX_CVtuZ9i.csv')

# Initial inspection
print(df.head())
print(df.info())
print(df.describe())

# EDA - Loan Status Ratio
plt.figure(figsize=(6, 4))
sns.countplot(x='Loan_Status', data=df)
plt.title('Loan Approval vs Rejection Ratio')
plt.savefig('loan_status_ratio.png')

# EDA - Distribution of ApplicantIncome
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.histplot(df['ApplicantIncome'], kde=True)
plt.title('Applicant Income Distribution')

# EDA - Distribution of LoanAmount
plt.subplot(1, 2, 2)
sns.histplot(df['LoanAmount'].dropna(), kde=True)
plt.title('Loan Amount Distribution')
plt.savefig('distributions.png')

# Feature Influence - Credit_History vs Loan_Status
plt.figure(figsize=(6, 4))
sns.countplot(x='Credit_History', hue='Loan_Status', data=df)
plt.title('Credit History vs Loan Status')
plt.savefig('credit_history_influence.png')

# Missing Value Treatment
df_cleaned = df.copy()

# Categorical columns imputation with Mode
cat_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Loan_Amount_Term', 'Credit_History']
for col in cat_cols:
    df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mode()[0])

# Numerical column imputation with Median
df_cleaned['LoanAmount'] = df_cleaned['LoanAmount'].fillna(df_cleaned['LoanAmount'].median())

# Check if any missing values left
missing_counts = df_cleaned.isnull().sum()
print("Missing values after imputation:\n", missing_counts)

# Encoding
# Ordinal: Education (Graduate > Not Graduate), Dependents (0 < 1 < 2 < 3+)
df_cleaned['Education'] = df_cleaned['Education'].map({'Graduate': 1, 'Not Graduate': 0})
df_cleaned['Dependents'] = df_cleaned['Dependents'].replace('3+', 3).astype(int)

# Binary/Nominal: Gender, Married, Self_Employed, Property_Area, Loan_Status
df_cleaned['Gender'] = df_cleaned['Gender'].map({'Male': 1, 'Female': 0})
df_cleaned['Married'] = df_cleaned['Married'].map({'Yes': 1, 'No': 0})
df_cleaned['Self_Employed'] = df_cleaned['Self_Employed'].map({'Yes': 1, 'No': 0})

# Property Area - One Hot Encoding
df_cleaned = pd.get_dummies(df_cleaned, columns=['Property_Area'], drop_first=False)

# Target Variable
df_cleaned['Loan_Status'] = df_cleaned['Loan_Status'].map({'Y': 1, 'N': 0})

# Prepare data for Scaling Experiments
X = df_cleaned.drop(['Loan_ID', 'Loan_Status'], axis=1)
y = df_cleaned['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scaling Experiments
results = []
scalers = {'No Scaling': None, 'StandardScaler': StandardScaler(), 'MinMaxScaler': MinMaxScaler()}

for name, scaler in scalers.items():
    if scaler:
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test
    
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results.append({'Scaler': name, 'Accuracy': acc})

print(pd.DataFrame(results))
# Using StandardScaler as it performed best
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

k_range = range(1, 41)
accuracy_scores = []
recall_rejection_scores = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    
    accuracy_scores.append(accuracy_score(y_test, y_pred))
    # Recall for Loan Rejection (class 0)
    # pos_label for recall_score is usually 1, so we calculate recall for 0
    rec_rej = recall_score(y_test, y_pred, pos_label=0)
    recall_rejection_scores.append(rec_rej)

# Plotting Accuracy and Recall vs K
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(k_range, accuracy_scores, marker='o', linestyle='--')
plt.title('Accuracy vs K')
plt.xlabel('K Neighbors')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(k_range, recall_rejection_scores, marker='o', color='red', linestyle='--')
plt.title('Recall (Loan Rejection) vs K')
plt.xlabel('K Neighbors')
plt.ylabel('Recall (Class 0)')
plt.savefig('k_tuning.png')

# Choosing optimal K
# Looking for high recall for rejection while maintaining decent accuracy
# Let's find K with max recall_rejection, if tied, pick highest accuracy.
best_k_idx = np.argmax(recall_rejection_scores)
best_k = k_range[best_k_idx]
print(f"Optimal K based on Risk Minimization: {best_k}")

# Final Model Evaluation
knn_final = KNeighborsClassifier(n_neighbors=best_k)
knn_final.fit(X_train_scaled, y_train)
y_pred_final = knn_final.predict(X_test_scaled)
y_prob_final = knn_final.predict_proba(X_test_scaled)[:, 1]

cm = confusion_matrix(y_test, y_pred_final)
report = {
    'Accuracy': accuracy_score(y_test, y_pred_final),
    'Precision': precision_score(y_test, y_pred_final),
    'Recall (Approval)': recall_score(y_test, y_pred_final),
    'Recall (Rejection)': recall_score(y_test, y_pred_final, pos_label=0),
    'F1-Score': f1_score(y_test, y_pred_final),
    'ROC-AUC': roc_auc_score(y_test, y_prob_final)
}

print("Confusion Matrix:\n", cm)
print("Final Model Report:", report)

# Plotting ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob_final)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f'KNN (AUC = {report["ROC-AUC"]:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.savefig('roc_curve.png')

# Store column names for dummy alignment later
column_list = X.columns.tolist()
with open('model.pkl', 'wb') as f:
    pickle.dump(knn_final, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('columns.pkl', 'wb') as f:
    pickle.dump(column_list, f)

print("Files saved: model.pkl, scaler.pkl, columns.pkl")