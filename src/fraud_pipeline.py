import pandas as pd
import numpy as np

from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, recall_score

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/raw/creditcard.csv")

# ==========================================
# FRAUD DISTRIBUTION
# ==========================================

print("\n========== FRAUD DISTRIBUTION ==========\n")

print(df['Class'].value_counts())

fraud_percentage = (
    df['Class'].value_counts()[1]
    / len(df)
) * 100

print(f"\nFraud Percentage: {fraud_percentage:.4f}%")

# ==========================================
# FEATURE ENGINEERING
# ==========================================

print("\n========== FEATURE ENGINEERING ==========\n")

robust_scaler = RobustScaler()

# Scale Amount
df['scaled_amount'] = robust_scaler.fit_transform(
    df[['Amount']]
)

# Scale Time
df['scaled_time'] = robust_scaler.fit_transform(
    df[['Time']]
)

# Drop original columns
df.drop(['Amount', 'Time'], axis=1, inplace=True)

print("Scaling completed.")

# ==========================================
# SYNTHETIC REGION COLUMN
# ==========================================

regions = ['NA', 'EMEA', 'APAC', 'LATAM']

weights = [0.35, 0.30, 0.25, 0.10]

np.random.seed(42)

df['Region'] = np.random.choice(
    regions,
    size=len(df),
    p=weights
)

print("Region column created.")

# ==========================================
# PREPARE FEATURES
# ==========================================

# Remove target column temporarily
X = df.drop('Class', axis=1)

# Convert Region into numeric values
X = pd.get_dummies(
    X,
    columns=['Region'],
    drop_first=True
)

# ==========================================
# ISOLATION FOREST MODEL
# ==========================================

print("\n========== TRAINING ISOLATION FOREST ==========\n")

iso_forest = IsolationForest(
    n_estimators=200,
    contamination=0.002,
    random_state=42,
    n_jobs=-1
)

iso_forest.fit(X)

print("Model training completed.")

# ==========================================
# PREDICTIONS
# ==========================================

# Isolation Forest:
# -1 = anomaly
#  1 = normal

predictions = iso_forest.predict(X)

# Convert to readable format
df['anomaly_flag'] = np.where(
    predictions == -1,
    1,
    0
)

print("\nPredictions generated.")

# ==========================================
# TRANSACTION RISK SCORE
# ==========================================

print("\n========== GENERATING RISK SCORES ==========\n")

# Lower decision score = more anomalous
raw_scores = iso_forest.decision_function(X)

# Invert scores
anomaly_scores = -raw_scores

# Normalize to 0-100
risk_scores = (
    (anomaly_scores - anomaly_scores.min())
    /
    (anomaly_scores.max() - anomaly_scores.min())
) * 100

df['Transaction_Risk_Score'] = risk_scores.round(2)

print("Risk scores generated successfully.")

# ==========================================
# MODEL EVALUATION
# ==========================================

print("\n========== MODEL EVALUATION ==========\n")

y_true = df['Class']
y_pred = df['anomaly_flag']

# Confusion Matrix
tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred
).ravel()

# Fraud Detection Rate (Recall)
recall = recall_score(
    y_true,
    y_pred
)

# False Positive Rate
fpr = fp / (fp + tn)

print(f"True Positives  : {tp}")
print(f"False Positives : {fp}")
print(f"False Negatives : {fn}")
print(f"True Negatives  : {tn}")

print(f"\nFraud Detection Rate (Recall): {recall:.4f}")
print(f"False Positive Rate (FPR): {fpr:.4f}")

# ==========================================
# FINAL DATA PREVIEW
# ==========================================

print("\n========== FINAL DATA PREVIEW ==========\n")

print(df.head())

print("\n========== RISK SCORE SUMMARY ==========\n")

print(df['Transaction_Risk_Score'].describe())

# ==========================================
# EXPORT FINAL ANALYTICS DATASET
# ==========================================

output_path = "data/processed/final_fraud_analytics_data.csv"

df.to_csv(output_path, index=False)

print(f"\nDataset exported successfully to:\n{output_path}")

# ==========================================
# PUSH DATA TO MYSQL
# ==========================================

from sqlalchemy import create_engine

# MySQL credentials
username = "root"
password = "root12345"
host = "localhost"
database = "fraud_analytics"

# Create SQLAlchemy engine
engine = create_engine(
    f"mysql+pymysql://{username}:{password}@{host}/{database}"
)

# Push dataframe to MySQL

df_mysql = df.copy()

df_mysql.to_sql(
    name='fact_transactions',
    con=engine,
    if_exists='append',
    index=False
)

print("\nData pushed successfully to MySQL.")