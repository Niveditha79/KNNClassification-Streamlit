import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/Churn_Modelling.csv")

# 2. Drop columns not useful for prediction
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

# 3. Categorical encoding (One-Hot Encoding)
# Geography: baseline France, dummy features for Germany and Spain
# Gender: baseline Female, dummy feature for Male
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

# Convert boolean dummy columns to integer (0/1)
for col in df.columns:
    if df[col].dtype == "bool":
        df[col] = df[col].astype(int)

# Separate features and target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Feature Scaling (Highly critical for distance-based models like KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Initialize and Train KNN Classifier
# n_neighbors=5 with distance weighting as standard setup
model = KNeighborsClassifier(n_neighbors=5, weights="distance")
model.fit(X_train_scaled, y_train)

# 6. Save model and scaler artifacts
pickle.dump(model, open("models/knn_model.pkl", "wb"))
pickle.dump(scaler, open("models/scaler.pkl", "wb"))

print("KNN Churn Model and Scaler exported successfully.")