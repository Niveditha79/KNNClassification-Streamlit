import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# Load artifacts
model = pickle.load(open("models/knn_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# Load and preprocess dataset
df = pd.read_csv("data/Churn_Modelling.csv")
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

for col in df.columns:
    if df[col].dtype == "bool":
        df[col] = df[col].astype(int)

X = df.drop("Exited", axis=1)
y = df["Exited"]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale and predict
X_test_scaled = scaler.transform(X_test)
pred = model.predict(X_test_scaled)

# Metrics
print("Accuracy Score:", accuracy_score(y_test, pred))
print("\nClassification Report:\n", classification_report(y_test, pred))

# Plot Confusion Matrix
cm = confusion_matrix(y_test, pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Exited"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.show()