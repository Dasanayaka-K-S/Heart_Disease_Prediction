import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# =========================
# Load Dataset
# =========================
df = pd.read_csv("heart.csv")

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Scale Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_scaled, y)

print("\n===================================")
print(" HEART DISEASE PREDICTION SYSTEM ")
print("===================================\n")

# =========================
# User Input
# =========================
age = int(input("Age: "))
sex = int(input("Sex (1=Male, 0=Female): "))
cp = int(input("Chest Pain Type (0-3): "))
trestbps = int(input("Resting Blood Pressure: "))
chol = int(input("Cholesterol: "))

# Default values for remaining features
input_data = pd.DataFrame(
    [[
        age,          # age
        sex,          # sex
        cp,           # cp
        trestbps,     # trestbps
        chol,         # chol
        0,            # fbs
        1,            # restecg
        150,          # thalach
        0,            # exang
        1.0,          # oldpeak
        1,            # slope
        0,            # ca
        2             # thal
    ]],
    columns=X.columns
)

# Scale Input
input_scaled = scaler.transform(input_data)

# Prediction
prediction = model.predict(input_scaled)
probability = model.predict_proba(input_scaled)

# =========================
# Display Input Summary
# =========================
print("\n========== PATIENT DATA ==========")
print(f"Age                : {age}")
print(f"Sex                : {sex}")
print(f"Chest Pain Type    : {cp}")
print(f"Blood Pressure     : {trestbps}")
print(f"Cholesterol        : {chol}")

# =========================
# Result
# =========================
print("\n========== RESULT ==========")

if prediction[0] == 1:
    print("Heart Disease Detected")
    print(f"Risk Probability : {probability[0][1]*100:.2f}%")
else:
    print("No Heart Disease Detected")
    print(f"Risk Probability : {probability[0][0]*100:.2f}%")

print("\n===================================")
print(" Prediction Completed Successfully ")
print("===================================\n")