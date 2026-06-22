import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("heart.csv")

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Scale Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_scaled, y)

print("\n===== Heart Disease Prediction System =====\n")

# User Input
age = int(input("Age: "))
sex = int(input("Sex (1=Male, 0=Female): "))
cp = int(input("Chest Pain Type (0-3): "))
trestbps = int(input("Resting Blood Pressure: "))
chol = int(input("Cholesterol: "))

# Remaining features (default values)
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

print("\n===== RESULT =====\n")

if prediction[0] == 1:
    print("Heart Disease Detected")
else:
    print("No Heart Disease Detected")