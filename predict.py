import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier()
model.fit(X_scaled, y)

print("Enter patient details:")

age = int(input("Age: "))
sex = int(input("Sex (1=Male,0=Female): "))
cp = int(input("Chest Pain Type: "))
trestbps = int(input("Blood Pressure: "))
chol = int(input("Cholesterol: "))

input_data = np.array([[age, sex, cp, trestbps, chol] + [0]*8])

input_scaled = scaler.transform(input_data)

prediction = model.predict(input_scaled)

if prediction[0] == 1:
    print("Heart Disease Detected")
else:
    print("No Heart Disease Detected") 