import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix


df = pd.read_csv("heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

lr = LogisticRegression()
knn = KNeighborsClassifier()
rf = RandomForestClassifier(random_state=42)

lr.fit(X_train, y_train)
knn.fit(X_train, y_train)
rf.fit(X_train, y_train)

print("Logistic Regression:", accuracy_score(y_test, lr.predict(X_test)))
print("KNN:", accuracy_score(y_test, knn.predict(X_test)))
print("Random Forest:", accuracy_score(y_test, rf.predict(X_test)))


y_pred_rf = rf.predict(X_test)

cm = confusion_matrix(y_test, y_pred_rf)

print("Confusion Matrix (Random Forest):")
print(cm)