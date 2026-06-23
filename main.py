import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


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


#                                     Confusion Matrix for Random Forest
y_pred_rf = rf.predict(X_test)

cm = confusion_matrix(y_test, y_pred_rf)

print("Confusion Matrix (Random Forest):")
print(cm)

#                                     Heatmap for Confusion Matrix
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


#                                     Feature Importance for Random Forest
importances = rf.feature_importances_
features = df.drop("target", axis=1).columns

plt.figure(figsize=(10,6))
plt.barh(features, importances)
plt.title("Feature Importance (Random Forest)")
plt.show()



#                                     Model Accuracy Comparison
models = ["Logistic Regression", "KNN", "Random Forest"]
accuracy = [
    accuracy_score(y_test, lr.predict(X_test)),
    accuracy_score(y_test, knn.predict(X_test)),
    accuracy_score(y_test, rf.predict(X_test))
]

plt.bar(models, accuracy)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()

#                                     Accuracy Scores
lr_acc = accuracy_score(y_test, lr.predict(X_test))*100
knn_acc = accuracy_score(y_test, knn.predict(X_test))*100
rf_acc = accuracy_score(y_test, rf.predict(X_test))*100

print(f"Logistic Regression: {lr_acc:.2f}%")
print(f"KNN: {knn_acc:.2f}%")
print(f"Random Forest: {rf_acc:.2f}%")


#                                     Performance Metrics
from sklearn.metrics import precision_score, recall_score, f1_score

models = {
    "Logistic Regression": lr,
    "KNN": knn,
    "Random Forest": rf
}

for name, model in models.items():
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n{name}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

#                                                        gridSearchCV
    from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [5, 10, None]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5
)

grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best Score:", grid.best_score_)