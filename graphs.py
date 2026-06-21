import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("heart.csv")

#                                  Age Distribution table
plt.hist(df["age"], bins=15)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")

plt.show()

#                                   Target Distribution table
sns.countplot(x="target", data=df)

plt.title("Heart Disease Distribution")
plt.xlabel("Target")
plt.ylabel("Count")

plt.show()


#                                      Correlation Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True)

plt.title("Correlation Heatmap")

plt.show()


#                                    Visualization (GRAPH)
# sns.heatmap(cm, annot=True, fmt="d") 
# plt.title("Random Forest Confusion Matrix")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.show()


#                                 Feature Importance Graph
# importances = rf.feature_importances_
# features = df.drop("target", axis=1).columns

# plt.figure(figsize=(10,6))
# plt.barh(features, importances)
# plt.title("Feature Importance (Random Forest)")
# plt.show()


#                                               Accuracy Comparison Graph
# models = ["Logistic Regression", "KNN", "Random Forest"]
# accuracy = [
#     accuracy_score(y_test, lr.predict(X_test)),
#     accuracy_score(y_test, knn.predict(X_test)),
#     accuracy_score(y_test, rf.predict(X_test))
# ]

# plt.bar(models, accuracy)
# plt.title("Model Accuracy Comparison")
# plt.ylabel("Accuracy")
# plt.show()