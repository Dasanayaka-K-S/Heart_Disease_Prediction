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


