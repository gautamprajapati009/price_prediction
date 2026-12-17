import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

df = pd.read_csv('/home/gp/PycharmProjects/freight_rate/dataset/train-test.csv')


corr = df.corr(numeric_only=True)

plt.figure(figsize=(10, 7))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation")
plt.show()