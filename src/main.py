import pandas as pd

df = pd.read_csv('/home/gp/PycharmProjects/freight_rate/dataset/train-test.csv')

# First five rows
print(df.head())

# Last five rows
print(df.tail())

# Dataset dimensions
print(df.shape)

# Column names
print(df.columns)

# Data types and non-null counts
print(df.info())

# Statistical summary
print(df.describe())
print(min(df["delivery_lat"]))
print(max(df["delivery_lat"]))

# Detect outliers

columns = ['weight', 'distance', 'market_index','quote_signal','posted_rate']

for col in columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(f"\nColumn: {col}")
    print("Outliers:", len(outliers))


print( "Duplicate:", df.duplicated().sum())



