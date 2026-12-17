import pandas as pd
df = pd.read_csv('/home/gp/PycharmProjects/freight_rate/dataset/train-test.csv')

# Convert columns into numeric format
features = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
    "freight_rate"
]

for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove records with missing target
df = df.dropna(subset=["freight_rate"])

# Fill missing input values with median
for col in features[:-1]:
    df[col] = df[col].fillna(df[col].median())

# Remove invalid geographical coordinates
df = df[
    df["pickup_lat"].between(-90, 90) &
    df["delivery_lat"].between(-90, 90) &
    df["pickup_lon"].between(-180, 180) &
    df["delivery_lon"].between(-180, 180)
]

