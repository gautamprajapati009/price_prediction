
import pandas as pd
import pickle
df = pd.read_csv('/home/gp/PycharmProjects/freight_rate/dataset/train-test.csv')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# Convert columns into numeric format
features = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
    "posted_rate",
    "weight",
    "distance"

]

for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove records with missing target
df = df.dropna(subset=["posted_rate"])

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







# Select input&output

X = df[
    [
        "weight",
        "market_index",
        "quote_signal",
        "distance"

    ]
]


y = df["posted_rate"]



# Data splitting

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Train the model

model = LinearRegression()

model.fit(X_train, y_train)


with open("/home/gp/PycharmProjects/freight_rate/src/price_model.pkl", "wb") as f:
    pickle.dump(model, f)
# make prediction

y_pred = model.predict(X_test)


print("Actual prices:")
print(y_test.head())

print("Predicted prices:")
print(y_pred[:5])


# evaluate the model

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

