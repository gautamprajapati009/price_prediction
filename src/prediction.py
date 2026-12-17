
import pandas as pd
import pickle

# Load trained model
with open("/home/gp/PycharmProjects/freight_rate/src/price_model.pkl", "rb") as f:
    model = pickle.load(f)

# Read input CSV
df = pd.read_csv("/home/gp/PycharmProjects/freight_rate/dataset/validation.csv")

# Required features (same as training)
features = [
    "weight",
    "market_index",
    "quote_signal",
    "distance"
]

# Convert input columns to numeric
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill missing values
for col in features:
    df[col] = df[col].fillna(df[col].median())

    # Predict prices
predictions = model.predict(df[features])

# output with  load_id and predicted price
output = pd.DataFrame({
    "load_id": df["load_id"],
    "predicted_price": predictions
})

# Save output CSV
output.to_csv("/home/gp/PycharmProjects/freight_rate/dataset/validation-predictions-template.csv", index=False)

print("Prediction completed!")
print(output.head())

