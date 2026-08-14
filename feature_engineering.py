import pandas as pd
import numpy as np

input_file = "data/ecommerce_raw.csv"
output_file = "data/demand_features.parquet"

df = pd.read_csv(input_file)

# Convert timestamp
df["EVENT_TIMESTAMP"] = pd.to_datetime(
    df["EVENT_TIMESTAMP"],
    dayfirst=True
)
# Feature 1: Conversion Rate
df["Conversion_Rate"] = (
    df["PURCHASES_LAST_7_DAYS"] /
    df["PAGE_VIEWS"].replace(0, np.nan)
)

df["Conversion_Rate"] = (
    df["Conversion_Rate"]
    .fillna(0)
    .clip(0, 1)
)

# Feature 2: Cart Conversion Score
df["Cart_Conversion_Score"] = (
    df["CART_ADDS"] /
    df["PAGE_VIEWS"].replace(0, np.nan)
)

df["Cart_Conversion_Score"] = (
    df["Cart_Conversion_Score"]
    .fillna(0)
    .clip(0, 1)
)

# Feature 3: Marketing Effectiveness
df["Marketing_Effectiveness"] = (
    df["PURCHASES_LAST_7_DAYS"] /
    (df["AD_SPEND"] + 1)
)

# Feature 4: Demand Momentum
df["Demand_Momentum"] = (
    0.5 * df["PURCHASES_LAST_7_DAYS"]
    + 0.3 * df["CART_ADDS"]
    + 0.2 * df["PAGE_VIEWS"] / 10
)

# Feature 5: Inventory Pressure
df["Inventory_Pressure"] = (
    df["PURCHASES_LAST_7_DAYS"] /
    (df["INVENTORY_LEVEL"] + 1)
)

# Select Feast features
features = df[
    [
        "PRODUCT_ID",
        "EVENT_TIMESTAMP",
        "PRICE",
        "DISCOUNT_PERCENT",
        "INVENTORY_LEVEL",
        "PAGE_VIEWS",
        "CART_ADDS",
        "PURCHASES_LAST_7_DAYS",
        "AVG_RATING",
        "AD_SPEND",
        "SEASONALITY_SCORE",
        "Conversion_Rate",
        "Cart_Conversion_Score",
        "Marketing_Effectiveness",
        "Demand_Momentum",
        "Inventory_Pressure",
        "NEXT_WEEK_UNITS_SOLD"
    ]
].copy()

features.to_parquet(
    output_file,
    index=False
)

print("Feature engineering completed.")
print("Feature dataset:", output_file)
print("Records:", len(features))
print("Columns:", len(features.columns))
print(features.head())