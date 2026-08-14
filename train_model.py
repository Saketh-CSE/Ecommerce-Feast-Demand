import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from feast import FeatureStore


# =========================================================
# 1. Initialize Feast Feature Store
# =========================================================

store = FeatureStore(
    repo_path="feature_repo"
)


# =========================================================
# 2. Load Entity Data
# =========================================================

entity_df = pd.read_parquet(
    "data/demand_features.parquet"
)

# Make sure timestamp is UTC-aware
entity_df["EVENT_TIMESTAMP"] = pd.to_datetime(
    entity_df["EVENT_TIMESTAMP"],
    utc=True
)

# Make sure PRODUCT_ID is string
entity_df["PRODUCT_ID"] = entity_df["PRODUCT_ID"].astype(str)

entity_df = entity_df[
    [
        "PRODUCT_ID",
        "EVENT_TIMESTAMP"
    ]
]


# =========================================================
# 3. Retrieve Historical Features from Feast
# =========================================================

training_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "product_demand_features:PRICE",
        "product_demand_features:DISCOUNT_PERCENT",
        "product_demand_features:INVENTORY_LEVEL",
        "product_demand_features:PAGE_VIEWS",
        "product_demand_features:CART_ADDS",
        "product_demand_features:PURCHASES_LAST_7_DAYS",
        "product_demand_features:AVG_RATING",
        "product_demand_features:AD_SPEND",
        "product_demand_features:SEASONALITY_SCORE",
        "product_demand_features:Conversion_Rate",
        "product_demand_features:Cart_Conversion_Score",
        "product_demand_features:Marketing_Effectiveness",
        "product_demand_features:Demand_Momentum",
        "product_demand_features:Inventory_Pressure"
    ]
).to_df()


print("\nHistorical Feature Dataset:")
print(training_df.head())
print("\nShape:", training_df.shape)


# =========================================================
# 4. Load Target Data
# =========================================================

target_df = pd.read_parquet(
    "data/demand_features.parquet"
)

# Convert target timestamp to UTC-aware datetime
target_df["EVENT_TIMESTAMP"] = pd.to_datetime(
    target_df["EVENT_TIMESTAMP"],
    utc=True
)

# Make PRODUCT_ID string
target_df["PRODUCT_ID"] = target_df["PRODUCT_ID"].astype(str)


# =========================================================
# 5. Make Feast Timestamp UTC-aware
# =========================================================

training_df["EVENT_TIMESTAMP"] = pd.to_datetime(
    training_df["EVENT_TIMESTAMP"],
    utc=True
)

training_df["PRODUCT_ID"] = training_df["PRODUCT_ID"].astype(str)


# =========================================================
# 6. Merge Features with Target
# =========================================================

training_df = training_df.merge(
    target_df[
        [
            "PRODUCT_ID",
            "EVENT_TIMESTAMP",
            "NEXT_WEEK_UNITS_SOLD"
        ]
    ],
    on=[
        "PRODUCT_ID",
        "EVENT_TIMESTAMP"
    ],
    how="inner"
)


print("\nMerged Training Dataset:")
print(training_df.head())
print("\nMerged Shape:", training_df.shape)


# =========================================================
# 7. Check Target
# =========================================================

if "NEXT_WEEK_UNITS_SOLD" not in training_df.columns:
    raise ValueError(
        "NEXT_WEEK_UNITS_SOLD column was not found in the training dataset."
    )


# Remove rows with missing target
training_df = training_df.dropna(
    subset=["NEXT_WEEK_UNITS_SOLD"]
)


# =========================================================
# 8. Define Features
# =========================================================

features = [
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
    "Inventory_Pressure"
]


# =========================================================
# 9. Prepare X and y
# =========================================================

X = training_df[features]

y = training_df["NEXT_WEEK_UNITS_SOLD"]


print("\nTraining Features:", X.shape)
print("Target:", y.shape)


# =========================================================
# 10. Train-Test Split
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# =========================================================
# 11. Create Random Forest Model
# =========================================================

model = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)


# =========================================================
# 12. Train Model
# =========================================================

print("\nTraining Random Forest model...")

model.fit(
    X_train,
    y_train
)


print("Training completed.")


# =========================================================
# 13. Make Predictions
# =========================================================

predictions = model.predict(
    X_test
)


# =========================================================
# 14. Evaluate Model
# =========================================================

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)


print("\nModel Performance")
print("-----------------")
print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("R2 Score:", round(r2, 4))


# =========================================================
# 15. Save Model
# =========================================================

model_path = "demand_prediction_model.pkl"

joblib.dump(
    model,
    model_path
)


print("\nModel saved successfully:")
print(model_path)