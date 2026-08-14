import joblib
import pandas as pd

from feast import FeatureStore


store = FeatureStore(
    repo_path="feature_repo"
)

product_id = "P0001"

online_features = store.get_online_features(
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
    ],
    entity_rows=[
        {
            "PRODUCT_ID": product_id
        }
    ]
).to_df()

print("\nOnline Features")
print("----------------")
print(online_features)

model = joblib.load(
    "demand_prediction_model.pkl"
)

feature_columns = [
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

X_online = online_features[
    feature_columns
]

prediction = model.predict(
    X_online
)

print("\nFinal Prediction")
print("----------------")
print(
    "Product:",
    product_id
)

print(
    "Predicted units sold next week:",
    round(float(prediction[0]), 2)
)