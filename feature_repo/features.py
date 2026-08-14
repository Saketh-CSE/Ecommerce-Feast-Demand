from datetime import timedelta

from feast import Entity, FeatureView, Field
from feast.types import Float32, Int64
from feast.value_type import ValueType
from feast.infra.offline_stores.file_source import FileSource


# ---------------------------------------------------------
# Entity
# ---------------------------------------------------------

product = Entity(
    name="product_id",
    join_keys=["PRODUCT_ID"],
    value_type=ValueType.STRING,
    description="Unique product identifier"
)


# ---------------------------------------------------------
# Data Source
# ---------------------------------------------------------

product_demand_source = FileSource(
    path="../data/demand_features.parquet",
    timestamp_field="EVENT_TIMESTAMP"
)


# ---------------------------------------------------------
# Feature View
# ---------------------------------------------------------

product_demand_features = FeatureView(
    name="product_demand_features",

    entities=[product],

    ttl=timedelta(days=365),

    schema=[
        Field(
            name="PRICE",
            dtype=Float32
        ),

        Field(
            name="DISCOUNT_PERCENT",
            dtype=Float32
        ),

        Field(
            name="INVENTORY_LEVEL",
            dtype=Int64
        ),

        Field(
            name="PAGE_VIEWS",
            dtype=Int64
        ),

        Field(
            name="CART_ADDS",
            dtype=Int64
        ),

        Field(
            name="PURCHASES_LAST_7_DAYS",
            dtype=Int64
        ),

        Field(
            name="AVG_RATING",
            dtype=Float32
        ),

        Field(
            name="AD_SPEND",
            dtype=Float32
        ),

        Field(
            name="SEASONALITY_SCORE",
            dtype=Float32
        ),

        Field(
            name="Conversion_Rate",
            dtype=Float32
        ),

        Field(
            name="Cart_Conversion_Score",
            dtype=Float32
        ),

        Field(
            name="Marketing_Effectiveness",
            dtype=Float32
        ),

        Field(
            name="Demand_Momentum",
            dtype=Float32
        ),

        Field(
            name="Inventory_Pressure",
            dtype=Float32
        )
    ],

    source=product_demand_source,

    online=True,

    tags={
        "team": "demand_prediction",
        "project": "ecommerce"
    }
)