# E-Commerce Product Demand Prediction Feature Store Using Feast

## Student Details

* Name: BHIMAVARAPU SAKETHA RAM
* Register Number: 231FA04543
* Section: Sec-09

---

## Problem Statement

The e-commerce demand prediction problem focuses on estimating the number of units of a product that are likely to be sold in the following week based on historical product information, customer activity, marketing expenditure, pricing, discounts, and inventory conditions.

This project converts an e-commerce product demand dataset into a Feast-based feature store. Feature engineering is performed on the original dataset, and the engineered features are stored as Parquet offline data. Feast is then used for historical feature retrieval, online feature retrieval, and integration with a machine-learning model.

A Random Forest Regressor is used to predict the number of units expected to be sold during the following week.

---

## Dataset

### Dataset Size

* Number of records: 5000
* Number of original columns: 14

### Original Dataset Columns

1. PRODUCT_ID
2. PRODUCT_CATEGORY
3. PRICE
4. DISCOUNT_PERCENT
5. INVENTORY_LEVEL
6. PAGE_VIEWS
7. CART_ADDS
8. PURCHASES_LAST_7_DAYS
9. AVG_RATING
10. REVIEW_COUNT
11. AD_SPEND
12. SEASONALITY_SCORE
13. EVENT_TIMESTAMP
14. NEXT_WEEK_UNITS_SOLD

### Target

The machine-learning target is:

* NEXT_WEEK_UNITS_SOLD

This represents the number of product units expected to be sold during the following week.

### Dataset Creation

The dataset was created as a synthetic e-commerce demand prediction dataset containing product information, customer browsing activity, cart activity, recent purchases, product ratings, advertising expenditure, seasonal demand, inventory information, and future product sales.

The synthetic dataset contains realistic relationships between customer activity and future demand, along with random noise to make the prediction problem more realistic.

---

## Feature Engineering

The following engineered features were created.

### 1. Conversion Rate

Conversion Rate measures the proportion of product page views that resulted in purchases.

Formula:

```text
Conversion Rate =
Purchases Last 7 Days / Page Views
```

The value is limited to a reasonable range and zero values are handled to avoid division errors.

### 2. Cart Conversion Score

This feature measures the proportion of page visitors who added the product to their cart.

Formula:

```text
Cart Conversion Score =
Cart Adds / Page Views
```

### 3. Marketing Effectiveness

This feature measures the relationship between recent purchases and advertising expenditure.

Formula:

```text
Marketing Effectiveness =
Purchases Last 7 Days / (Ad Spend + 1)
```

Adding 1 prevents division by zero when advertising expenditure is zero.

### 4. Demand Momentum

Demand Momentum combines recent purchases, cart additions, and page views to represent the current demand trend of a product.

Formula:

```text
Demand Momentum =
0.5 × Purchases Last 7 Days
+ 0.3 × Cart Adds
+ 0.2 × Page Views / 10
```

### 5. Inventory Pressure

Inventory Pressure represents the relationship between recent product purchases and available inventory.

Formula:

```text
Inventory Pressure =
Purchases Last 7 Days / (Inventory Level + 1)
```

---

## Feast Features

The FeatureView contains:

| Feature                 | Meaning                                             |
| ----------------------- | --------------------------------------------------- |
| PRICE                   | Current product price                               |
| DISCOUNT_PERCENT        | Discount applied to the product                     |
| INVENTORY_LEVEL         | Current product inventory                           |
| PAGE_VIEWS              | Number of product page views                        |
| CART_ADDS               | Number of users who added the product to cart       |
| PURCHASES_LAST_7_DAYS   | Recent product purchases                            |
| AVG_RATING              | Average customer rating                             |
| AD_SPEND                | Advertising expenditure                             |
| SEASONALITY_SCORE       | Seasonal demand score                               |
| Conversion_Rate         | Ratio of purchases to page views                    |
| Cart_Conversion_Score   | Ratio of cart additions to page views               |
| Marketing_Effectiveness | Effectiveness of advertising expenditure            |
| Demand_Momentum         | Combined recent demand activity                     |
| Inventory_Pressure      | Relationship between demand and available inventory |

The target `NEXT_WEEK_UNITS_SOLD` is used for machine-learning training and is not stored as an input Feast feature.

---

## Feast Entity

The Feast entity is:

* Entity: Product
* Entity key: PRODUCT_ID

`PRODUCT_ID` uniquely identifies a product and is therefore used as the entity join key.

---

## Feast Architecture

Original Dataset

↓

Feature Engineering

↓

Parquet Offline Data

↓

Feast Data Source

↓

Feast Entity

↓

Feast FeatureView

↓

Historical Feature Retrieval

↓

Model Training

↓

Materialization

↓

SQLite Online Store

↓

Online Feature Retrieval

↓

Demand Prediction

---

## Feast Implementation

### Entity

The `product` entity uses `PRODUCT_ID` as the join key.

### Data Source

The engineered features are stored in:

```text
data/demand_features.parquet
```

### FeatureView

The FeatureView is:

```text
product_demand_features
```

### Registration

The Feast repository was registered using:

```text
feast apply
```

The command registers the entity, data source, and FeatureView defined in the Feast repository.

### Historical Retrieval

Historical features were retrieved using:

```text
get_historical_features()
```

The retrieved historical features were used as input for training the machine-learning model.

### Model

A Random Forest Regressor was trained using the historical features retrieved through Feast.

The model predicts:

```text
NEXT_WEEK_UNITS_SOLD
```

The trained model was saved as:

```text
demand_prediction_model.pkl
```

### Materialization

The Feast features were materialized into a SQLite online store using:

```text
feast materialize-incremental
```

This makes the latest feature values available for online inference.

### Online Retrieval

Features were retrieved from the SQLite online store using:

```text
get_online_features()
```

The online features were then supplied to the trained Random Forest model for prediction.

---

## Results

### Historical Feature Output

Historical feature retrieval successfully produced the product-level feature dataset containing:

* PRODUCT_ID
* event_timestamp
* PRICE
* DISCOUNT_PERCENT
* INVENTORY_LEVEL
* PAGE_VIEWS
* CART_ADDS
* PURCHASES_LAST_7_DAYS
* AVG_RATING
* AD_SPEND
* SEASONALITY_SCORE
* Conversion_Rate
* Cart_Conversion_Score
* Marketing_Effectiveness
* Demand_Momentum
* Inventory_Pressure

The historical feature dataset contains 5,000 records.

### Model Performance

Model:

**Random Forest Regressor**

The model was successfully trained using historical features retrieved through Feast.

Model evaluation was performed using:

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* R² Score

### Online Feature Output

The trained Feast feature store was materialized into a SQLite online store.

Online feature retrieval was successfully performed for an individual product using:

```text
PRODUCT_ID = P0001
```

The online retrieval returned 15 feature values for the selected product.

Example retrieved values included:

```text
PRODUCT_ID: P0001
PAGE_VIEWS: 3217
Conversion_Rate: 0.02922
CART_ADDS: 304
Cart_Conversion_Score: 0.094498
Demand_Momentum: 202.539993
```

### Final Prediction

The retrieved online features were supplied to the trained Random Forest model to generate the final demand prediction.

Example:

```text
Product: P0001
Predicted units sold next week: 193.1
```

Therefore, the model predicted that approximately **193 units** of product `P0001` could be sold during the following week.

---

# Required Analysis

## 1. What is the entity in your Feast implementation?

The entity is `product`.

`PRODUCT_ID` is used as the entity join key because it uniquely identifies each product in the dataset.

---

## 2. List the features stored in your FeatureView.

The features are:

* PRICE
* DISCOUNT_PERCENT
* INVENTORY_LEVEL
* PAGE_VIEWS
* CART_ADDS
* PURCHASES_LAST_7_DAYS
* AVG_RATING
* AD_SPEND
* SEASONALITY_SCORE
* Conversion_Rate
* Cart_Conversion_Score
* Marketing_Effectiveness
* Demand_Momentum
* Inventory_Pressure

---

## 3. Explain how one feature was calculated.

Conversion Rate was calculated as:

```text
Conversion Rate =
Purchases Last 7 Days / Page Views
```

For example, if a product received 3,000 page views and had 90 purchases:

```text
Conversion Rate = 90 / 3000
                = 0.03
```

Therefore, the conversion rate is `0.03`, or approximately 3%.

---

## 4. What is the difference between your original dataset and the feature dataset?

The original dataset contains the complete e-commerce product information, customer activity, marketing information, inventory information, timestamp, and target variable.

The feature dataset contains the selected numerical features required by the Feast FeatureView along with the engineered features such as Conversion Rate, Cart Conversion Score, Marketing Effectiveness, Demand Momentum, and Inventory Pressure.

The engineered feature dataset is stored as:

```text
data/demand_features.parquet
```

---

## 5. What is the purpose of the offline store?

The offline store contains historical feature data.

It is mainly used for:

* Historical feature retrieval
* Creating training datasets
* Training machine-learning models
* Maintaining historical feature values

In this project, the engineered features are stored in Parquet format and used as the offline feature source.

---

## 6. What is the purpose of the online store?

The online store provides low-latency access to feature values during model inference.

In this project, Feast uses a SQLite online store to retrieve the latest available features for a particular product.

---

## 7. What is the purpose of `feast apply`?

`feast apply` registers the entities, data sources, and FeatureViews defined in the Feast repository.

It makes the feature definitions available to Feast for feature retrieval and materialization.

---

## 8. What does materialization do?

Materialization transfers feature data from the offline data source into the online store.

This allows the application to retrieve feature values quickly during online inference.

In this project, the features are materialized into the SQLite online store.

---

## 9. What is the advantage of retrieving features through Feast instead of manually calculating them separately during training and prediction?

Feast provides a centralized feature definition and retrieval mechanism.

The same feature definitions can be used for historical training data and online prediction. This reduces duplicated feature-calculation logic and helps maintain consistency between model training and production inference.

---

## 10. State two limitations of your current dataset.

1. The dataset is synthetically generated and may not perfectly represent real-world e-commerce behavior.

2. The dataset contains a limited number of product and customer-demand factors and does not continuously receive live market data.

---

## 11. State two ways your feature store could be improved when more e-commerce data becomes available.

1. Integrate real-time sales, customer behavior, inventory, and advertising data and regularly update the feature store.

2. Add additional engineered features such as historical demand trends, competitor pricing, customer segmentation, product popularity, seasonal events, and real-time market demand.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Feast
* Parquet
* SQLite
* Joblib
* Git
* GitHub

---

## Project Structure

```text
Ecommerce-Feast-Demand/
│
├── data/
│   ├── ecommerce_raw.csv
│   └── demand_features.parquet
│
├── feature_repo/
│   ├── feature_store.yaml
│   ├── features.py
│   └── __init__.py
│
├── .gitignore
├── README.md
├── feature_engineering.py
├── train_model.py
├── online_prediction.py
├── demand_prediction_model.pkl
└── requirements.txt
```

---

## Project Execution Flow

The project can be executed in the following sequence:

```text
ecommerce_raw.csv
        ↓
feature_engineering.py
        ↓
demand_features.parquet
        ↓
Feast FeatureView
        ↓
feast apply
        ↓
get_historical_features()
        ↓
Random Forest Training
        ↓
demand_prediction_model.pkl
        ↓
feast materialize-incremental
        ↓
SQLite Online Store
        ↓
get_online_features()
        ↓
Random Forest Prediction
        ↓
NEXT_WEEK_UNITS_SOLD
```

---

## Conclusion

This project demonstrates how Feast can be used to build a feature store for an e-commerce demand prediction system. The original product dataset is transformed through feature engineering and stored as Parquet offline data. Feast provides centralized feature definitions and supports both historical feature retrieval for model training and online feature retrieval for inference.

A Random Forest Regressor is integrated with the Feast feature store to predict the expected number of product units sold during the following week. The successful online prediction demonstrates the complete workflow from data preparation and feature engineering to feature serving and machine-learning inference.
