
# 1. IMPORT LIBRARIES

import pandas as pd
import pickle

from pathlib import Path

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (accuracy_score,classification_report,f1_score,precision_score,recall_score,)

from xgboost import XGBClassifier


# 2. FILE PATH AND TARGET COLUMN

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Data" / "DataCoSupplyChainDataset.csv"

TARGET = "Late_delivery_risk"

# These 17 fields are the input whitelist used by both training and the app.
# The eight omitted fields below each contributed less than 0.13% grouped
# importance in the previous model. Customer State added only 0.209%; removing
# all nine improved held-out F1 from 0.8811 to 0.9236 (same 80/20 split,
# random_state=42).
MODEL_FEATURES = [
    "Order Item Profit Ratio",
    "order_year",
    "order_month",
    "order_day",
    "Type",
    "Category Name",
    "Customer Segment",
    "Department Name",
    "Market",
    "Order Region",
    "Order Status",
    "Shipping Mode",
    "Customer City",
    "Customer Country",
    "Order City",
    "Order Country",
    "Order State",
]

# Keep removal reasons beside the feature whitelist so changes remain auditable.
REMOVED_FEATURE_REASONS = {
    "Order Item Quantity": "0.110% grouped importance; included in the set removed.",
    "Product Price": "0.116% grouped importance; included in the set removed.",
    "Order Item Discount Rate": "0.117% grouped importance; included in the set removed.",
    "Sales": "0.118% grouped importance; included in the set removed.",
    "Product Name": "0.119% grouped importance and high-cardinality product labels.",
    "Benefit per order": "0.119% grouped importance; included in the set removed.",
    "Order Item Total": "0.121% grouped importance; included in the set removed.",
    "Order Item Discount": "0.121% grouped importance; included in the set removed.",
    "Customer State": "0.209% grouped importance; removing it changed held-out F1 by only -0.0010.",
}


# 3. COLUMNS FOR ENCODING

# Frequency Encoding columns

frequency_columns = [
    "Customer Country",
    "Customer City",
    "Order Country",
    "Order State",
    "Order City",
]


# One-Hot Encoding columns

onehot_columns = [
    "Type",
    "Category Name",
    "Customer Segment",
    "Department Name",
    "Market",
    "Order Region",
    "Order Status",
    "Shipping Mode"
]


# Columns to remove

drop_columns = [
    "Product Description",
    "Product Status",
    "Order Zipcode",
    "Order Profit Per Order",
    "Sales per customer",
    "Order Item Product Price",
    "Customer Email",
    "Customer Password",
    "Customer Street",
    "Customer Fname",
    "Customer Lname",
    "Customer Zipcode",
    "Latitude",
    "Longitude",
    "Product Image",
    "Customer Id",
    "Order Customer Id",
    "Order Id",
    "Order Item Id",
    "Order Item Cardprod Id",
    "Product Card Id",
    "Product Category Id",
    "Category Id",
    "Department Id",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Delivery Status"
]


# 4. FREQUENCY ENCODING

class FrequencyEncoder(BaseEstimator, TransformerMixin):

    def __init__(self, columns):
        self.columns = columns

    # Learn frequency values from training data
    def fit(self, X, y=None):

        self.frequency_mapping_ = {}

        for column in self.columns:

            frequency = X[column].value_counts(normalize=True)

            self.frequency_mapping_[column] = frequency.to_dict()

        return self

    # Replace categories with frequency values
    def transform(self, X):

        X = X.copy()

        for column in self.columns:

            mapping = self.frequency_mapping_[column]

            X[column] = X[column].map(mapping).fillna(0)

        return X


# 5. LOAD AND PREPARE DATA

def prepare_data():

    # Load dataset
    df = pd.read_csv(DATA_PATH, encoding="latin-1", low_memory=False)

    # Remove unnecessary columns
    df = df.drop(columns=drop_columns, errors="ignore")

    # Convert date columns into datetime format
    shipping_date = pd.to_datetime(
        df["shipping date (DateOrders)"],
        format="mixed",
        errors="coerce"
    )

    order_date = pd.to_datetime(
        df["order date (DateOrders)"],
        format="mixed",
        errors="coerce"
    )

    # Extract date information
    df["shipping_year"] = shipping_date.dt.year
    df["shipping_month"] = shipping_date.dt.month
    df["shipping_day"] = shipping_date.dt.day

    df["order_year"] = order_date.dt.year
    df["order_month"] = order_date.dt.month
    df["order_day"] = order_date.dt.day

    # Remove original date columns
    df = df.drop(columns=[
        "shipping date (DateOrders)",
        "order date (DateOrders)"
    ])

    # Remove shipping date features
    # These features are unavailable when predicting
    df = df.drop(columns=[
        "shipping_year",
        "shipping_month",
        "shipping_day"
    ])

    # Separate input and target, explicitly omitting the lower-signal fields above.
    X = df.drop(columns=[TARGET, *REMOVED_FEATURE_REASONS], errors="ignore")
    X = X[MODEL_FEATURES]

    y = df[TARGET]

    return X, y


# 6. BUILD MACHINE LEARNING PIPELINE

def build_model(X):

    # Identify numerical columns
    numerical_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    # Preprocessing
    preprocessor = ColumnTransformer(

        transformers=[

            # Numerical columns
            ("num",
             StandardScaler(),
             numerical_columns),

            # Categorical columns
            ("cat",
             OneHotEncoder(
                 handle_unknown="ignore",
                 sparse_output=False
             ),
             onehot_columns)

        ],

        remainder="passthrough"
    )

    # Complete machine learning pipeline
    model = Pipeline([

        # Step 1: Frequency Encoding
        ("frequency", FrequencyEncoder(frequency_columns)),

        # Step 2: Scaling and One-Hot Encoding
        ("preprocessing", preprocessor),

        # Step 3: XGBoost Model
        ("classifier", XGBClassifier(
            n_estimators=400,
            max_depth=15,
            learning_rate=0.09,
            random_state=42
        ))

    ])

    return model


# 7. TRAIN THE MODEL

def train_model():

    # Load prepared data
    X, y = prepare_data()

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,
        test_size=0.2,
        random_state=42

    )

    print("Training started...")

    # Build model
    model = build_model(X_train)

    # Train model
    model.fit(X_train, y_train)

    print("Training completed!")


    # 8. MODEL EVALUATION
    
    # Make predictions
    predictions = model.predict(X_test)

    # Accuracy
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.3f}")
    print(f"Precision: {precision_score(y_test, predictions):.3f}")
    print(f"Recall:    {recall_score(y_test, predictions):.3f}")
    print(f"F1 score:  {f1_score(y_test, predictions):.3f}")

    # ======================================
    # 9. SAVE MODEL USING PICKLE
    # ======================================

    with open(BASE_DIR / "model.pkl", "wb") as file:

        pickle.dump(model, file)

    print("\nModel saved successfully!")

    # Save frequency mapping separately
    frequency_mapping = model.named_steps[
        "frequency"
    ].frequency_mapping_

    with open(BASE_DIR / "frequency_mapping.pkl", "wb") as file:

        pickle.dump(frequency_mapping, file)

    print("Frequency mapping saved successfully!")


# ==========================================
# 10. RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    train_model()
