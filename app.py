"""Flask web application for late-delivery predictions."""

import __main__
import pickle
from datetime import date
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

from model import (
    FrequencyEncoder,
    frequency_columns as FREQUENCY_COLUMNS,
    onehot_columns as ONE_HOT_COLUMNS,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
FREQUENCY_MAPPING_PATH = BASE_DIR / "frequency_mapping.pkl"
ORDER_DATE_FIELD = "order_date"
ORDER_DATE_COMPONENTS = ("order_year", "order_month", "order_day")

app = Flask(__name__)

# The model was saved by running model.py directly, so pickle records this class
# as __main__.FrequencyEncoder.
__main__.FrequencyEncoder = FrequencyEncoder

with MODEL_PATH.open("rb") as model_file:
    model_pipeline = pickle.load(model_file)

with FREQUENCY_MAPPING_PATH.open("rb") as mapping_file:
    frequency_mapping = pickle.load(mapping_file)

frequency_encoder = model_pipeline.named_steps["frequency"]
if not isinstance(frequency_encoder, FrequencyEncoder):
    raise TypeError("model.pkl does not contain the expected frequency encoder.")
if frequency_mapping != frequency_encoder.frequency_mapping_:
    raise ValueError(
        "frequency_mapping.pkl does not match the mapping saved inside model.pkl."
    )

preprocessor = model_pipeline.named_steps["preprocessing"]
INPUT_COLUMNS = list(
    dict.fromkeys(
        column
        for _, _, columns in preprocessor.transformers_
        if isinstance(columns, (list, tuple))
        for column in columns
    )
)
NUMERIC_COLUMNS = set(preprocessor.transformers_[0][2])
CATEGORY_OPTIONS = {
    column: sorted(
        (str(value) for value in frequency_mapping[column]),
        key=str.casefold,
    )
    for column in FREQUENCY_COLUMNS
}

one_hot_encoder = preprocessor.named_transformers_["cat"]
for column, values in zip(ONE_HOT_COLUMNS, one_hot_encoder.categories_):
    CATEGORY_OPTIONS[column] = sorted(
        (str(value) for value in values if pd.notna(value)),
        key=str.casefold,
    )


def render_prediction_page(
    prediction=None,
    error=None,
    status_code=200,
    form_values=None,
):
    """Render the prediction form or return a setup message if it is unavailable."""
    template_path = BASE_DIR / "templates" / "predict.html"
    if template_path.is_file():
        return (
            render_template(
                "predict.html",
                input_columns=INPUT_COLUMNS,
                numeric_columns=NUMERIC_COLUMNS,
                order_date_components=ORDER_DATE_COMPONENTS,
                category_options=CATEGORY_OPTIONS,
                prediction=prediction,
                error=error,
                form_values=form_values,
            ),
            status_code,
        )

    if error:
        return error, status_code
    if prediction:
        return prediction, status_code
    return (
        "The prediction page is not available yet. Add templates/predict.html.",
        status_code,
    )


@app.route("/", methods=["GET"])
def home():
    """Show the supply-chain landing page."""
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Show the form or process the submitted values and display a prediction."""
    if request.method == "GET":
        return render_prediction_page()

    raw_order_date = request.form.get(ORDER_DATE_FIELD, "").strip()
    if not raw_order_date:
        return render_prediction_page(
            error="Order date is required.",
            status_code=400,
            form_values=request.form,
        )

    try:
        order_date = date.fromisoformat(raw_order_date)
    except ValueError:
        return render_prediction_page(
            error="Enter a valid order date.",
            status_code=400,
            form_values=request.form,
        )

    if order_date.isoformat() != raw_order_date:
        return render_prediction_page(
            error="Enter a valid order date.",
            status_code=400,
            form_values=request.form,
        )

    input_values = {
        ORDER_DATE_COMPONENTS[0]: order_date.year,
        ORDER_DATE_COMPONENTS[1]: order_date.month,
        ORDER_DATE_COMPONENTS[2]: order_date.day,
    }

    for column in INPUT_COLUMNS:
        if column in ORDER_DATE_COMPONENTS:
            continue

        raw_value = request.form.get(column, "")
        value = raw_value.strip()

        if not value:
            return render_prediction_page(
                error=f"{column.replace('_', ' ').title()} is required.",
                status_code=400,
                form_values=request.form,
            )

        if column in NUMERIC_COLUMNS:
            try:
                input_values[column] = float(value)
            except ValueError:
                return render_prediction_page(
                    error=f"Enter a valid number for {column}.",
                    status_code=400,
                    form_values=request.form,
                )
        else:
            # Preserve category whitespace because it can be part of a dataset value.
            input_values[column] = raw_value

    input_frame = pd.DataFrame([input_values], columns=INPUT_COLUMNS)
    predicted_risk = int(model_pipeline.predict(input_frame)[0])
    class_index = list(model_pipeline.classes_).index(1)
    risk_probability_percent = round(
        float(model_pipeline.predict_proba(input_frame)[0][class_index]) * 100,
        1,
    )

    if predicted_risk == 1:
        prediction_text = "Late delivery risk: Yes (1)"
    else:
        prediction_text = "Late delivery risk: No (0)"

    order_summary = [
        ("Order date", order_date.isoformat()),
        ("Shipping mode", input_values["Shipping Mode"]),
        ("Order status", input_values["Order Status"]),
        ("Market", input_values["Market"]),
        (
            "Destination",
            f"{input_values['Order City']}, {input_values['Order Country']}",
        ),
        ("Department", input_values["Department Name"]),
        ("Category", input_values["Category Name"]),
    ]

    return render_template(
        "result.html",
        prediction=prediction_text,
        risk_detected=predicted_risk == 1,
        risk_probability_percent=risk_probability_percent,
        order_summary=order_summary,
    )


if __name__ == "__main__":
    app.run(debug=True)
