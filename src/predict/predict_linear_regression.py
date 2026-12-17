import joblib
import numpy as np
import pandas as pd

# Load saved model
saved_data = joblib.load(
    "../../models/linear_regression_log.pkl"
)

model = saved_data["model"]
features = saved_data["features"]


def predict_price(input_data):

    # Make sure input has the correct features
    input_data = input_data[features]

    # Predict log price
    prediction_log = model.predict(input_data)

    # Convert back to original price
    predicted_price = np.expm1(prediction_log)

    return predicted_price