import os
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ==================================================
# GLOBAL VARIABLES
# ==================================================

ml_model = LinearRegression()

scaler = StandardScaler()

is_model_trained = False

model_metrics = {}

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "aqi1.csv"
)

FEATURES = [
    "temp_c",
    "humidity",
    "pressure_mb",
    "windspeed_kph",
    "co",
    "no2"
]

TARGET = "pm2_5"


# ==================================================
# TRAIN MODEL
# ==================================================

def train_regression_model():

    global ml_model
    global scaler
    global is_model_trained
    global model_metrics

    if is_model_trained:
        return

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found : {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns : {missing}"
        )

    # --------------------------
    # Remove duplicate rows
    # --------------------------

    df = df.drop_duplicates()

    # --------------------------
    # Keep only numeric columns
    # --------------------------

    for col in required:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # --------------------------
    # Remove impossible values
    # --------------------------

    for col in required:
        df = df[df[col] >= 0]

    # --------------------------
    # Fill missing values
    # --------------------------

    df[required] = df[required].fillna(
        df[required].mean(numeric_only=True)
    )

    df = df.dropna()

    X = df[FEATURES]

    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        shuffle=True
    )

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    ml_model.fit(
        X_train_scaled,
        y_train
    )

    predictions = ml_model.predict(
        X_test_scaled
    )

    model_metrics = {

        "R2": r2_score(
            y_test,
            predictions
        ),

        "MAE": mean_absolute_error(
            y_test,
            predictions
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

    }

    is_model_trained = True

def load_and_clean_data(
    selected_station,
    start_date=None,
    end_date=None
):
    """
    Loads aqi1.csv, filters the selected location,
    combines date and time into Timestamp, applies
    the selected date range, and returns cleaned data.
    """

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # ------------------------------------------------
    # Columns required by the dashboard
    # ------------------------------------------------

    cols_to_load = [
        "date_ist",
        "time_ist",
        "location",
        "temp_c",
        "humidity",
        "pressure_mb",
        "windspeed_kph",
        "co",
        "no2",
        "pm2_5",
        "pm10",
        "aqi_index"
    ]

    df = pd.read_csv(
        DATA_PATH,
        usecols=cols_to_load
    )

    # ------------------------------------------------
    # Clean location names
    # ------------------------------------------------

    df["location"] = (
        df["location"]
        .astype(str)
        .str.strip()
    )

    # ------------------------------------------------
    # Combine date + time
    #
    # Example:
    # 01/01/2025 + 0:00
    # becomes
    # 2025-01-01 00:00:00
    # ------------------------------------------------

    df["Timestamp"] = pd.to_datetime(
        df["date_ist"].astype(str)
        + " "
        + df["time_ist"].astype(str),
        dayfirst=True,
        errors="coerce"
    )

    # Remove rows where date/time could not be parsed
    df = df.dropna(
        subset=["Timestamp"]
    )

    # ------------------------------------------------
    # Filter selected location
    # ------------------------------------------------

    df_filtered = df[
        df["location"] == selected_station
    ].copy()

    # ------------------------------------------------
    # Sort chronologically
    # ------------------------------------------------

    df_filtered = df_filtered.sort_values(
        by="Timestamp"
    )

    # ------------------------------------------------
    # Convert model-related columns to numeric
    # ------------------------------------------------

    numeric_columns = [
        "temp_c",
        "humidity",
        "pressure_mb",
        "windspeed_kph",
        "co",
        "no2",
        "pm2_5",
        "pm10",
        "aqi_index"
    ]

    for column in numeric_columns:

        df_filtered[column] = pd.to_numeric(
            df_filtered[column],
            errors="coerce"
        )

    # ------------------------------------------------
    # Fill missing numeric values
    # ------------------------------------------------

    df_filtered[numeric_columns] = (
        df_filtered[numeric_columns]
        .fillna(
            df_filtered[numeric_columns].mean()
        )
    )

    # ------------------------------------------------
    # Apply date range
    # ------------------------------------------------

    if start_date is not None and end_date is not None:

        start_dt = pd.to_datetime(
            start_date
        )

        # Include the complete end date
        end_dt = (
            pd.to_datetime(end_date)
            + pd.Timedelta(days=1)
            - pd.Timedelta(seconds=1)
        )

        df_filtered = df_filtered[
            (df_filtered["Timestamp"] >= start_dt)
            &
            (df_filtered["Timestamp"] <= end_dt)
        ]

    else:

        # Default: last 48 records
        df_filtered = df_filtered.tail(48)

    # ------------------------------------------------
    # Rename columns for easier use in the app
    #
    # These are INTERNAL names only.
    # The CSV itself is not modified.
    # ------------------------------------------------

    df_filtered = df_filtered.rename(
        columns={
            "temp_c": "Temperature",
            "humidity": "Humidity",
            "pressure_mb": "Pressure",
            "windspeed_kph": "Wind Speed",
            "co": "CO",
            "no2": "NO2",
            "pm2_5": "PM2.5",
            "pm10": "PM10",
            "aqi_index": "AQI"
        }
    )

    return df_filtered.reset_index(
        drop=True
    )
#replace
def get_all_stations():
    """
    Returns all unique monitoring locations from aqi1.csv.
    """

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df_stations = pd.read_csv(
        DATA_PATH,
        usecols=["location"]
    )

    unique_stations = (
        df_stations["location"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    return sorted(unique_stations)

# ==========================================
# 3. LIVE PM2.5 PREDICTION
# ==========================================

def predict_pm25(
    temp,
    humidity,
    pressure,
    wind_speed,
    co_level,
    no2_level
):
    """
    Predict PM2.5 using the six features used during model training.
    """

    if not is_model_trained:
        train_regression_model()

    # ----------------------------
    # Validate input values
    # ----------------------------

    temp = max(0, float(temp))

    humidity = float(
        np.clip(humidity, 0, 100)
    )

    pressure = max(0, float(pressure))

    wind_speed = max(
        0,
        float(wind_speed)
    )

    co_level = max(
        0,
        float(co_level)
    )

    no2_level = max(
        0,
        float(no2_level)
    )

    # ----------------------------
    # Create input DataFrame
    #
    # IMPORTANT:
    # Order must match FEATURES
    # ----------------------------

    live_input = pd.DataFrame({

        "temp_c": [temp],

        "humidity": [humidity],

        "pressure_mb": [pressure],

        "windspeed_kph": [wind_speed],

        "co": [co_level],

        "no2": [no2_level]

    })

    # ----------------------------
    # Scale input
    # ----------------------------

    live_input_scaled = scaler.transform(
        live_input
    )

    # ----------------------------
    # Predict PM2.5
    # ----------------------------

    prediction = ml_model.predict(
        live_input_scaled
    )[0]

    prediction = max(
        0,
        float(prediction)
    )

    return round(
        prediction,
        2
    )

# ==========================================
# 4. 48 HOUR FORECAST
# ==========================================

def generate_2_day_forecast(
    df_historical,
    temp,
    humidity,
    pressure,
    wind_speed,
    co_level,
    no2_level
):
    """
    Generates a 48-point PM2.5 forecast based on the
    current weather/pollution conditions supplied by
    the Streamlit dashboard.

    The model uses the same six features used during training.
    """

    if not is_model_trained:
        train_regression_model()

    # ----------------------------
    # Check historical data
    # ----------------------------

    if df_historical.empty:

        return pd.DataFrame(
            columns=[
                "Timestamp",
                "Predicted_PM2.5"
            ]
        )

    # ----------------------------
    # Use the latest 48 records
    # ----------------------------

    recent = df_historical.tail(48).copy()

    if recent.empty:

        return pd.DataFrame(
            columns=[
                "Timestamp",
                "Predicted_PM2.5"
            ]
        )

    # ----------------------------
    # Create future timestamps
    #
    # We shift the latest 48 timestamps
    # forward by 2 days.
    # ----------------------------

    future_timestamps = (
        recent["Timestamp"]
        + pd.Timedelta(days=2)
    )

    # ----------------------------
    # Validate input values
    # ----------------------------

    temp = max(0, float(temp))

    humidity = float(
        np.clip(humidity, 0, 100)
    )

    pressure = max(0, float(pressure))

    wind_speed = max(
        0,
        float(wind_speed)
    )

    co_level = max(
        0,
        float(co_level)
    )

    no2_level = max(
        0,
        float(no2_level)
    )

    # ----------------------------
    # Create future feature matrix
    #
    # Every forecast timestamp receives
    # the current user-selected conditions.
    # ----------------------------

    hours = np.arange(len(recent))

    X_future = pd.DataFrame({

    "temp_c":
        temp + 2 * np.sin(2 * np.pi * hours / 24),

    "humidity":
        humidity + 5 * np.cos(2 * np.pi * hours / 24),

    "pressure_mb":
        pressure + 2 * np.sin(2 * np.pi * hours / 24),

    "windspeed_kph":
        np.maximum(
            0,
            wind_speed + 1 * np.sin(2 * np.pi * hours / 24)
        ),

    "co":
        np.maximum(
            0,
            co_level + 50 * np.sin(2 * np.pi * hours / 24)
        ),

    "no2":
        np.maximum(
            0,
            no2_level + 5 * np.cos(2 * np.pi * hours / 24)
        )

})

    # ----------------------------
    # Scale future features
    # ----------------------------

    X_future_scaled = scaler.transform(
        X_future
    )

    # ----------------------------
    # Generate predictions
    # ----------------------------

    predictions = ml_model.predict(
        X_future_scaled
    )

    predictions = np.maximum(
        predictions,
        0
    )

    predictions = np.round(
        predictions,
        2
    )

    # ----------------------------
    # Build forecast DataFrame
    # ----------------------------

    forecast = pd.DataFrame({

        "Timestamp":
            future_timestamps.values,

        "Predicted_PM2.5":
            predictions

    })

    return forecast.reset_index(
        drop=True
    )

# ==========================================
# 5. MODEL METRICS
# ==========================================

def get_model_metrics():

    if not is_model_trained:
        train_regression_model()

    return model_metrics


# ==========================================
# 6. AQI CATEGORY
# ==========================================

def get_aqi_category(pm25):

    if pm25 <= 30:
        return "Good"

    elif pm25 <= 60:
        return "Satisfactory"

    elif pm25 <= 90:
        return "Moderate"

    elif pm25 <= 120:
        return "Poor"

    elif pm25 <= 250:
        return "Very Poor"

    else:
        return "Severe"
# ==========================================
# 7. HEALTH ADVICE
# ==========================================

def get_health_advice(pm25):

    if pm25 <= 30:
        return "Air quality is healthy."

    elif pm25 <= 60:
        return "Sensitive people should reduce outdoor exposure."

    elif pm25 <= 90:
        return "Wear a mask outdoors."

    elif pm25 <= 120:
        return "Avoid prolonged outdoor activity."

    elif pm25 <= 250:
        return "Stay indoors whenever possible."

    else:
        return "Health emergency. Avoid going outside."


# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

def get_feature_importance():

    if not is_model_trained:
        train_regression_model()

    coefficients = np.ravel(
        ml_model.coef_
    )

    return pd.DataFrame({

        "Feature": [
            "Temperature",
            "Humidity",
            "Pressure",
            "Wind Speed",
            "CO",
            "NO₂"
        ],

        "Coefficient": coefficients,

        "Absolute Impact":
            np.abs(coefficients)

    })

# ==========================================
# 9. DATASET INFORMATION
# ==========================================

def get_dataset_information():


    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    return {

        "Rows": len(df),

        "Columns": len(df.columns),

        "Stations":
            df["location"]
            .dropna()
            .nunique(),

        "Start Date":
            df["date_ist"].min(),

        "End Date":
            df["date_ist"].max()

    }

def get_feature_ranges():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    return {
        "temp_c": (
            float(df["temp_c"].min()),
            float(df["temp_c"].max()),
            float(df["temp_c"].median())
        ),

        "humidity": (
            float(df["humidity"].min()),
            float(df["humidity"].max()),
            float(df["humidity"].median())
        ),

        "pressure_mb": (
            float(df["pressure_mb"].min()),
            float(df["pressure_mb"].max()),
            float(df["pressure_mb"].median())
        ),

        "windspeed_kph": (
            float(df["windspeed_kph"].min()),
            float(df["windspeed_kph"].max()),
            float(df["windspeed_kph"].median())
        ),

        "co": (
            float(df["co"].min()),
            float(df["co"].max()),
            float(df["co"].median())
        ),

        "no2": (
            float(df["no2"].min()),
            float(df["no2"].max()),
            float(df["no2"].median())
        )
    }