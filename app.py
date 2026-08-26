import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ==================================================
# IMPORT BACKEND FUNCTIONS
# ==================================================

from src.model import (
    load_and_clean_data,
    predict_pm25,
    get_all_stations,
    generate_2_day_forecast,
    get_model_metrics,
    get_feature_importance,
    get_aqi_category,
    get_health_advice,
    get_dataset_information,
    get_feature_ranges
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(page_title="AeroCast - Air Quality Forecast",page_icon="🌫️",layout="wide")

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("⚙️ AeroCast Controls")

st.sidebar.markdown(
    """
    Use the controls below to provide current
    weather and pollution conditions.
    
    These values are passed to the Multiple
    Linear Regression model to predict PM2.5.
    """
)


# ==================================================
# STATION SELECTION
# ==================================================

station_list = get_all_stations()

if not station_list:
    st.sidebar.error("No monitoring locations were found in the dataset.")
    st.stop()


station = st.sidebar.selectbox("📍 Monitoring Location",station_list)

st.sidebar.divider()


# ==================================================
# MODEL INPUTS
# ==================================================

st.sidebar.subheader("🌤️ Weather Conditions")


# Temperature
AT = st.sidebar.slider("Ambient Temperature (°C)",min_value=0.0,max_value=50.0,value=25.0,step=0.5)

# Humidity
RH = st.sidebar.slider("Relative Humidity (%)",min_value=0.0,max_value=100.0,value=60.0,step=1.0)

# Pressure
PRESSURE = st.sidebar.slider("Atmospheric Pressure (mb)",min_value=900.0,max_value=1100.0,value=1013.0,step=0.5)


# Wind Speed
WS=st.sidebar.slider("Wind Speed (kph)",min_value=0.0,max_value=100.0,value=10.0,step=0.5)


# ==================================================
# POLLUTION INPUTS
# ==================================================

st.sidebar.subheader("🏭 Pollution Conditions")


# CO
CO = st.sidebar.slider(
    "Carbon Monoxide (CO)",
    min_value=0.0,
    max_value=5000.0,
    value=1000.0,
    step=10.0
)

# NO2
NO2 = st.sidebar.slider(
    "Nitrogen Dioxide (NO₂)",
    min_value=0.0,
    max_value=300.0,
    value=50.0,
    step=1.0
)


# ==================================================
# SIDEBAR INFORMATION
# ==================================================

st.sidebar.divider()

st.sidebar.subheader(
    "ℹ️ About AeroCast"
)

st.sidebar.info(
    """
    **AeroCast**
    
    Hyper-Local Air Quality Prediction Dashboard
    
    **Machine Learning**
    Multiple Linear Regression
    
    **Target**
    PM2.5
    
    **Framework**
    Streamlit
    
    **Developer**
    Shlok 
    
    **Hackathon**
    OMNIKON 2026
    """
)
# ==================================================
# MAIN DASHBOARD
# ==================================================

st.title("🏙️ AeroCast")

st.subheader("AI Powered Hyper-Local Air Quality Forecast Dashboard for year 2025")

st.markdown(f"### 📍 Selected Monitoring Location: **{station}**")

st.info(
    """
    AeroCast uses Multiple Linear Regression to predict
    PM2.5 concentration from current weather and pollution
    conditions.
    """
)


# ==================================================
# LIVE PM2.5 PREDICTION
# ==================================================

st.divider()

st.subheader("🔮 Live PM2.5 Prediction")


# Send all SIX inputs to the backend model
predicted_pm25 = predict_pm25(AT,RH,PRESSURE,WS,CO,NO2)

# Get AQI category
aqi_status = get_aqi_category(predicted_pm25)


# Get health recommendation
health_tip = get_health_advice(predicted_pm25)


# ==================================================
# PREDICTION CARDS
# ==================================================

col1, col2, col3 = st.columns(3)


with col1:
    st.metric(label="Predicted PM2.5",value=f"{predicted_pm25} µg/m³")


with col2:
    st.metric(label="Air Quality Category",value=aqi_status)


with col3:

    st.metric(
        label="Health Advisory",
        value=health_tip
    )


# ==================================================
# CURRENT WEATHER CONDITIONS
# ==================================================

st.subheader("🌤️ Current Weather Conditions")

weather_col1, weather_col2, weather_col3, weather_col4 = (st.columns(4))


with weather_col1:
    st.metric(label="Temperature",value=f"{AT:.1f} °C")


with weather_col2:
    st.metric(label="Humidity",value=f"{RH:.0f}%")


with weather_col3:
    st.metric(label="Pressure",value=f"{PRESSURE:.1f} mb")


with weather_col4:
    st.metric(label="Wind Speed",value=f"{WS:.1f} kph")


# ==================================================
# CURRENT POLLUTION CONDITIONS
# ==================================================

st.subheader("🏭 Current Pollution Conditions")

pollution_col1, pollution_col2 = st.columns(2)


with pollution_col1:
    st.metric(label="Carbon Monoxide (CO)",value=f"{CO:.2f}")


with pollution_col2:
    st.metric(label="Nitrogen Dioxide (NO₂)",value=f"{NO2:.1f}")


# ==================================================
# PM2.5 GAUGE
# ==================================================

st.subheader(
    "🌫️ PM2.5 Air Quality Gauge"
)


gauge = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=predicted_pm25,
        title={
            "text": "Predicted PM2.5 (µg/m³)"
        },
        gauge={

            "axis": {
                "range": [0, 500]
            },

            "steps": [

                {
                    "range": [0, 30],
                    "color": "green"
                },

                {
                    "range": [30, 60],
                    "color": "yellow"
                },

                {
                    "range": [60, 120],
                    "color": "orange"
                },

                {
                    "range": [120, 250],
                    "color": "red"
                },

                {
                    "range": [250, 500],
                    "color": "darkred"
                }

            ]
        }
    )
)


st.plotly_chart(gauge,use_container_width=True)
# ==================================================
# HISTORICAL DATA + FORECAST SECTION
# ==================================================

st.divider()

st.subheader("📈 Historical PM2.5 Trend & 48-Hour ML Forecast")


# ==================================================
# DATE RANGE SELECTION
# ==================================================

st.markdown(
    "Select the historical period that should be displayed "
    "and used as the basis for the forecast."
)

date_col1, date_col2 = st.columns(2)


with date_col1:

    start_date = st.date_input("Start Date",value=None,key="start_date")


with date_col2:

    end_date = st.date_input("End Date",value=None,key="end_date")


# ==================================================
# VALIDATE DATE RANGE
# ==================================================

if (start_date is not None
    and end_date is not None
    and start_date > end_date
):

    st.error("Start Date cannot be later than End Date.")
    st.stop()


# ==================================================
# LOAD HISTORICAL DATA
# ==================================================

try:

    df_historical = load_and_clean_data(selected_station=station,start_date=start_date,end_date=end_date)

except Exception as e:

    st.error(f"Unable to load historical data: {e}")
    st.stop()


# ==================================================
# CHECK HISTORICAL DATA
# ==================================================

if df_historical.empty:

    st.warning(
        """
        No historical data was found for the selected
        monitoring location and date range.

        Try selecting a different location or a wider
        date range.
        """
    )

    st.stop()


# ==================================================
# HISTORICAL DATA SUMMARY
# ==================================================

history_col1, history_col2, history_col3 = st.columns(3)


with history_col1:

    st.metric("Historical Records",len(df_historical))


with history_col2:

    st.metric("Historical Average PM2.5",f"{df_historical['PM2.5'].mean():.2f} µg/m³")


with history_col3:

    st.metric("Historical Maximum PM2.5",f"{df_historical['PM2.5'].max():.2f} µg/m³")


# ==================================================
# GENERATE 48-HOUR FORECAST
# ==================================================

df_forecast = generate_2_day_forecast(df_historical,AT,RH,PRESSURE,WS,CO,NO2)


# ==================================================
# CREATE PM2.5 HISTORY + FORECAST GRAPH
# ==================================================

fig = go.Figure()


# --------------------------------------------------
# Historical PM2.5
# --------------------------------------------------

fig.add_trace(

    go.Scatter(x=df_historical["Timestamp"],y=df_historical["PM2.5"],mode="lines",name="Historical PM2.5",
        line=dict(
            color="#1f77b4",
            width=2
        )

    )

)


# --------------------------------------------------
# Forecast PM2.5
# --------------------------------------------------

if not df_forecast.empty:

    fig.add_trace(go.Scatter(x=df_forecast["Timestamp"],y=df_forecast["Predicted_PM2.5"],
                        mode="lines",name="48-Hour ML Forecast",line=dict(color="red",dash="dash",width=3
            )

        )

    )


# ==================================================
# PM2.5 THRESHOLD
# ==================================================

fig.add_hline(y=150,line_dash="dot",line_color="orange",annotation_text="High PM2.5 Threshold",annotation_position="top left")


# ==================================================
# GRAPH LAYOUT
# ==================================================

fig.update_layout(

    title=(
        f"Historical PM2.5 & 48-Hour Forecast "
        f"- {station}"
    ),

    xaxis_title="Date & Time",

    yaxis_title="PM2.5 (µg/m³)",

    hovermode="x unified",

    template="plotly_white",

    height=550,

    legend=dict(

        orientation="h",

        yanchor="bottom",

        y=1.02,

        xanchor="right",

        x=1

    )

)


# ==================================================
# DISPLAY GRAPH
# ==================================================

st.plotly_chart(fig,use_container_width=True)


st.caption(
    """
    The blue line represents historical PM2.5 observations.
    The red dashed line represents the 48-hour ML forecast
    generated using the weather and pollution conditions
    selected in the sidebar.
    """
)
# ==================================================
# MODEL PERFORMANCE
# ==================================================

st.divider()

st.subheader(
    "📊 Model Performance"
)

metrics = get_model_metrics()


metric_col1, metric_col2, metric_col3 = st.columns(3)


with metric_col1:

    st.metric(
        "R² Score",
        f"{metrics['R2']:.3f}"
    )


with metric_col2:

    st.metric(
        "MAE",
        f"{metrics['MAE']:.2f}"
    )


with metric_col3:

    st.metric(
        "RMSE",
        f"{metrics['RMSE']:.2f}"
    )


st.caption(
    """
    R² indicates how well the model explains the variation
    in PM2.5. MAE and RMSE represent prediction error;
    lower values indicate smaller errors.
    """
)


# ==================================================
# FEATURE IMPORTANCE
# ==================================================

st.divider()

st.subheader("🔍 Feature Influence on PM2.5")

importance = get_feature_importance()

# Calculate absolute coefficient magnitude
importance["Absolute Impact"] = (importance["Coefficient"].abs())

fig_importance = px.bar(importance,x="Feature",y="Absolute Impact",title="Relative Influence of Model Features",labels={
        "Feature": "Input Feature",
        "Absolute Impact": "Absolute Regression Coefficient"
    },

    hover_data=[
        "Coefficient"
    ]
)

fig_importance.update_layout(
    template="plotly_white"
)

st.plotly_chart(
    fig_importance,
    use_container_width=True
)


# ==================================================
# FORECAST STATISTICS
# ==================================================

if not df_forecast.empty:

    st.divider()

    st.subheader(
        "📈 Forecast Statistics"
    )

    forecast_col1, forecast_col2, forecast_col3 = (
        st.columns(3)
    )


    with forecast_col1:

        st.metric(
            "Average Forecast PM2.5",
            f"{df_forecast['Predicted_PM2.5'].mean():.2f} µg/m³"
        )


    with forecast_col2:

        st.metric(
            "Maximum Forecast PM2.5",
            f"{df_forecast['Predicted_PM2.5'].max():.2f} µg/m³"
        )


    with forecast_col3:

        st.metric(
            "Minimum Forecast PM2.5",
            f"{df_forecast['Predicted_PM2.5'].min():.2f} µg/m³"
        )


# ==================================================
# DOWNLOAD FORECAST
# ==================================================

if not df_forecast.empty:

    st.divider()

    st.subheader("📥 Export Forecast")
    forecast_csv = df_forecast.to_csv(index=False)

    st.download_button(label="Download 48-Hour Forecast CSV",data=forecast_csv,file_name=(f"{station}_48_hour_forecast.csv"),mime="text/csv")


# ==================================================
# HISTORICAL DATA VIEWER
# ==================================================

st.divider()

with st.expander(
    "📂 View Historical Dataset"
):

    st.dataframe(df_historical,use_container_width=True,hide_index=True)


# ==================================================
# DATASET INFORMATION
# ==================================================

with st.expander(
    "ℹ️ Dataset Information"
):

    try:

        dataset_info = get_dataset_information()

        info_col1, info_col2, info_col3, info_col4 = (
            st.columns(4)
        )


        with info_col1:

            st.metric(
                "Total Rows",
                dataset_info["Rows"]
            )


        with info_col2:

            st.metric("Total Columns",dataset_info["Columns"])


        with info_col3:

            st.metric("Monitoring Locations",dataset_info["Stations"])


        with info_col4:

            st.write("**Dataset Date Range**")
            st.write(dataset_info["Start Date"])
            st.write("to")
            st.write(dataset_info["End Date"])

    except Exception as e:

        st.warning(f"Dataset information unavailable: {e}")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    """
    AeroCast | Hyper-Local Air Quality Forecast Dashboard
    | Multiple Linear Regression | Streamlit
    """
)