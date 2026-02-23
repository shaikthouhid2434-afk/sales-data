import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

st.set_page_config(page_title="Universal Sales Forecasting Dashboard", layout="wide")

st.title("📈 Universal Sales Forecasting Dashboard")
st.write("Upload ANY sales CSV/Excel file (1000+ rows supported). The system auto-detects columns and predicts future sales.")

uploaded_file = st.file_uploader("Upload Sales CSV or Excel File", type=["csv", "xlsx"])

if uploaded_file:
    with st.spinner("Processing file... Please wait ⏳"):
        # Read file efficiently
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file, low_memory=False)
        else:
    
            df = pd.read_excel(uploaded_file)

    st.success(f"✅ File uploaded successfully with {len(df)} rows")

    st.subheader("📂 Uploaded Data Preview")
    st.dataframe(df.head())

    # Auto detect date column
    date_col = None
    for col in df.columns:
        if "date" in col.lower() or "time" in col.lower():
            date_col = col
            break

    # Auto detect sales column
    sales_col = None
    for col in df.columns:
        if any(x in col.lower() for x in ["sales", "revenue", "amount", "total", "price"]):
            sales_col = col
            break

    if date_col is None or sales_col is None:
        st.error("❌ Could not auto-detect Date or Sales column. Rename columns to include 'date' and 'sales/revenue/amount/total'.")
    else:
        st.success(f"✅ Detected Date Column: {date_col}")
        st.success(f"✅ Detected Sales Column: {sales_col}")

        # Preprocess
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col, sales_col])

        # Aggregate large data to daily totals
        df = df.groupby(date_col)[sales_col].sum().reset_index()
        df.columns = ["ds", "y"]

        st.info(f"📉 Aggregated rows for forecasting: {len(df)} (optimized from large dataset)")

        # Limit data size for performance if too large
        if len(df) > 3000:
            df = df.tail(3000)
            st.warning("⚡ Large dataset detected. Using most recent 3000 records for faster forecasting.")

        # Plot historical sales
        st.subheader("📊 Historical Sales Trend")
        fig1, ax1 = plt.subplots()
        ax1.plot(df["ds"], df["y"])
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Sales")
        ax1.set_title("Sales Over Time")
        st.pyplot(fig1)

        # Train Prophet model
        model = Prophet()
        model.fit(df)

        # Forecast
        days = st.slider("Select number of days to forecast", 7, 180, 30)
        future = model.make_future_dataframe(periods=days)
        forecast = model.predict(future)

        st.subheader("🔮 Sales Forecast")
        fig2 = model.plot(forecast)
        st.pyplot(fig2)

        st.subheader("📄 Forecast Table")
        st.dataframe(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days))

        # Business Insights
        st.subheader("🧠 Business Insights")
        last_actual = df["y"].iloc[-1]
        future_avg = forecast["yhat"].tail(days).mean()
        growth = ((future_avg - last_actual) / last_actual) * 100

        if growth > 0:
            st.success(f"📈 Expected sales growth: {growth:.2f}%")
        else:
            st.warning(f"📉 Expected sales decline: {abs(growth):.2f}%")

else:
    st.info("👆 Upload a sales CSV/Excel file to begin forecasting.")