"""ML-based stock price prediction using Prophet."""
import pandas as pd
import numpy as np
from prophet import Prophet
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")


def prepare_data_for_prophet(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare historical data for Prophet model.

    Expects DataFrame with 'ds' (date) and 'y' (price) columns.
    """
    prophet_df = df[["ds", "y"]].copy()
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])
    prophet_df = prophet_df.dropna()

    return prophet_df


def train_prophet_model(
    df: pd.DataFrame,
    yearly_seasonality: bool = True,
    weekly_seasonality: bool = True,
    daily_seasonality: bool = False,
) -> Prophet:
    """
    Train Prophet model on historical data.
    """
    model = Prophet(
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
        daily_seasonality=daily_seasonality,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
        interval_width=0.95,
    )

    # Add Indian market holidays
    model.add_country_holidays(country_name="IN")

    model.fit(df)
    return model


def make_prediction(
    model: Prophet,
    periods: int = 365,
    freq: str = "D",
) -> pd.DataFrame:
    """
    Make future predictions using trained model.

    Args:
        model: Trained Prophet model
        periods: Number of periods to predict
        freq: Frequency ('D' for daily, 'W' for weekly)
    """
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)

    return forecast


def get_prediction_summary(
    forecast: pd.DataFrame,
    current_price: float,
) -> dict:
    """
    Get summary of prediction results.
    """
    last_prediction = forecast.iloc[-1]

    predicted_price = last_prediction["yhat"]
    lower_bound = last_prediction["yhat_lower"]
    upper_bound = last_prediction["yhat_upper"]

    price_change = predicted_price - current_price
    price_change_pct = (price_change / current_price) * 100

    if price_change_pct >= 20:
        trend = "Strong Bullish"
    elif price_change_pct >= 5:
        trend = "Bullish"
    elif price_change_pct <= -20:
        trend = "Strong Bearish"
    elif price_change_pct <= -5:
        trend = "Bearish"
    else:
        trend = "Neutral"

    return {
        "predicted_price": predicted_price,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "price_change": price_change,
        "price_change_pct": price_change_pct,
        "trend": trend,
        "prediction_date": last_prediction["ds"],
        "confidence_range": upper_bound - lower_bound,
    }


def predict_stock_price(
    historical_df: pd.DataFrame,
    current_price: float,
    prediction_days: int = 365,
) -> dict:
    """
    Full prediction pipeline.

    Args:
        historical_df: DataFrame with 'ds' and 'y' columns
        current_price: Current stock price
        prediction_days: Days to predict into future

    Returns:
        Dictionary with forecast DataFrame and summary
    """
    try:
        prepared_df = prepare_data_for_prophet(historical_df)

        if len(prepared_df) < 365:
            return {
                "success": False,
                "error": "Insufficient historical data (need at least 1 year)",
            }

        model = train_prophet_model(prepared_df)
        forecast = make_prediction(model, periods=prediction_days)
        summary = get_prediction_summary(forecast, current_price)

        # Get monthly predictions for display
        future_forecast = forecast[forecast["ds"] > datetime.now()]

        monthly_predictions = []
        for i in range(0, min(12, len(future_forecast)), 30):
            if i < len(future_forecast):
                row = future_forecast.iloc[i] if i < len(future_forecast) else future_forecast.iloc[-1]
                monthly_predictions.append({
                    "date": row["ds"],
                    "predicted": row["yhat"],
                    "lower": row["yhat_lower"],
                    "upper": row["yhat_upper"],
                })

        return {
            "success": True,
            "forecast": forecast,
            "summary": summary,
            "monthly_predictions": monthly_predictions,
            "model": model,
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


def get_trend_components(model: Prophet, forecast: pd.DataFrame) -> dict:
    """
    Extract trend components from Prophet model.
    """
    try:
        trend = forecast[["ds", "trend"]].copy()
        trend["ds"] = pd.to_datetime(trend["ds"])

        # Calculate trend direction
        recent_trend = trend.tail(30)["trend"]
        trend_direction = "Up" if recent_trend.iloc[-1] > recent_trend.iloc[0] else "Down"

        return {
            "trend_data": trend,
            "trend_direction": trend_direction,
            "yearly_seasonality": forecast.get("yearly", pd.Series()).tolist(),
            "weekly_seasonality": forecast.get("weekly", pd.Series()).tolist(),
        }
    except Exception:
        return {}
