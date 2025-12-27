"""NSE Stock Analysis & Prediction App."""
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

from src.data_fetcher import get_stock_info, get_historical_data, get_stock_data_for_prediction, validate_symbol
from src.technical import calculate_all_indicators, get_technical_signals, calculate_technical_score, calculate_support_resistance
from src.sentiment import get_news_with_sentiment, calculate_overall_sentiment
from src.predictor import predict_stock_price
from src.history import add_to_history, get_history, clear_history
from src.utils import NSE_STOCKS, search_stocks, format_currency, format_change

# Page config
st.set_page_config(
    page_title="NSE Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .positive { color: #00c853; }
    .negative { color: #ff1744; }
    .neutral { color: #ffc107; }
    [data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.1);
        padding: 15px;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    [data-testid="stMetricLabel"] {
        font-weight: 600;
        font-size: 0.9rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.5rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


def create_price_chart(df: pd.DataFrame, symbol: str) -> go.Figure:
    """Create interactive price chart with technical indicators."""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=(f"{symbol} Price", "RSI", "MACD"),
    )

    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df["date"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
        ),
        row=1, col=1,
    )

    # Moving averages
    if "sma_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["sma_20"], name="SMA 20", line=dict(color="orange", width=1)),
            row=1, col=1,
        )
    if "sma_50" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["sma_50"], name="SMA 50", line=dict(color="blue", width=1)),
            row=1, col=1,
        )
    if "sma_200" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["sma_200"], name="SMA 200", line=dict(color="purple", width=1)),
            row=1, col=1,
        )

    # Bollinger Bands
    if "bb_upper" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["bb_upper"], name="BB Upper", line=dict(color="gray", dash="dash", width=1)),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["bb_lower"], name="BB Lower", line=dict(color="gray", dash="dash", width=1), fill="tonexty", fillcolor="rgba(128,128,128,0.1)"),
            row=1, col=1,
        )

    # RSI
    if "rsi" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["rsi"], name="RSI", line=dict(color="purple")),
            row=2, col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    # MACD
    if "macd" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["macd"], name="MACD", line=dict(color="blue")),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["date"], y=df["macd_signal"], name="Signal", line=dict(color="orange")),
            row=3, col=1,
        )
        colors = ["green" if v >= 0 else "red" for v in df["macd_histogram"]]
        fig.add_trace(
            go.Bar(x=df["date"], y=df["macd_histogram"], name="Histogram", marker_color=colors),
            row=3, col=1,
        )

    fig.update_layout(
        height=700,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
    )

    return fig


def create_prediction_chart(forecast: pd.DataFrame, historical_df: pd.DataFrame, symbol: str) -> go.Figure:
    """Create prediction chart with confidence intervals."""
    fig = go.Figure()

    # Historical prices
    fig.add_trace(
        go.Scatter(
            x=historical_df["ds"],
            y=historical_df["y"],
            name="Historical",
            line=dict(color="blue"),
        )
    )

    # Prediction
    future = forecast[forecast["ds"] > historical_df["ds"].max()]
    fig.add_trace(
        go.Scatter(
            x=future["ds"],
            y=future["yhat"],
            name="Prediction",
            line=dict(color="green", dash="dash"),
        )
    )

    # Confidence interval
    fig.add_trace(
        go.Scatter(
            x=pd.concat([future["ds"], future["ds"][::-1]]),
            y=pd.concat([future["yhat_upper"], future["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(0,255,0,0.1)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Confidence",
        )
    )

    fig.update_layout(
        title=f"{symbol} - 1 Year Price Prediction",
        xaxis_title="Date",
        yaxis_title="Price (₹)",
        height=400,
        showlegend=True,
    )

    return fig


def display_technical_signals(signals: dict):
    """Display technical signals in a grid."""
    cols = st.columns(len(signals))

    for col, (name, data) in zip(cols, signals.items()):
        with col:
            score = data["score"]
            if score > 0:
                color = "🟢"
            elif score < 0:
                color = "🔴"
            else:
                color = "🟡"

            st.metric(
                label=name.upper(),
                value=data["signal"],
                delta=f"{color} Score: {score}",
            )


def display_news(articles: list[dict]):
    """Display news with sentiment badges."""
    for article in articles[:5]:
        sentiment = article.get("sentiment", {})
        compound = sentiment.get("compound", 0)
        label = sentiment.get("label", "Neutral")

        if label == "Positive":
            badge = "🟢"
        elif label == "Negative":
            badge = "🔴"
        else:
            badge = "🟡"

        st.markdown(f"{badge} **{article['title']}**")
        st.caption(f"Source: {article.get('source', 'Unknown')} | Sentiment: {compound:.2f}")
        st.markdown("---")


# Sidebar
with st.sidebar:
    st.title("📈 NSE Analyzer")

    # Search history
    st.subheader("📜 Recent Searches")
    history = get_history()

    if history:
        for item in history[:5]:
            if st.button(f"📊 {item['symbol']}", key=f"hist_{item['symbol']}"):
                st.session_state.selected_stock = item["symbol"]
                st.rerun()

        if st.button("🗑️ Clear History"):
            clear_history()
            st.rerun()
    else:
        st.caption("No recent searches")

    st.markdown("---")

    # Popular stocks
    st.subheader("🔥 Popular Stocks")
    popular = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"]
    for stock in popular:
        if st.button(stock, key=f"pop_{stock}"):
            st.session_state.selected_stock = stock
            st.rerun()

    st.markdown("---")
    st.caption("⚠️ **Disclaimer**: Predictions are for educational purposes only. Not financial advice.")


# Main content
st.title("NSE Stock Analysis & Prediction")

# Build stock options for selectbox
stock_options = [""] + [f"{symbol} - {name}" for symbol, name in NSE_STOCKS.items()]

# Get current selection index
current_selection = st.session_state.get("selected_stock", None)
default_index = 0
if current_selection:
    for i, opt in enumerate(stock_options):
        if opt.startswith(current_selection + " "):
            default_index = i
            break

# Searchable dropdown
selected_option = st.selectbox(
    "Select Stock",
    options=stock_options,
    index=default_index,
    placeholder="Type to search stocks...",
    key="stock_selector",
)

# Handle selection
selected_stock = None
if selected_option:
    selected_stock = selected_option.split(" - ")[0]
    st.session_state.selected_stock = selected_stock

# Main analysis
if selected_stock:
    with st.spinner(f"Analyzing {selected_stock}..."):
        # Fetch data
        stock_info = get_stock_info(selected_stock)

        if not stock_info:
            st.error(f"Could not fetch data for {selected_stock}. Please check the symbol.")
        else:
            # Header with stock info
            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)

            current_price = stock_info["current_price"]
            prev_close = stock_info["previous_close"]
            change = current_price - prev_close
            change_pct = (change / prev_close * 100) if prev_close else 0

            with col1:
                st.metric(
                    label=f"{stock_info['symbol']}.NS",
                    value=f"₹{current_price:,.2f}",
                    delta=f"{change:+.2f} ({change_pct:+.2f}%)",
                )

            with col2:
                st.metric("Day Range", f"₹{stock_info['day_low']:,.0f} - ₹{stock_info['day_high']:,.0f}")

            with col3:
                st.metric("52W Range", f"₹{stock_info['52_week_low']:,.0f} - ₹{stock_info['52_week_high']:,.0f}")

            with col4:
                st.metric("Market Cap", format_currency(stock_info["market_cap"]))

            st.caption(f"{stock_info['name']} | {stock_info['sector']} | PE: {stock_info['pe_ratio']:.2f}")

            # Tabs for different analyses
            tab1, tab2, tab3 = st.tabs(["📊 Technical Analysis", "📈 Prediction", "📰 News & Sentiment"])

            with tab1:
                # Technical Analysis
                hist_data = get_historical_data(selected_stock, period="1y")

                if hist_data is not None and not hist_data.empty:
                    # Calculate indicators
                    df_with_indicators = calculate_all_indicators(hist_data)
                    signals = get_technical_signals(df_with_indicators)
                    tech_score, recommendation = calculate_technical_score(signals)

                    # Score display
                    col1, col2 = st.columns([1, 3])
                    with col1:
                        st.metric("Technical Score", f"{tech_score:.0f}/100", recommendation)

                        # Score visualization
                        if tech_score >= 60:
                            st.success(f"📈 {recommendation}")
                        elif tech_score >= 40:
                            st.warning(f"📊 {recommendation}")
                        else:
                            st.error(f"📉 {recommendation}")

                    with col2:
                        display_technical_signals(signals)

                    # Price chart
                    st.plotly_chart(create_price_chart(df_with_indicators, selected_stock), use_container_width=True)

                    # Support/Resistance
                    sr_levels = calculate_support_resistance(df_with_indicators)
                    st.subheader("Support & Resistance Levels")
                    cols = st.columns(5)
                    cols[0].metric("Support", f"₹{sr_levels['support']:,.2f}")
                    cols[1].metric("S1", f"₹{sr_levels['s1']:,.2f}")
                    cols[2].metric("Pivot", f"₹{sr_levels['pivot']:,.2f}")
                    cols[3].metric("R1", f"₹{sr_levels['r1']:,.2f}")
                    cols[4].metric("Resistance", f"₹{sr_levels['resistance']:,.2f}")
                else:
                    st.warning("Could not fetch historical data for technical analysis.")

            with tab2:
                # Prediction
                st.subheader("1-Year Price Prediction")

                with st.spinner("Training prediction model..."):
                    pred_data = get_stock_data_for_prediction(selected_stock, years=5)

                    if pred_data is not None and len(pred_data) > 365:
                        result = predict_stock_price(pred_data, current_price, prediction_days=365)

                        if result["success"]:
                            summary = result["summary"]

                            # Prediction summary
                            col1, col2, col3 = st.columns(3)

                            with col1:
                                delta_color = "normal" if summary["price_change_pct"] >= 0 else "inverse"
                                st.metric(
                                    "Predicted Price (1Y)",
                                    f"₹{summary['predicted_price']:,.2f}",
                                    f"{summary['price_change_pct']:+.1f}%",
                                    delta_color=delta_color,
                                )

                            with col2:
                                st.metric(
                                    "Confidence Range",
                                    f"₹{summary['lower_bound']:,.0f} - ₹{summary['upper_bound']:,.0f}",
                                )

                            with col3:
                                trend = summary["trend"]
                                if "Bullish" in trend:
                                    st.success(f"📈 {trend}")
                                elif "Bearish" in trend:
                                    st.error(f"📉 {trend}")
                                else:
                                    st.info(f"📊 {trend}")

                            # Prediction chart
                            st.plotly_chart(
                                create_prediction_chart(result["forecast"], pred_data, selected_stock),
                                use_container_width=True,
                            )

                            # Monthly predictions table
                            if result.get("monthly_predictions"):
                                st.subheader("Monthly Predictions")
                                monthly_df = pd.DataFrame(result["monthly_predictions"])
                                monthly_df["date"] = pd.to_datetime(monthly_df["date"]).dt.strftime("%b %Y")
                                monthly_df["predicted"] = monthly_df["predicted"].apply(lambda x: f"₹{x:,.0f}")
                                monthly_df["range"] = monthly_df.apply(
                                    lambda r: f"₹{r['lower']:,.0f} - ₹{r['upper']:,.0f}", axis=1
                                )
                                st.dataframe(
                                    monthly_df[["date", "predicted", "range"]].rename(
                                        columns={"date": "Month", "predicted": "Predicted", "range": "Range"}
                                    ),
                                    hide_index=True,
                                )
                        else:
                            st.error(f"Prediction failed: {result.get('error', 'Unknown error')}")
                    else:
                        st.warning("Insufficient historical data for prediction (need 5+ years).")

            with tab3:
                # News & Sentiment
                st.subheader("News & Sentiment Analysis")

                with st.spinner("Fetching news..."):
                    articles = get_news_with_sentiment(selected_stock, stock_info["name"])
                    overall_sentiment = calculate_overall_sentiment(articles)

                    # Sentiment summary
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        score = overall_sentiment["score"]
                        label = overall_sentiment["label"]
                        if "Positive" in label:
                            st.success(f"📈 {label}")
                        elif "Negative" in label:
                            st.error(f"📉 {label}")
                        else:
                            st.info(f"📊 {label}")
                        st.metric("Sentiment Score", f"{score:.0f}/100")

                    with col2:
                        st.metric("Positive Articles", overall_sentiment["positive_count"])
                        st.metric("Negative Articles", overall_sentiment["negative_count"])

                    with col3:
                        st.metric("Neutral Articles", overall_sentiment["neutral_count"])
                        st.metric("Total Articles", overall_sentiment["total_articles"])

                    st.markdown("---")
                    st.subheader("Recent Headlines")

                    if articles:
                        display_news(articles)
                    else:
                        st.info("No recent news found.")

            # Save to history
            sentiment_data = calculate_overall_sentiment(get_news_with_sentiment(selected_stock, stock_info["name"]))
            add_to_history(
                selected_stock,
                stock_info["name"],
                current_price,
                tech_score if "tech_score" in dir() else 50,
                sentiment_data["score"],
            )

else:
    # Welcome screen
    st.markdown("""
    ### Welcome to NSE Stock Analyzer!

    This tool provides:
    - **Technical Analysis**: RSI, MACD, Moving Averages, Bollinger Bands
    - **Sentiment Analysis**: News-based sentiment scoring
    - **ML Predictions**: 1-year price forecasts using Prophet

    **Get started**: Search for a stock above or select from the sidebar.
    """)

    # Display some market overview
    st.subheader("🔥 Top NSE Stocks")

    cols = st.columns(5)
    for i, (symbol, name) in enumerate(list(NSE_STOCKS.items())[:5]):
        with cols[i]:
            if st.button(f"📊 {symbol}\n{name[:15]}...", key=f"main_{symbol}"):
                st.session_state.selected_stock = symbol
                st.rerun()
