
import os
import json
import time
import random

import streamlit as st
import pandas as pd
import plotly.express as px
from google import genai


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Marketing Campaign Performance Reporter",
    page_icon="📊",
    layout="wide"
)

REQUIRED_COLUMNS = [
    "campaign_id",
    "channel",
    "start_date",
    "spend",
    "impressions",
    "clicks",
    "conversions"
]

GEMINI_MODEL = "gemini-3.5-flash-lite"


# ==================================================
# 2. APPLICATION HEADER
# ==================================================

st.title("📊 Marketing Campaign Performance Reporter")
st.write("AI Mini Project | AI-24")
st.caption(
    "Analyze marketing campaigns using Python, Pandas, "
    "Streamlit and Google Gemini."
)


# ==================================================
# 3. GEMINI API CONFIGURATION
# ==================================================

def get_api_key():
    """Read Gemini API key from Streamlit secrets or .env."""

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
        if api_key:
            return api_key
    except Exception:
        pass

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    return os.getenv("GEMINI_API_KEY")


def generate_gemini_report(data):
    """
    Generate the complete report using one Gemini request.
    Retry temporary server errors with exponential backoff.
    """

    api_key = get_api_key()

    if not api_key:
        raise ValueError(
            "Gemini API key not found. Add GEMINI_API_KEY "
            "to .streamlit/secrets.toml."
        )

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are an expert marketing campaign analyst.

Prepare a professional marketing campaign performance report.

IMPORTANT RULES:
1. All KPI values have already been calculated by Pandas.
2. Do not calculate, modify, estimate or invent KPI values.
3. Use only the supplied campaign and channel data.
4. If a value is N/A, do not guess it.
5. Label budget recommendations as suggestions, not guarantees.
6. Keep the executive summary within 200 words.
7. Use clear headings and bullet points.

Create exactly these three sections:

## 1. Executive Summary
Write an executive summary of maximum 200 words.
Mention important campaign performance observations.

## 2. Budget Shift Suggestions
Suggest possible budget shifts between marketing channels.
Explain each suggestion using the supplied KPIs.
Do not promise guaranteed results.

## 3. Five-Slide Review Outline
Create exactly five slides:
- Slide 1: Campaign Overview
- Slide 2: Overall KPI Performance
- Slide 3: Channel-wise Performance
- Slide 4: Key Findings and Insights
- Slide 5: Recommendations and Next Steps

COMPUTED CAMPAIGN DATA:
{data}
"""

    # Retry temporary errors up to 4 times.
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            if not response.text:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            return response.text.strip()

        except Exception as error:
            error_message = str(error).upper()

            temporary_error = any(
                code in error_message
                for code in [
                    "503",
                    "UNAVAILABLE",
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "502",
                    "504",
                    "INTERNAL"
                ]
            )

            if temporary_error and attempt < 3:
                wait_seconds = 2 ** (attempt + 1)

                st.warning(
                    f"Gemini is temporarily busy. "
                    f"Retrying in {wait_seconds} seconds "
                    f"(attempt {attempt + 2} of 4)."
                )

                time.sleep(wait_seconds + random.uniform(0, 1))
            else:
                raise

    raise RuntimeError(
        "Gemini is temporarily unavailable. "
        "Please try again later."
    )


# ==================================================
# 4. CSV VALIDATION
# ==================================================

def validate_csv(uploaded_df):

    if uploaded_df.empty:
        return False, "The uploaded CSV file is empty."

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in uploaded_df.columns
    ]

    if missing_columns:
        return False, (
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    df = uploaded_df[REQUIRED_COLUMNS].copy()

    for column in ["campaign_id", "channel", "start_date"]:
        df[column] = df[column].astype("string").str.strip()

    if df.isna().any().any():
        return False, "Your CSV contains missing values."

    numeric_columns = [
        "spend",
        "impressions",
        "clicks",
        "conversions"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if df[column].isna().any():
            return False, (
                f"Invalid numeric values found in {column}."
            )

        if (df[column] < 0).any():
            return False, (
                f"Negative values are not allowed in {column}."
            )

    df["start_date"] = pd.to_datetime(
        df["start_date"],
        errors="coerce"
    )

    if df["start_date"].isna().any():
        return False, "Invalid dates found in start_date."

    if (df["clicks"] > df["impressions"]).any():
        return False, "Clicks cannot exceed impressions."

    if (df["conversions"] > df["clicks"]).any():
        return False, "Conversions cannot exceed clicks."

    return True, df


# ==================================================
# 5. KPI CALCULATIONS USING PANDAS
# ==================================================

def safe_divide(numerator, denominator):

    denominator = denominator.replace(
        0,
        float("nan")
    )

    return numerator.div(denominator)


def calculate_kpis(df):

    result = df.copy()

    result["CTR (%)"] = (
        safe_divide(
            result["clicks"],
            result["impressions"]
        ) * 100
    )

    result["Conversion Rate (%)"] = (
        safe_divide(
            result["conversions"],
            result["clicks"]
        ) * 100
    )

    result["CPC (INR)"] = safe_divide(
        result["spend"],
        result["clicks"]
    )

    result["Cost Per Conversion (INR)"] = safe_divide(
        result["spend"],
        result["conversions"]
    )

    return result


# ==================================================
# 6. CHANNEL-WISE ANALYSIS
# ==================================================

def channel_analysis(df):

    result = df.groupby(
        "channel",
        as_index=False
    ).agg(
        spend=("spend", "sum"),
        impressions=("impressions", "sum"),
        clicks=("clicks", "sum"),
        conversions=("conversions", "sum")
    )

    result["CTR (%)"] = (
        safe_divide(
            result["clicks"],
            result["impressions"]
        ) * 100
    )

    result["Conversion Rate (%)"] = (
        safe_divide(
            result["conversions"],
            result["clicks"]
        ) * 100
    )

    result["CPC (INR)"] = safe_divide(
        result["spend"],
        result["clicks"]
    )

    result["Cost Per Conversion (INR)"] = safe_divide(
        result["spend"],
        result["conversions"]
    )

    return result


# ==================================================
# 7. TABLE FORMATTING
# ==================================================

def format_table(df):

    result = df.copy()

    for column in ["CTR (%)", "Conversion Rate (%)"]:

        if column in result.columns:
            result[column] = result[column].apply(
                lambda value:
                f"{value:.2f}%"
                if pd.notna(value)
                else "N/A"
            )

    for column in [
        "CPC (INR)",
        "Cost Per Conversion (INR)"
    ]:

        if column in result.columns:
            result[column] = result[column].apply(
                lambda value:
                f"₹{value:,.2f}"
                if pd.notna(value)
                else "N/A"
            )

    if "spend" in result.columns:
        result["spend"] = result["spend"].apply(
            lambda value: f"₹{value:,.2f}"
        )

    return result


# ==================================================
# 8. PREPARE DATA FOR GEMINI
# ==================================================

def prepare_ai_data(kpis, channels):

    campaign_columns = [
        "campaign_id",
        "channel",
        "spend",
        "impressions",
        "clicks",
        "conversions",
        "CTR (%)",
        "Conversion Rate (%)",
        "CPC (INR)",
        "Cost Per Conversion (INR)"
    ]

    channel_columns = [
        "channel",
        "spend",
        "impressions",
        "clicks",
        "conversions",
        "CTR (%)",
        "Conversion Rate (%)",
        "CPC (INR)",
        "Cost Per Conversion (INR)"
    ]

    campaign_data = (
        kpis[campaign_columns]
        .head(100)
        .astype(object)
    )

    channel_data = (
        channels[channel_columns]
        .astype(object)
    )

    campaign_data = campaign_data.where(
        pd.notna(campaign_data),
        None
    )

    channel_data = channel_data.where(
        pd.notna(channel_data),
        None
    )

    data = {
        "campaign_kpis": campaign_data.to_dict(
            orient="records"
        ),
        "channel_kpis": channel_data.to_dict(
            orient="records"
        )
    }

    return json.dumps(
        data,
        indent=2,
        default=str
    )


# ==================================================
# 9. SIDEBAR
# ==================================================

with st.sidebar:

    st.header("📊 Campaign Reporter")

    st.write("**Project:** AI-24")
    st.write("**Technology:** Streamlit, Pandas, Gemini API")
    st.write("**Currency:** Indian Rupees (INR)")

    st.divider()

    st.subheader("Required CSV Columns")

    for column in REQUIRED_COLUMNS:
        st.write("• " + column)

    st.divider()

    st.caption(
        "AI recommendations are suggestions, "
        "not guaranteed outcomes."
    )


# ==================================================
# 10. UPLOAD DATASET
# ==================================================

st.header("1. Upload Campaign Dataset")

uploaded_file = st.file_uploader(
    "Upload your campaigns.csv file",
    type=["csv"]
)

if uploaded_file is None:

    st.info(
        "Please upload your campaigns.csv file "
        "to start the analysis."
    )

    st.stop()


try:

    raw_df = pd.read_csv(uploaded_file)

except Exception as error:

    st.error(f"Unable to read CSV file: {error}")
    st.stop()


valid, result = validate_csv(raw_df)

if not valid:

    st.error(result)
    st.stop()


df = result


if len(df) < 60:

    st.warning(
        f"Your dataset has {len(df)} rows. "
        "The project requirement is at least 60 rows."
    )

else:

    st.success(
        f"Successfully loaded {len(df)} campaign records."
    )


# ==================================================
# 11. DATASET PREVIEW
# ==================================================

st.header("2. Dataset Preview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Campaigns",
    f"{len(df):,}"
)

col2.metric(
    "Marketing Channels",
    f"{df['channel'].nunique():,}"
)

col3.metric(
    "Total Marketing Spend",
    f"₹{df['spend'].sum():,.2f}"
)

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# 12. KPI ANALYSIS
# ==================================================

st.header("3. Campaign KPI Analysis")

kpis = calculate_kpis(df)

channels = channel_analysis(df)

total_spend = df["spend"].sum()
total_impressions = df["impressions"].sum()
total_clicks = df["clicks"].sum()
total_conversions = df["conversions"].sum()

overall_ctr = (
    total_clicks / total_impressions * 100
    if total_impressions > 0
    else None
)

overall_conversion_rate = (
    total_conversions / total_clicks * 100
    if total_clicks > 0
    else None
)

overall_cpc = (
    total_spend / total_clicks
    if total_clicks > 0
    else None
)

overall_cpa = (
    total_spend / total_conversions
    if total_conversions > 0
    else None
)


def show_value(value, percent=False, currency=False):

    if value is None:
        return "N/A"

    if percent:
        return f"{value:.2f}%"

    if currency:
        return f"₹{value:,.2f}"

    return f"{value:,.2f}"


m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Overall CTR",
    show_value(overall_ctr, percent=True)
)

m2.metric(
    "Conversion Rate",
    show_value(overall_conversion_rate, percent=True)
)

m3.metric(
    "Cost Per Click",
    show_value(overall_cpc, currency=True)
)

m4.metric(
    "Cost Per Conversion",
    show_value(overall_cpa, currency=True)
)


# ==================================================
# 13. CAMPAIGN KPI TABLE
# ==================================================

st.subheader("Campaign KPI Table")

sorted_kpis = kpis.sort_values(
    "Cost Per Conversion (INR)",
    ascending=True,
    na_position="last"
)

st.dataframe(
    format_table(sorted_kpis),
    use_container_width=True,
    hide_index=True
)


# ==================================================
# 14. CHANNEL KPI TABLE
# ==================================================

st.subheader("Channel-wise KPI Table")

st.dataframe(
    format_table(channels),
    use_container_width=True,
    hide_index=True
)


# ==================================================
# 15. PERFORMANCE CHARTS
# ==================================================

st.header("4. Marketing Performance Charts")

chart1, chart2 = st.columns(2)

with chart1:

    fig1 = px.bar(
        channels,
        x="channel",
        y="spend",
        color="channel",
        title="Marketing Spend by Channel"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )


with chart2:

    fig2 = px.bar(
        channels,
        x="channel",
        y="conversions",
        color="channel",
        title="Conversions by Channel"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )


chart3, chart4 = st.columns(2)

with chart3:

    fig3 = px.bar(
        channels,
        x="channel",
        y="CTR (%)",
        color="channel",
        title="Click Through Rate by Channel"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


with chart4:

    fig4 = px.bar(
        channels,
        x="channel",
        y="Cost Per Conversion (INR)",
        color="channel",
        title="Cost Per Conversion by Channel"
    )

    st.plotly_chart(
        fig4,
        use_container_width=True
    )


# ==================================================
# 16. GEMINI AI REPORT
# ==================================================

st.header("5. Gemini AI-Powered Marketing Insights")

st.info(
    "Pandas calculates all campaign KPIs. "
    "Gemini receives the computed KPI results and writes "
    "the executive summary, budget suggestions and "
    "five-slide presentation outline."
)

st.caption(
    "One Gemini request is used to generate the complete report. "
    "Temporary server errors are retried automatically."
)


if "gemini_report" not in st.session_state:
    st.session_state["gemini_report"] = None


if st.button(
    "✨ Generate Gemini Marketing Report",
    type="primary",
    use_container_width=True
):

    try:

        ai_context = prepare_ai_data(
            kpis,
            channels
        )

        with st.spinner(
            "Gemini is preparing your marketing report..."
        ):

            generated_report = generate_gemini_report(
                ai_context
            )

        st.session_state["gemini_report"] = generated_report

        st.success(
            "Your Gemini marketing report was generated successfully!"
        )

    except Exception as error:

        st.error(
            f"Gemini API Error: {error}"
        )

        st.info(
            "If Gemini returns 503 or 429 repeatedly, "
            "wait a few minutes and try again. "
            "These errors can indicate temporary service "
            "or quota limitations."
        )


# ==================================================
# 17. DISPLAY GENERATED REPORT
# ==================================================

report = st.session_state.get("gemini_report")

if report:

    st.subheader("📝 AI-Generated Marketing Report")

    st.markdown(report)

    st.warning(
        "AI-generated budget recommendations are suggestions, "
        "not guarantees. Review them before making business decisions."
    )


# ==================================================
# 18. DOWNLOAD REPORTS
# ==================================================

st.header("6. Download Reports")

if report:

    campaign_table = format_table(
        sorted_kpis
    ).to_markdown(index=False)

    channel_table = format_table(
        channels
    ).to_markdown(index=False)

    complete_report = f"""
# Marketing Campaign Performance Report

## Project Information

Project: AI-24
Currency: INR

## Overall KPIs

- Total Spend: ₹{total_spend:,.2f}
- Total Impressions: {total_impressions:,}
- Total Clicks: {total_clicks:,}
- Total Conversions: {total_conversions:,}
- Overall CTR: {show_value(overall_ctr, percent=True)}
- Conversion Rate: {show_value(overall_conversion_rate, percent=True)}
- Cost Per Click: {show_value(overall_cpc, currency=True)}
- Cost Per Conversion: {show_value(overall_cpa, currency=True)}

## Campaign KPI Table

{campaign_table}

## Channel KPI Table

{channel_table}

## Gemini AI Report

{report}

---
All KPI calculations were performed using Pandas.
AI recommendations are suggestions, not guarantees.
"""

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "⬇️ Download Complete Marketing Report",
            data=complete_report,
            file_name="marketing_campaign_report.md",
            mime="text/markdown",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "⬇️ Download Gemini Report",
            data=report,
            file_name="gemini_marketing_insights.md",
            mime="text/markdown",
            use_container_width=True
        )

else:

    st.info(
        "Generate your Gemini report first "
        "to enable report downloads."
    )


# ==================================================
# 19. FOOTER
# ==================================================

st.divider()

st.caption(
    "Marketing Campaign Performance Reporter | AI-24 | "
    "Built using Python, Streamlit, Pandas, Plotly and Google Gemini."
)
