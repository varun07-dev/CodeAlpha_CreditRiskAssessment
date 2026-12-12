"""CREDITWISE — Credit Risk Prediction System (V3 User-Centered Fintech Interface)."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

from src.config import (
    BILL_COLUMNS,
    EDUCATION_UI_OPTIONS,
    MARRIAGE_UI_OPTIONS,
    PAY_AMT_COLUMNS,
    PAY_STATUS_COLUMNS,
    RESULTS_DIR,
    SEX_LABELS,
)
from src.predict import predict_default_risk

st.set_page_config(
    page_title="CREDITWISE — Credit Risk Assessment",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }
    .cw-hero {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
        color: #F8FAFC;
        padding: 2rem 2.25rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        border: 1px solid #334155;
    }
    .cw-hero-brand {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #93C5FD;
        margin-bottom: 0.4rem;
    }
    .cw-hero h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.25;
    }
    .cw-hero p {
        margin: 0.65rem 0 0 0;
        font-size: 1.02rem;
        color: #CBD5E1;
        max-width: 720px;
        line-height: 1.55;
    }
    .cw-step-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem 1.35rem;
        height: 100%;
    }
    .cw-step-num {
        display: inline-block;
        background-color: #1E3A5F;
        color: #FFFFFF;
        font-size: 0.8rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .cw-step-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }
    .cw-step-desc {
        font-size: 0.92rem;
        color: #475569;
        line-height: 1.5;
    }
    .cw-result-box {
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        border: 1px solid #E2E8F0;
        background-color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .cw-class-high {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        color: #991B1B;
        padding: 1rem 1.25rem;
        border-radius: 10px;
    }
    .cw-class-low {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #065F46;
        padding: 1rem 1.25rem;
        border-radius: 10px;
    }
    .cw-explain-box {
        background-color: #F8FAFC;
        border-left: 4px solid #2563EB;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        color: #1E293B;
        font-size: 0.95rem;
        line-height: 1.6;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

NAV_OPTIONS = ["Home", "Check Credit Risk", "About & Model Information"]

FRIENDLY_PAY_STATUS_LABELS = {
    -2: "No consumption / no applicable payment status",
    -1: "Paid the full bill on time",
    0: "Revolving credit used (no recorded payment-delay code)",
    1: "Payment delayed by 1 month",
    2: "Payment delayed by 2 months",
    3: "Payment delayed by 3 months",
    4: "Payment delayed by 4 months",
    5: "Payment delayed by 5 months",
    6: "Payment delayed by 6 months",
    7: "Payment delayed by 7 months",
    8: "Payment delayed by 8 months",
    9: "Payment delayed by 9 months or more",
}

FRIENDLY_PAY_LABELS = {
    "PAY_0": "Month 1 — September (Most recent)",
    "PAY_2": "Month 2 — August",
    "PAY_3": "Month 3 — July",
    "PAY_4": "Month 4 — June",
    "PAY_5": "Month 5 — May",
    "PAY_6": "Month 6 — April (Earliest)",
}

FRIENDLY_BILL_LABELS = {
    "BILL_AMT1": "Month 1 — September (Most recent) (NT$)",
    "BILL_AMT2": "Month 2 — August (NT$)",
    "BILL_AMT3": "Month 3 — July (NT$)",
    "BILL_AMT4": "Month 4 — June (NT$)",
    "BILL_AMT5": "Month 5 — May (NT$)",
    "BILL_AMT6": "Month 6 — April (Earliest) (NT$)",
}

FRIENDLY_PAY_AMT_LABELS = {
    "PAY_AMT1": "Month 1 — September (Most recent) (NT$)",
    "PAY_AMT2": "Month 2 — August (NT$)",
    "PAY_AMT3": "Month 3 — July (NT$)",
    "PAY_AMT4": "Month 4 — June (NT$)",
    "PAY_AMT5": "Month 5 — May (NT$)",
    "PAY_AMT6": "Month 6 — April (Earliest) (NT$)",
}

FRIENDLY_DRIVER_NAMES = {
    "LIMIT_BAL": "Credit limit (NT$)",
    "SEX": "Gender",
    "EDUCATION": "Education level",
    "MARRIAGE": "Marital status",
    "AGE": "Age (years)",
    "PAY_0": "Repayment status — Month 1 (September)",
    "PAY_2": "Repayment status — Month 2 (August)",
    "PAY_3": "Repayment status — Month 3 (July)",
    "PAY_4": "Repayment status — Month 4 (June)",
    "PAY_5": "Repayment status — Month 5 (May)",
    "PAY_6": "Repayment status — Month 6 (April)",
    "BILL_AMT1": "Bill statement — Month 1 (September)",
    "BILL_AMT2": "Bill statement — Month 2 (August)",
    "BILL_AMT3": "Bill statement — Month 3 (July)",
    "BILL_AMT4": "Bill statement — Month 4 (June)",
    "BILL_AMT5": "Bill statement — Month 5 (May)",
    "BILL_AMT6": "Bill statement — Month 6 (April)",
    "PAY_AMT1": "Payment amount — Month 1 (September)",
    "PAY_AMT2": "Payment amount — Month 2 (August)",
    "PAY_AMT3": "Payment amount — Month 3 (July)",
    "PAY_AMT4": "Payment amount — Month 4 (June)",
    "PAY_AMT5": "Payment amount — Month 5 (May)",
    "PAY_AMT6": "Payment amount — Month 6 (April)",
}

EXAMPLE_PROFILES: Dict[str, Optional[Dict[str, Any]]] = {
    "Blank Form (Enter Manually)": None,
    "Example Profile: Consistent On-Time Payer (Synthetic Test)": {
        "LIMIT_BAL": 250_000,
        "SEX": 2,
        "EDUCATION": 1,
        "MARRIAGE": 2,
        "AGE": 34,
        "PAY_0": -1,
        "PAY_2": -1,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -1,
        "PAY_6": -1,
        "BILL_AMT1": 12_000,
        "BILL_AMT2": 10_000,
        "BILL_AMT3": 9_500,
        "BILL_AMT4": 8_000,
        "BILL_AMT5": 11_000,
        "BILL_AMT6": 9_000,
        "PAY_AMT1": 12_000,
        "PAY_AMT2": 10_000,
        "PAY_AMT3": 9_500,
        "PAY_AMT4": 8_000,
        "PAY_AMT5": 11_000,
        "PAY_AMT6": 9_000,
    },
    "Example Profile: Repeated Late Payments (Synthetic Test)": {
        "LIMIT_BAL": 30_000,
        "SEX": 1,
        "EDUCATION": 3,
        "MARRIAGE": 1,
        "AGE": 28,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": 3,
        "PAY_4": 2,
        "PAY_5": 2,
        "PAY_6": 2,
        "BILL_AMT1": 29_500,
        "BILL_AMT2": 29_000,
        "BILL_AMT3": 28_500,
        "BILL_AMT4": 28_000,
        "BILL_AMT5": 27_500,
        "BILL_AMT6": 27_000,
        "PAY_AMT1": 0,
        "PAY_AMT2": 0,
        "PAY_AMT3": 500,
        "PAY_AMT4": 0,
        "PAY_AMT5": 500,
        "PAY_AMT6": 0,
    },
}

FORM_FIELD_KEYS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *PAY_STATUS_COLUMNS,
    *BILL_COLUMNS,
    *PAY_AMT_COLUMNS,
]


@st.cache_data
def load_json_artifact(filename: str) -> Dict[str, Any]:
    path = RESULTS_DIR / filename
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv_artifact(filename: str) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def show_image_if_exists(filename: str, caption: str) -> None:
    path = RESULTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Chart file '{filename}' is missing from results/.")


def _apply_example_profile() -> None:
    choice = st.session_state.get("example_profile_selector", "Blank Form (Enter Manually)")
    profile = EXAMPLE_PROFILES.get(choice)
    for field in FORM_FIELD_KEYS:
        st.session_state[f"cw_{field}"] = None if profile is None else profile[field]


def _init_form_state() -> None:
    if "cw_form_initialized" not in st.session_state:
        for field in FORM_FIELD_KEYS:
            st.session_state[f"cw_{field}"] = None
        st.session_state["cw_form_initialized"] = True


def _go_to_check_risk() -> None:
    st.session_state["nav_section"] = "Check Credit Risk"


def render_home() -> None:
    st.markdown(
        """
        <div class="cw-hero">
            <div class="cw-hero-brand">CREDITWISE</div>
            <h1>Understand Credit-Card Default Risk Clearly</h1>
            <p>
                CREDITWISE helps evaluate whether a credit-card account shows signs of payment
                difficulty in the upcoming month, turning financial history into a clear probability
                estimate and plain-English summary.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col, info_col = st.columns([1.15, 2.2])
    with cta_col:
        st.button(
            "Check Credit Risk",
            type="primary",
            width="stretch",
            key="home_cta_check",
            on_click=_go_to_check_risk,
        )
    with info_col:
        st.caption(
            "No machine-learning or finance background needed. Enter the customer's details or "
            "load a clearly labeled synthetic example profile on the next screen."
        )

    st.write("")
    st.subheader("What This Application Does")
    st.write(
        "Using historical credit-card repayment patterns, CREDITWISE looks at credit limits, "
        "recent payment timeliness, monthly bill balances, and actual payments made to estimate "
        "the likelihood of a missed payment next month."
    )

    st.write("")
    st.subheader("How It Works in Three Simple Steps")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="cw-step-card">
                <div class="cw-step-num">Step 1</div>
                <div class="cw-step-title">Enter customer information</div>
                <div class="cw-step-desc">
                    Provide basic profile details, 6 months of repayment status, bill statements,
                    and payments made (in NT$).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="cw-step-card">
                <div class="cw-step-num">Step 2</div>
                <div class="cw-step-title">Analyze the financial profile</div>
                <div class="cw-step-desc">
                    Our calibrated scoring model checks credit usage, payment consistency, and
                    how much of recent bills have been paid down.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="cw-step-card">
                <div class="cw-step-num">Step 3</div>
                <div class="cw-step-title">View the estimated risk</div>
                <div class="cw-step-desc">
                    See the estimated probability of default separately from the risk classification
                    and read a plain-English explanation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.info(
        "Educational project only: CREDITWISE uses a historical 2005 Taiwan credit-card dataset "
        "(NT$) and is not a live bank lending or credit-approval system."
    )


def render_check_credit_risk() -> None:
    _init_form_state()

    st.title("Check Credit Risk")
    st.write(
        "Fill in the customer's financial details below (amounts in **New Taiwan Dollars, NT$**), "
        "or load a synthetic test example to explore how the assessment works."
    )

    st.selectbox(
        "Example profiles (optional synthetic test data)",
        options=list(EXAMPLE_PROFILES.keys()),
        key="example_profile_selector",
        on_change=_apply_example_profile,
        help=(
            "These presets contain synthetic example values solely for testing the interface. "
            "Select 'Blank Form' to enter every value manually."
        ),
    )

    with st.expander("Quick Guide: Key Terms (Optional)"):
        st.markdown(
            """
            - **Credit limit:** Maximum amount the bank allows a customer to borrow using the card.
            - **Repayment history:** A record of how the customer paid previous credit-card bills.
            - **Bill statement:** The amount owed according to a monthly credit-card statement.
            - **Payment amount:** The amount the customer actually paid.
            - **Default:** Failure to meet a required debt repayment obligation.
            - **Default probability:** The model's estimated likelihood of the default class.
            """
        )

    pay_options = list(FRIENDLY_PAY_STATUS_LABELS.keys())
    edu_options = list(EDUCATION_UI_OPTIONS.keys())
    mar_options = list(MARRIAGE_UI_OPTIONS.keys())

    with st.form("creditwise_risk_form"):
        st.subheader("1. Customer Information")
        c1, c2, c3 = st.columns(3)
        with c1:
            limit_bal = st.number_input(
                "Credit limit (NT$)",
                min_value=10_000,
                max_value=1_000_000,
                step=10_000,
                key="cw_LIMIT_BAL",
                placeholder="e.g. 140000",
                help="Maximum amount the bank allows a customer to borrow using the card (NT$10,000 to NT$1,000,000).",
            )
        with c2:
            age = st.number_input(
                "Age (years)",
                min_value=21,
                max_value=100,
                step=1,
                key="cw_AGE",
                placeholder="e.g. 34",
                help="Customer's age in years (permitted range: 21 to 100).",
            )
        with c3:
            sex = st.selectbox(
                "Gender",
                options=[1, 2],
                key="cw_SEX",
                placeholder="Select gender...",
                format_func=lambda x: SEX_LABELS[x],
                help="Required input from the original historical dataset.",
            )

        c4, c5 = st.columns(2)
        with c4:
            education = st.selectbox(
                "Education level",
                options=edu_options,
                key="cw_EDUCATION",
                placeholder="Select education level...",
                format_func=lambda x: EDUCATION_UI_OPTIONS[x],
                help="Highest completed education level.",
            )
        with c5:
            marriage = st.selectbox(
                "Marital status",
                options=mar_options,
                key="cw_MARRIAGE",
                placeholder="Select marital status...",
                format_func=lambda x: MARRIAGE_UI_OPTIONS[x],
                help="Customer's marital status.",
            )

        st.divider()
        st.subheader("2. Repayment History (Month 1 to Month 6)")
        st.caption(
            "These choices describe how the customer's credit-card payments were recorded over each month. "
            "Select the option that best matches the recorded repayment status."
        )
        pay_values: Dict[str, Optional[int]] = {}
        for start in range(0, len(PAY_STATUS_COLUMNS), 2):
            row_cols = st.columns(2)
            for offset, col_name in enumerate(PAY_STATUS_COLUMNS[start : start + 2]):
                with row_cols[offset]:
                    pay_values[col_name] = st.selectbox(
                        FRIENDLY_PAY_LABELS[col_name],
                        options=pay_options,
                        key=f"cw_{col_name}",
                        placeholder="Select repayment status...",
                        format_func=lambda x: FRIENDLY_PAY_STATUS_LABELS[x],
                        help="A record of how the customer paid previous credit-card bills for that month.",
                    )

        st.divider()
        st.subheader("3. Billing Information (NT$)")

        st.markdown("**Previous Bill Statement Amounts (NT$)**")
        st.caption(
            "How much money the customer owed according to each monthly credit-card statement. "
            "Negative amounts are permitted and represent account credits or overpayments."
        )
        bill_values: Dict[str, Optional[int]] = {}
        for start in range(0, len(BILL_COLUMNS), 3):
            row_cols = st.columns(3)
            for offset, col_name in enumerate(BILL_COLUMNS[start : start + 3]):
                with row_cols[offset]:
                    bill_values[col_name] = st.number_input(
                        FRIENDLY_BILL_LABELS[col_name],
                        min_value=-500_000,
                        max_value=5_000_000,
                        step=1_000,
                        key=f"cw_{col_name}",
                        placeholder="e.g. 15000",
                        help="The amount owed according to that monthly credit-card statement in NT$ (-500,000 to 5,000,000).",
                    )

        st.markdown("**Previous Payment Amounts (NT$)**")
        st.caption(
            "How much money the customer actually paid during each month. "
            "Example: If the bill is NT$15,000 and the customer pays NT$2,000, the payment amount is NT$2,000. "
            "It does not necessarily mean the customer missed the due date."
        )
        pay_amt_values: Dict[str, Optional[int]] = {}
        for start in range(0, len(PAY_AMT_COLUMNS), 3):
            row_cols = st.columns(3)
            for offset, col_name in enumerate(PAY_AMT_COLUMNS[start : start + 3]):
                with row_cols[offset]:
                    pay_amt_values[col_name] = st.number_input(
                        FRIENDLY_PAY_AMT_LABELS[col_name],
                        min_value=0,
                        max_value=5_000_000,
                        step=500,
                        key=f"cw_{col_name}",
                        placeholder="e.g. 2000",
                        help="The amount the customer actually paid in that month in NT$ (0 to 5,000,000).",
                    )

        submitted = st.form_submit_button(
            "Estimate Credit Risk",
            type="primary",
            width="stretch",
        )

    if submitted:
        raw_payload = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
            **pay_values,
            **bill_values,
            **pay_amt_values,
        }

        missing_friendly: List[str] = []
        friendly_lookup = {
            "LIMIT_BAL": "Credit limit (NT$)",
            "SEX": "Gender",
            "EDUCATION": "Education level",
            "MARRIAGE": "Marital status",
            "AGE": "Age (years)",
            **FRIENDLY_PAY_LABELS,
            **FRIENDLY_BILL_LABELS,
            **FRIENDLY_PAY_AMT_LABELS,
        }
        for field_key, val in raw_payload.items():
            if val is None:
                missing_friendly.append(friendly_lookup[field_key])

        if missing_friendly:
            st.error(
                "Please complete all required fields before estimating credit risk. "
                f"Missing ({len(missing_friendly)}): {', '.join(missing_friendly[:6])}"
                + ("..." if len(missing_friendly) > 6 else ".")
            )
            return

        try:
            result = predict_default_risk(raw_payload)
        except ValueError as exc:
            st.error(f"Invalid input provided: {exc}")
            return
        except Exception as exc:
            st.error(f"Unable to generate an estimate right now: {exc}")
            return

        prob = float(result["default_probability"])
        prob_pct = prob * 100.0
        comp_pct = 100.0 - prob_pct
        threshold = float(result["threshold"])
        thresh_pct_val = threshold * 100.0
        thresh_str = (
            f"{thresh_pct_val:.0f}%"
            if abs(thresh_pct_val - round(thresh_pct_val)) < 1e-9
            else f"{thresh_pct_val:.2f}%"
        )
        pred_class = int(result["predicted_class"])
        class_display = (
            "Higher estimated default risk — Class 1"
            if pred_class == 1
            else "Lower estimated default risk — Class 0"
        )

        st.divider()
        st.subheader("Credit Risk Assessment Result")

        col_prob, col_class, col_thresh = st.columns(3)
        with col_prob:
            st.markdown('<div class="cw-result-box">', unsafe_allow_html=True)
            st.metric(
                "Estimated default probability",
                f"{prob_pct:.2f}%",
                help="The model's estimated likelihood of the default class (failure to meet a required debt repayment obligation).",
            )
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(
                "The model's estimated probability that the customer will default, based on the information entered."
            )
            st.caption(
                f"Complementary probability of non-default: {comp_pct:.2f}%. "
                "This is the model's complementary probability. It is not a guarantee that the customer will repay."
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with col_class:
            box_class = "cw-class-high" if pred_class == 1 else "cw-class-low"
            st.markdown(
                f"""
                <div class="{box_class}">
                    <div style="font-size:0.85rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;">
                        Predicted Risk Classification
                    </div>
                    <div style="font-size:1.3rem; font-weight:700; margin:0.4rem 0;">
                        {class_display}
                    </div>
                    <div style="font-size:0.9rem;">
                        Derived by comparing the estimated default probability against the classification threshold.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_thresh:
            st.markdown(
                f"""
                <div class="cw-result-box">
                    <div style="font-size:0.85rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; color:#475569;">
                        Classification Threshold
                    </div>
                    <div style="font-size:1.35rem; font-weight:700; color:#0F172A; margin:0.4rem 0;">
                        Classification threshold: {thresh_str}
                    </div>
                    <div style="font-size:0.9rem; color:#334155; line-height:1.5;">
                        If the estimated default probability is at least {thresh_str}, the model classifies the profile as higher estimated default risk.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        comparison_phrase = (
            f"is at least {thresh_str}, so the model classifies the profile as <strong>{class_display}</strong>"
            if pred_class == 1
            else f"is below {thresh_str}, so the model classifies the profile as <strong>{class_display}</strong>"
        )
        st.markdown(
            f"""
            <div class="cw-explain-box">
                <strong>Plain-English Summary</strong><br/>
                The model estimates the likelihood of credit-card default based on the financial information provided.
                Here, the estimated default probability is <strong>{prob_pct:.2f}%</strong>, which {comparison_phrase}.
                <br/><br/>
                <strong>Important:</strong> This probability is a statistical machine-learning estimate,
                <strong>not</strong> a guaranteed outcome or financial certainty.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        with st.expander("View Financial Snapshot & Key Contributing Factors"):
            ind = result["financial_indicators"]
            f1, f2, f3 = st.columns(3)
            f1.metric("Latest credit limit usage", f"{ind['latest_utilization_pct']:.1f}%")
            f2.metric("Payments vs. bills (6 months)", f"{ind['total_pay_to_bill_pct']:.1f}%")
            f3.metric("Months with delayed payment", f"{ind['delayed_months_count']} of 6")

            st.caption(
                "The chart below shows which inputs had the largest effect on this estimate compared with a typical customer profile."
            )
            drivers_df = pd.DataFrame(result["top_drivers"])
            drivers_df["friendly_label"] = drivers_df["feature"].map(
                lambda x: FRIENDLY_DRIVER_NAMES.get(x, x)
            )
            chart = (
                alt.Chart(drivers_df)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "probability_impact_pp:Q",
                        title="Effect on estimated default probability (percentage points)",
                    ),
                    y=alt.Y("friendly_label:N", sort="-x", title=""),
                    color=alt.condition(
                        alt.datum.probability_impact_pp > 0,
                        alt.value("#DC2626"),
                        alt.value("#2563EB"),
                    ),
                    tooltip=[
                        alt.Tooltip("friendly_label:N", title="Input"),
                        alt.Tooltip("probability_impact_pp:Q", title="Effect (pp)", format="+.2f"),
                    ],
                )
                .properties(height=230)
            )
            st.altair_chart(chart, width="stretch")


def render_about_and_model_info(eval_summary: Dict[str, Any], ds_summary: Dict[str, Any]) -> None:
    st.title("About & Model Information")
    st.write(
        "CREDITWISE estimates next-month credit-card default risk using patterns learned from "
        "30,000 historical Taiwan credit-card accounts (UCI Default of Credit Card Clients dataset)."
    )

    if eval_summary:
        sel_name = eval_summary["selected_model"]
        sel_m = next(m for m in eval_summary["v2_models"] if m["Model"] == sel_name)
        total_test = sel_m["TN"] + sel_m["FP"] + sel_m["FN"] + sel_m["TP"]
        total_actual_defaults = sel_m["TP"] + sel_m["FN"]
        total_incorrect = sel_m["FP"] + sel_m["FN"]

        st.subheader("How Well the Selected Model Performs (Plain-English Summary)")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="cw-step-card">
                    <div class="cw-step-title">Distinguishing Risk Levels</div>
                    <div class="cw-step-desc">
                        The selected <strong>{sel_name}</strong> model achieves a ranking score (ROC-AUC) of
                        <strong>{sel_m['ROC_AUC']:.2f}</strong> out of 1.00 — meaning that in roughly
                        <strong>{sel_m['ROC_AUC'] * 100:.0f}%</strong> of random pairs, it assigns a higher
                        default probability to a defaulting account than to a non-defaulting one.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="cw-step-card">
                    <div class="cw-step-title">Identifying Actual Defaults</div>
                    <div class="cw-step-desc">
                        At its configured threshold of <strong>{sel_m['Selected_Threshold'] * 100:.0f}%</strong>,
                        the model correctly identifies <strong>{sel_m['TP']:,} of {total_actual_defaults:,}</strong>
                        actual default cases in the {total_test:,}-account test set
                        (<strong>{sel_m['Recall'] * 100:.1f}%</strong> recall).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="cw-step-card">
                    <div class="cw-step-title">Incorrect Predictions</div>
                    <div class="cw-step-desc">
                        Overall, <strong>{sel_m['Accuracy'] * 100:.2f}%</strong> of test predictions match the actual
                        outcome. Out of {total_test:,} accounts, it made <strong>{total_incorrect:,}</strong> errors:
                        <strong>{sel_m['FP']:,}</strong> false alarms and <strong>{sel_m['FN']:,}</strong> missed defaults.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.subheader("Limitations & Responsible Use")
    st.markdown(
        """
        - **Educational Purpose Only:** CREDITWISE is an academic demonstration and must not be used for real-world credit approval, pricing, or lending decisions.
        - **Historical Dataset Scope:** The underlying data covers Taiwan credit-card holders in April–September 2005 (in NT$) and does not reflect modern borrower behavior or other countries.
        - **Missing Financial Context:** The dataset does not include verified income, employment history, external credit bureau scores, or total household debt.
        - **Fairness Considerations:** Demographic attributes (`Gender`, `Age`, `Education`, `Marital status`) are kept only to match the original benchmark dataset; regulated credit systems restrict demographic variables and require formal fairness audits.
        """
    )

    st.write("")
    with st.expander("Technical Model Evaluation (Verified Saved Results)"):
        v2_df = load_csv_artifact("v2_model_comparison.csv")
        v1_df = load_csv_artifact("v1_baseline_verified_metrics.csv")
        thresh_df = load_csv_artifact("v2_threshold_sensitivity.csv")

        if not eval_summary or v2_df.empty:
            st.warning("Saved evaluation artifacts are missing from results/.")
            return

        sel_name = eval_summary["selected_model"]
        sel_m = next(m for m in eval_summary["v2_models"] if m["Model"] == sel_name)
        split_info = eval_summary["split_protocol"]

        st.markdown(
            f"**Selected Deployment Model:** `{sel_name}` | "
            f"**Calibration:** `{sel_m['Calibration']}` | "
            f"**Decision Threshold:** `{sel_m['Selected_Threshold']:.2f}` | "
            f"**Split Protocol:** `{split_info['method']}` "
            f"(`{split_info['train_rows']:,}` train / `{split_info['test_rows']:,}` test, "
            f"`{split_info['train_test_feature_overlap']}` overlapping feature profiles)"
        )

        st.markdown("#### V2 Test Set Comparison (N = 6,000, Prevalence = 22.12%)")
        tech_cols = [
            "Model",
            "Calibration",
            "Selected_Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "PR_AUC",
            "Brier_Score",
            "Log_Loss",
            "Mean_Pred_Prob",
            "TN",
            "FP",
            "FN",
            "TP",
        ]
        st.dataframe(
            v2_df[tech_cols].style.format(
                {
                    "Selected_Threshold": "{:.2f}",
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1_Score": "{:.4f}",
                    "ROC_AUC": "{:.4f}",
                    "PR_AUC": "{:.4f}",
                    "Brier_Score": "{:.4f}",
                    "Log_Loss": "{:.4f}",
                    "Mean_Pred_Prob": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        if not v1_df.empty:
            st.markdown("#### Historical V1 Baseline (Preserved for Reference)")
            v1_cols = [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1_Score",
                "ROC_AUC",
                "PR_AUC",
                "Brier_Score",
                "Mean_Pred_Prob",
            ]
            st.dataframe(
                v1_df[v1_cols].style.format({c: "{:.4f}" for c in v1_cols if c != "Model"}),
                width="stretch",
                hide_index=True,
            )

        st.markdown("#### Evaluation Charts")
        c_left, c_right = st.columns(2)
        with c_left:
            show_image_if_exists("v2_roc_curves.png", "ROC Curve Comparison (Test Set)")
            show_image_if_exists("v2_calibration_curves.png", "Probability Calibration Reliability Curves")
        with c_right:
            show_image_if_exists("v2_pr_curves.png", "Precision–Recall Curve Comparison (Test Set)")
            show_image_if_exists("v2_feature_importance.png", "Top 15 Predictive Features (Permutation Importance)")

        show_image_if_exists("v2_confusion_matrices.png", "V2 Test Confusion Matrices at Selected Thresholds")
        show_image_if_exists("v2_model_comparison.png", "V2 Model Performance Comparison")

        if not thresh_df.empty:
            st.markdown("#### Decision Threshold Trade-Off Table (Selected Model)")
            st.dataframe(
                thresh_df.style.format(
                    {
                        "Threshold": "{:.2f}",
                        "Accuracy": "{:.4f}",
                        "Balanced_Accuracy": "{:.4f}",
                        "Precision": "{:.4f}",
                        "Recall": "{:.4f}",
                        "F1_Score": "{:.4f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )


def main() -> None:
    if "nav_section" not in st.session_state:
        st.session_state["nav_section"] = "Home"

    eval_summary = load_json_artifact("v2_evaluation_summary.json")
    ds_summary = load_json_artifact("v2_dataset_summary.json")

    with st.sidebar:
        st.markdown("### CREDITWISE")
        st.caption("Credit Risk Assessment Tool")
        st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            key="nav_section",
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(
            "Educational demonstration using the 2005 UCI Taiwan Credit Card dataset (NT$). "
            "Not for live financial decisions."
        )

    section = st.session_state["nav_section"]
    if section == "Home":
        render_home()
    elif section == "Check Credit Risk":
        render_check_credit_risk()
    else:
        render_about_and_model_info(eval_summary, ds_summary)


if __name__ == "__main__":
    main()
