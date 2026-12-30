
from pathlib import Path
from html import escape

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PREDICTLY — SMART PREDICTION PLATFORM
# Modern ML Dashboard
# Run: streamlit run app.py
# ============================================================

st.set_page_config(
    page_title="Predictly | ML Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "ml_capstone" / "models"

PAGES = [
    "Overview",
    "Diamond Price",
    "Penguin Species",
    "Customer Group",
]


# ============================================================
# UI DESIGN SYSTEM
# ============================================================

CSS = r"""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    color-scheme: light;
}

html, body, [data-testid="stApp"] {
    font-family: Inter, system-ui, sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: #F4F7FC;
}

[data-testid="stHeader"] {
    background: #F4F7FC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}


/* ================= SIDEBAR ================= */

[data-testid="stSidebar"] {
    background: #102A4B;
    border-right: 1px solid #173A63;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #F6FAFF !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #B8CAE0 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 12px;
    padding: 11px 12px;
    transition: background .15s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #1B426E;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #24548A;
}


/* ================= TYPOGRAPHY ================= */

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: #112D4C;
    letter-spacing: -.025em;
}

[data-testid="stMain"] [data-testid="stWidgetLabel"] p {
    color: #26435E !important;
    font-weight: 700 !important;
    font-size: .87rem;
}

[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: #60778F;
}


/* ================= FORMS ================= */

[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #DEE8F2 !important;
    border-radius: 18px !important;
    padding: 22px !important;

    box-shadow:
        0 10px 30px rgba(18, 52, 89, .035);
}


/* ================= NUMBER INPUTS ================= */

[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border-color: #CCD9E7 !important;
    color-scheme: light !important;
    border-radius: 10px !important;
}

[data-testid="stNumberInput"] input {
    color: #172F4B !important;
    -webkit-text-fill-color: #172F4B !important;

    background: #FFFFFF !important;
    opacity: 1 !important;

    font-weight: 700 !important;
    font-size: 16px !important;
}

[data-testid="stNumberInput"] input::placeholder {
    color: #75869A !important;
    -webkit-text-fill-color: #75869A !important;
}

[data-testid="stNumberInput"] button {
    background: #EAF2FA !important;
    color: #16466F !important;
}

[data-testid="stNumberInput"] button svg {
    color: #16466F !important;
}


/* ================= SELECT BOXES ================= */

[data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"] {
    color: #172F4B !important;
    -webkit-text-fill-color: #172F4B !important;
    font-weight: 700 !important;
}

[data-testid="stSelectbox"] [data-baseweb="select"] span {
    color: #172F4B !important;
    font-weight: 700 !important;
}

[data-testid="stSelectbox"] svg {
    color: #16466F !important;
}

[data-baseweb="popover"] [role="listbox"] {
    background: #FFFFFF !important;
}

[data-baseweb="popover"] [role="option"] {
    color: #172F4B !important;
    background: #FFFFFF !important;
}

[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [aria-selected="true"] {
    background: #E6F1FC !important;
    color: #103B68 !important;
}


/* ================= GRADIENT BUTTONS ================= */

[data-testid="stFormSubmitButton"] button,
[data-testid="stButton"] button {
    min-height: 48px;
    border-radius: 11px !important;

    background: linear-gradient(
        105deg,
        #0F467F,
        #1464AD 58%,
        #187DC8
    ) !important;

    border: none !important;

    box-shadow:
        0 5px 14px rgba(18, 86, 151, .17);

    color: #FFFFFF !important;

    font-size: 15px !important;
    font-weight: 800 !important;

    transition:
        background .2s ease,
        box-shadow .2s ease,
        transform .2s ease;
}

[data-testid="stFormSubmitButton"] button *,
[data-testid="stButton"] button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-weight: 800 !important;
}

[data-testid="stFormSubmitButton"] button:hover:not(:disabled),
[data-testid="stButton"] button:hover:not(:disabled) {
    background: linear-gradient(
        105deg,
        #0A345F,
        #104E89,
        #1467AD
    ) !important;

    box-shadow:
        0 7px 18px rgba(18, 86, 151, .25);

    transform: translateY(-1px);
}

[data-testid="stFormSubmitButton"] button:focus-visible,
[data-testid="stButton"] button:focus-visible {
    outline: 3px solid #74C7FF !important;
    outline-offset: 2px;
}

[data-testid="stFormSubmitButton"] button:disabled {
    background: #7D92A8 !important;
    opacity: .85;
    cursor: not-allowed;
}


/* ================= PAGE HEADER ================= */

.eyebrow {
    font-size: 11px;
    letter-spacing: .13em;
    font-weight: 800;
    color: #2375B6;
    margin-bottom: 14px;
}

.page-title {
    color: #102D4D;

    font-size: clamp(29px, 3vw, 39px);
    font-weight: 800;

    letter-spacing: -.04em;

    margin: 0 0 10px;
    line-height: 1.18;
}

.page-subtitle {
    color: #5C738B;
    font-size: 15px;
    line-height: 1.65;
    margin-bottom: 24px;
}

.topline {
    color: #698098;
    font-size: 12px;
    font-weight: 650;
    margin-bottom: 18px;
}

.topline strong {
    color: #1D6AA5;
}


/* ================= SERVICE CARDS ================= */

.info-card {
    background: #FFFFFF;
    border: 1px solid #DFE9F3;

    border-radius: 17px;
    padding: 23px;

    min-height: 200px;

    box-shadow:
        0 9px 25px rgba(24, 70, 110, .035);
}

.info-icon {
    display: inline-flex;

    align-items: center;
    justify-content: center;

    width: 44px;
    height: 44px;

    border-radius: 12px;

    background: #E9F3FC;
    color: #1A6BAC;

    font-size: 23px;
    margin-bottom: 14px;
}

.info-title {
    color: #153451;
    font-weight: 800;
    font-size: 18px;
    margin-bottom: 8px;
}

.info-body {
    color: #667D92;
    font-size: 13px;
    line-height: 1.7;
}


/* ================= RESULT PANEL ================= */

.result-shell {
    border-radius: 18px;

    background: linear-gradient(
        165deg,
        #102B4E,
        #184A7C
    );

    padding: 28px 25px;

    color: #FFFFFF;
    min-height: 263px;
}

.result-shell .small {
    color: #BDD4EB;

    font-size: 12px;
    font-weight: 750;

    letter-spacing: .09em;
}

.result-shell .big {
    color: #FFFFFF;

    font-size: clamp(28px, 3vw, 40px);
    font-weight: 800;

    margin: 20px 0 10px;

    overflow-wrap: anywhere;
}

.result-shell .hint {
    color: #D3E2F0;
    font-size: 13px;
    line-height: 1.7;
}

.result-foot {
    background: #E8F3FE;

    border: 1px solid #D1E6F8;
    border-radius: 12px;

    padding: 13px 15px;

    color: #285475;

    font-size: 12px;
    line-height: 1.6;

    margin-top: 15px;
}


/* ================= FOOTER ================= */

.footer {
    color: #8194A7;

    font-size: 12px;
    text-align: center;

    padding-top: 24px;
}


/* ================= RESPONSIVE ================= */

@media(max-width: 760px) {
    .block-container {
        padding: 1rem 1rem 2rem;
    }

    [data-testid="stForm"] {
        padding: 15px !important;
    }

    .page-title {
        font-size: 29px;
    }
}

@media(prefers-reduced-motion:reduce) {
    *,
    *::before,
    *::after {
        transition-duration: .01ms !important;
    }
}

</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource(show_spinner="Loading prediction services…")
def load_models():

    files = {
        "diamonds_model": "diamonds_model.pkl",
        "diamonds_columns": "diamonds_feature_columns.pkl",
        "penguins_model": "penguins_model.pkl",
        "penguins_columns": "penguins_feature_columns.pkl",
        "wholesale_model": "wholesale_kmeans_model.pkl",
        "wholesale_scaler": "wholesale_scaler.pkl",
        "wholesale_columns": "wholesale_feature_columns.pkl",
    }

    missing = [
        filename
        for filename in files.values()
        if not (MODEL_DIR / filename).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing saved files: " + ", ".join(missing)
        )

    # Only load trusted model files.
    return {
        key: joblib.load(MODEL_DIR / filename)
        for key, filename in files.items()
    }


# ============================================================
# SHARED UI FUNCTIONS
# ============================================================

def header(kicker, title, description):

    st.markdown(
        f'<div class="eyebrow">{escape(kicker)}</div>'
        f'<div class="page-title">{escape(title)}</div>'
        f'<div class="page-subtitle">{escape(description)}</div>',
        unsafe_allow_html=True,
    )


def result_panel(label, value=None, hint=None):

    if value is None:
        value = "Ready when you are"

        hint = hint or (
            "Complete the details and press the prediction "
            "button. Your result will appear here."
        )

    st.markdown(
        f'<div class="result-shell">'
        f'<div class="small">{escape(label.upper())}</div>'
        f'<div class="big">{escape(str(value))}</div>'
        f'<div class="hint">{escape(str(hint or "Prediction generated by the saved machine learning model."))}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="result-foot">'
        '✦ Predictions are estimates, not guarantees. '
        'Use them for exploration and learning.'
        '</div>',
        unsafe_allow_html=True,
    )


def nav(to):
    st.session_state["page"] = to


# ============================================================
# FEATURE ENCODING
# ============================================================

def encoded_frame(saved_columns, numeric, categorical):
    """
    Build the input DataFrame using the model's saved
    feature columns.

    Supports one-hot encoding and one dropped
    reference category.
    """

    columns = list(saved_columns)

    if len(columns) != len(set(columns)):
        raise ValueError(
            "The model feature list contains duplicate columns."
        )

    frame = pd.DataFrame(
        0.0,
        index=[0],
        columns=columns,
    )

    for name, value in numeric.items():

        if name not in columns:
            raise ValueError(
                f"Required numeric feature is missing: {name}"
            )

        frame.at[0, name] = float(value)

    for prefix, selected, choices in categorical:

        target = f"{prefix}_{selected}"

        matching = [
            column
            for column in columns
            if column.lower() == target.lower()
        ]

        if len(matching) == 1:
            frame.at[0, matching[0]] = 1.0
            continue

        available = [
            choice
            for choice in choices
            if any(
                column.lower() == f"{prefix}_{choice}".lower()
                for column in columns
            )
        ]

        absent = [
            choice
            for choice in choices
            if choice not in available
        ]

        if (
            available
            and len(absent) == 1
            and absent[0] == selected
        ):
            continue

        raise ValueError(
            f"Categorical feature does not match saved columns: {target}"
        )

    return frame


# ============================================================
# INITIALIZE MODELS
# ============================================================

try:
    models = load_models()
    models_ready = True

except Exception as exc:
    models = {}
    models_ready = False
    model_error = str(exc)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("# ✦ predictly")

    st.caption("MACHINE LEARNING STUDIO")

    st.divider()

    st.caption("WORKSPACE")

    page = st.radio(
        "Navigate",
        PAGES,
        key="page",
        label_visibility="collapsed",
    )

    st.divider()

    if models_ready:
        st.markdown("**● Models ready**")
    else:
        st.markdown("**● Models unavailable**")

    st.caption("Built for exploration")


# ============================================================
# TOP BAR
# ============================================================

st.markdown(
    f'<div class="topline">'
    f'Workspace &nbsp;/&nbsp; '
    f'<strong>{escape(page)}</strong>'
    f' &nbsp;&nbsp; · &nbsp;&nbsp; Smart Prediction Platform'
    f'</div>',
    unsafe_allow_html=True,
)

if not models_ready:

    st.error(
        "The prediction models could not be loaded. "
        "Check ml_capstone/models/."
    )

    with st.expander("Show loading details"):
        st.code(model_error)


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":

    header(
        "YOUR MACHINE LEARNING WORKSPACE",
        "Make smarter predictions.",
        "Three practical machine-learning experiences "
        "in one simple, thoughtfully designed workspace.",
    )

    st.markdown("### Choose a prediction service")

    columns = st.columns(3, gap="large")

    cards = [
        (
            "◇",
            "Diamond Price",
            "Estimate diamond prices from weight, "
            "dimensions and quality specifications.",
            "Open price estimator",
        ),
        (
            "◉",
            "Penguin Species",
            "Classify species using physical "
            "characteristics and island information.",
            "Open species predictor",
        ),
        (
            "▦",
            "Customer Group",
            "Find the closest wholesale customer segment "
            "based on annual spending.",
            "Open segmentation",
        ),
    ]

    for column, (icon, title, description, action) in zip(
        columns, cards
    ):

        with column:

            st.markdown(
                f'<div class="info-card">'
                f'<div class="info-icon">{escape(icon)}</div>'
                f'<div class="info-title">{escape(title)}</div>'
                f'<div class="info-body">{escape(description)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.button(
                action,
                key=f"open_{title}",
                use_container_width=True,
                on_click=nav,
                args=(title,),
            )

    st.write("")

    if models_ready:
        st.success(
            "All three prediction services are available."
        )

    st.info(
        "Select a service above or use the "
        "left navigation to begin."
    )


# ============================================================
# PAGE 2 — DIAMOND PRICE
# ============================================================

elif page == "Diamond Price":

    header(
        "REGRESSION MODEL · 01 / 03",
        "Diamond price estimator",
        "Enter a diamond's dimensions and quality "
        "grades to generate a price estimate.",
    )

    left, right = st.columns(
        [1.7, 0.8],
        gap="large",
    )

    with left:

        with st.form("diamond_form", border=True):

            st.markdown("### Diamond specifications")

            st.caption(
                "Provide measurements in millimeters "
                "where indicated."
            )

            a, b, c = st.columns(3, gap="medium")

            with a:

                carat = st.number_input(
                    "Carat Weight",
                    min_value=0.01,
                    value=0.29,
                    step=0.01,
                    format="%.2f",
                )

                depth = st.number_input(
                    "Depth (%)",
                    min_value=1.0,
                    value=62.4,
                    step=0.1,
                    format="%.2f",
                )

            with b:

                table = st.number_input(
                    "Table (%)",
                    min_value=1.0,
                    value=58.0,
                    step=0.1,
                    format="%.2f",
                )

                length = st.number_input(
                    "Length (mm)",
                    min_value=0.01,
                    value=4.20,
                    step=0.01,
                    format="%.2f",
                )

            with c:

                width = st.number_input(
                    "Width (mm)",
                    min_value=0.01,
                    value=4.23,
                    step=0.01,
                    format="%.2f",
                )

                height = st.number_input(
                    "Height (mm)",
                    min_value=0.01,
                    value=2.63,
                    step=0.01,
                    format="%.2f",
                )

            st.markdown("### Quality grades")

            a, b, c = st.columns(3, gap="medium")

            cuts = [
                "Fair",
                "Good",
                "Very Good",
                "Premium",
                "Ideal",
            ]

            colors = list("DEFGHIJ")

            clarities = [
                "I1",
                "SI2",
                "SI1",
                "VS2",
                "VS1",
                "VVS2",
                "VVS1",
                "IF",
            ]

            with a:

                cut = st.selectbox(
                    "Cut Quality",
                    cuts,
                    index=3,
                )

            with b:

                color = st.selectbox(
                    "Color Grade",
                    colors,
                    index=5,
                )

            with c:

                clarity = st.selectbox(
                    "Clarity Grade",
                    clarities,
                    index=3,
                )

            submitted = st.form_submit_button(
                "Estimate diamond price",
                use_container_width=True,
                disabled=not models_ready,
            )

    if submitted and models_ready:

        try:

            numeric = {
                "carat": carat,
                "depth": depth,
                "table": table,
                "x": length,
                "y": width,
                "z": height,
            }

            categorical = [
                ("cut", cut, cuts),
                ("color", color, colors),
                ("clarity", clarity, clarities),
            ]

            frame = encoded_frame(
                models["diamonds_columns"],
                numeric,
                categorical,
            )

            prediction = float(
                models["diamonds_model"].predict(frame)[0]
            )

            if not np.isfinite(prediction) or prediction < 0:
                raise ValueError(
                    "The model returned an invalid or "
                    "negative price. Review the model."
                )

            st.session_state["diamond_result"] = (
                f"${prediction:,.2f}"
            )

        except Exception as exc:

            st.session_state.pop(
                "diamond_result", None
            )
            st.error(
                f"Price estimation failed: {exc}"
            )

    with right:

        result_panel(
            "Estimated price",
            st.session_state.get("diamond_result"),
            "Model-based diamond valuation in USD, "
            "not an official appraisal.",
        )


# ============================================================
# PAGE 3 — PENGUIN SPECIES
# ============================================================

elif page == "Penguin Species":

    header(
        "CLASSIFICATION MODEL · 02 / 03",
        "Penguin species predictor",
        "Use physical measurements and habitat "
        "information to identify the most likely species.",
    )

    left, right = st.columns(
        [1.7, 0.8],
        gap="large",
    )

    with left:

        with st.form("penguin_form", border=True):

            st.markdown("### Penguin characteristics")

            a, b = st.columns(2, gap="medium")

            with a:

                bill_length = st.number_input(
                    "Bill Length (mm)",
                    min_value=1.0,
                    value=39.1,
                    step=0.1,
                )

                flipper = st.number_input(
                    "Flipper Length (mm)",
                    min_value=1,
                    value=181,
                    step=1,
                )

                islands = [
                    "Biscoe",
                    "Dream",
                    "Torgersen",
                ]

                island = st.selectbox(
                    "Island",
                    islands,
                )

            with b:

                bill_depth = st.number_input(
                    "Bill Depth (mm)",
                    min_value=1.0,
                    value=18.7,
                    step=0.1,
                )

                mass = st.number_input(
                    "Body Mass (g)",
                    min_value=1,
                    value=3750,
                    step=50,
                )

                sex = st.selectbox(
                    "Sex",
                    ["Female", "Male"],
                )

            submitted = st.form_submit_button(
                "Predict penguin species",
                use_container_width=True,
                disabled=not models_ready,
            )

    if submitted and models_ready:

        try:

            numeric = {
                "bill_length_mm": bill_length,
                "bill_depth_mm": bill_depth,
                "flipper_length_mm": flipper,
                "body_mass_g": mass,
            }

            categorical = [
                ("island", island, islands),
                (
                    "sex",
                    sex.upper(),
                    ["FEMALE", "MALE"],
                ),
            ]

            frame = encoded_frame(
                models["penguins_columns"],
                numeric,
                categorical,
            )

            prediction = str(
                models["penguins_model"].predict(frame)[0]
            )

            st.session_state["penguin_result"] = prediction

        except Exception as exc:

            st.session_state.pop(
                "penguin_result", None
            )
            st.error(
                f"Species prediction failed: {exc}"
            )

    with right:

        result_panel(
            "Predicted species",
            st.session_state.get("penguin_result"),
            "Predicted classification based on "
            "the saved penguin model.",
        )


# ============================================================
# PAGE 4 — CUSTOMER SEGMENTATION
# ============================================================

elif page == "Customer Group":

    header(
        "CLUSTERING MODEL · 03 / 03",
        "Customer segmentation",
        "Discover the closest wholesale customer group "
        "based on yearly spending across six categories.",
    )

    left, right = st.columns(
        [1.7, 0.8],
        gap="large",
    )

    with left:

        with st.form("wholesale_form", border=True):

            st.markdown("### Annual wholesale spending")

            st.caption(
                "Use the same currency and units "
                "as the training dataset."
            )

            a, b, c = st.columns(3, gap="medium")

            with a:

                fresh = st.number_input(
                    "Fresh",
                    min_value=0.0,
                    value=1000.0,
                    step=100.0,
                )

                frozen = st.number_input(
                    "Frozen",
                    min_value=0.0,
                    value=500.0,
                    step=100.0,
                )

            with b:

                milk = st.number_input(
                    "Milk",
                    min_value=0.0,
                    value=5000.0,
                    step=100.0,
                )

                detergents = st.number_input(
                    "Detergents & Paper",
                    min_value=0.0,
                    value=3000.0,
                    step=100.0,
                )

            with c:

                grocery = st.number_input(
                    "Grocery",
                    min_value=0.0,
                    value=8000.0,
                    step=100.0,
                )

                delicassen = st.number_input(
                    "Delicassen",
                    min_value=0.0,
                    value=500.0,
                    step=100.0,
                )

            submitted = st.form_submit_button(
                "Find customer group",
                use_container_width=True,
                disabled=not models_ready,
            )

    if submitted and models_ready:

        try:

            values = {
                "Fresh": fresh,
                "Milk": milk,
                "Grocery": grocery,
                "Frozen": frozen,
                "Detergents_Paper": detergents,
                "Delicassen": delicassen,
            }

            columns = list(
                models["wholesale_columns"]
            )

            missing = [
                name
                for name in columns
                if name not in values
            ]

            if missing:
                raise ValueError(
                    "Saved clustering model expects "
                    "unsupported features: "
                    + ", ".join(missing)
                )

            frame = pd.DataFrame(
                [[values[name] for name in columns]],
                columns=columns,
            )

            scaled = models[
                "wholesale_scaler"
            ].transform(frame)

            cluster = int(
                models["wholesale_model"]
                .predict(scaled)[0]
            )

            st.session_state["customer_result"] = (
                f"Group {cluster + 1}"
            )

        except Exception as exc:

            st.session_state.pop(
                "customer_result", None
            )
            st.error(
                f"Customer grouping failed: {exc}"
            )

    with right:

        result_panel(
            "Customer segment",
            st.session_state.get("customer_result"),
            "A cluster identifier, "
            "not a customer quality ranking.",
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer">'
    'PREDICTLY · SMART PREDICTION PLATFORM · '
    'Machine learning estimates are not guarantees.'
    '</div>',
    unsafe_allow_html=True,
)
