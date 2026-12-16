import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="AutoValue | Car Price Estimator",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "used_car_price_pipeline.pkl"
DATASET_PATH = BASE_DIR / "cardekho_dataset.csv"


# =========================================================
# MODEL LOADING + TRAINED CATEGORY LOOKUP
# =========================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "used_car_price_pipeline.pkl was not found. "
            "Place it in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)


try:
    pipeline = load_model()
except Exception as error:
    st.error(f"Could not load the prediction pipeline: {error}")
    st.stop()


def read_model_categories(model):
    """Read categories learned by the fitted OneHotEncoder."""
    try:
        preprocessor = model.named_steps["preprocessor"]
        cat_transformer = preprocessor.named_transformers_["cat"]
        encoder = cat_transformer.named_steps["encoder"]
        cat_columns = list(preprocessor.transformers_[1][2])
        return {
            col: list(values)
            for col, values in zip(cat_columns, encoder.categories_)
        }
    except (KeyError, AttributeError, IndexError, TypeError):
        return {}


MODEL_CATEGORIES = read_model_categories(pipeline)


@st.cache_data
def load_vehicle_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "cardekho_dataset.csv was not found. Place it in the same folder as app.py."
        )
    data = pd.read_csv(DATASET_PATH)
    required = {
        "car_name", "brand", "model", "fuel_type", "transmission_type",
        "seller_type", "vehicle_age", "km_driven", "mileage", "engine",
        "max_power", "seats", "selling_price"
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    data = data.drop(columns=["Unnamed: 0"], errors="ignore").drop_duplicates().copy()
    data["brand"] = data["brand"].replace({"ISUZU": "Isuzu"})
    data = data[pd.to_numeric(data["seats"], errors="coerce") > 0]
    return data


try:
    vehicle_data = load_vehicle_dataset()
    vehicle_lookup = (
        vehicle_data[["car_name", "brand", "model"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["car_name", "brand", "model"])
        .reset_index(drop=True)
    )
except Exception as error:
    st.error(f"Could not load the vehicle dataset: {error}")
    st.stop()


def category_choices(column, fallback):
    """
    Build case-insensitive display choices while retaining the exact
    original training value that the model expects.
    """
    raw_values = MODEL_CATEGORIES.get(column, fallback)
    unique = {}

    for value in raw_values:
        key = str(value).strip().casefold()
        if not key:
            continue

        # Prefer a naturally capitalized label when variants differ only
        # by casing (e.g. 'Isuzu' instead of 'ISUZU').
        current = unique.get(key)
        candidate = str(value).strip()

        def display_score(text):
            return (
                text[:1].isupper() and text[1:].islower(),
                not text.isupper(),
                len(text)
            )

        if current is None or display_score(candidate) > display_score(str(current)):
            unique[key] = value

    # Return exact values from the encoder; sorting uses strings so
    # numeric categories such as seats never cause .lower() errors.
    return sorted(unique.values(), key=lambda item: str(item).casefold())


def get_category_options(column, fallback):
    values = category_choices(column, fallback)
    return values if values else fallback

def format_indian_currency(amount):
    amount = int(round(amount))
    s = str(abs(amount))

    if len(s) <= 3:
        formatted = s
    else:
        formatted = s[-3:]
        s = s[:-3]

        while s:
            formatted = s[-2:] + "," + formatted
            s = s[:-2]

    return f"₹{'-' if amount < 0 else ''}{formatted}"


# =========================================================
# THEME
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #172b3a;
    --muted: #637487;
    --line: #e3eaf0;
    --surface: #ffffff;
    --canvas: #f5f8fa;
    --accent: #087e8b;
    --accent-dark: #06616b;
    --accent-soft: #e7f4f4;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: var(--canvas);
    color: var(--ink);
}
.block-container {
    max-width: 1440px;
    /* Extra top breathing room prevents page headings from sitting under the Streamlit toolbar. */
    padding: 3.75rem 2.2rem 3.5rem 2.2rem;
}
[data-testid="stHeader"] {
    background: rgba(245,248,250,.92);
}
[data-testid="stSidebar"] {
    background: #142b3a;
    border-right: 1px solid #203e50;
}
[data-testid="stSidebar"] * {
    color: #f2f7fa;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #c1d1dc;
}
[data-testid="stSidebar"] hr {
    border-color: #355064;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #eaf2f6 !important;
}
.brand-lockup {
    display:flex;
    align-items:center;
    gap:12px;
    padding: 7px 0 18px 0;
}
.brand-icon {
    width:42px;
    height:42px;
    border-radius:13px;
    display:flex;
    align-items:center;
    justify-content:center;
    background:#d9f0ef;
    color:#075e66;
    font-size:23px;
}
.brand-name {
    color:#ffffff;
    font-size:21px;
    font-weight:800;
    letter-spacing:-.5px;
}
.brand-caption {
    color:#a9c1ce;
    font-size:10px;
    letter-spacing:1.7px;
    font-weight:700;
}
.side-label {
    color:#8da9b8;
    font-size:10px;
    font-weight:800;
    letter-spacing:1.5px;
    text-transform:uppercase;
    margin: 13px 0 7px 0;
}
.side-note {
    color:#c1d1dc;
    font-size:12px;
    line-height:1.65;
}
.page-kicker {
    color:var(--accent);
    font-size:11px;
    font-weight:800;
    letter-spacing:1.8px;
    text-transform:uppercase;
    margin-bottom:9px;
}
.page-title {
    color:#142f40;
    font-size:34px;
    line-height:1.15;
    font-weight:800;
    letter-spacing:-1.1px;
    margin:0;
}
.page-subtitle {
    color:#607487;
    font-size:14px;
    line-height:1.65;
    margin-top:10px;
    max-width:760px;
}
.hero-panel {
    background:linear-gradient(115deg,#e5f2f2 0%,#f3f8f8 60%,#eaf2f5 100%);
    border:1px solid #d7e8e8;
    border-radius:20px;
    padding:27px 30px;
    margin-bottom:22px;
}
.top-chip {
    display:inline-block;
    padding:6px 10px;
    border-radius:30px;
    background:#ffffff;
    border:1px solid #d4e5e6;
    color:#176a72;
    font-size:11px;
    font-weight:700;
    margin-bottom:14px;
}
.metric-card {
    background:#ffffff;
    border:1px solid var(--line);
    border-radius:15px;
    padding:16px 18px;
    min-height:92px;
}
.metric-label {
    color:#6b7d8d;
    font-size:11px;
    font-weight:700;
    letter-spacing:.5px;
    text-transform:uppercase;
}
.metric-value {
    color:#18384a;
    font-size:21px;
    font-weight:800;
    margin-top:8px;
}
.section-title {
    color:#18384a;
    font-size:17px;
    font-weight:800;
    margin: 4px 0 4px 0;
}
.section-help {
    color:#708293;
    font-size:12px;
    margin-bottom:15px;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background:#ffffff;
    border:1px solid var(--line);
    border-radius:16px;
}
div[data-testid="stTextInput"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    color:#344e60 !important;
    font-weight:650 !important;
    font-size:12px !important;
}
div[data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input {
    background:#ffffff !important;
    border:1px solid #d5e0e7 !important;
    border-radius:9px !important;
    color:#193447 !important;
}
div[data-baseweb="select"] * {
    color:#193447 !important;
}
.stTextInput input::placeholder {
    color:#8a9aa7 !important;
}
/* Keep all primary actions within the teal AutoValue palette. */
div.stButton > button,
div[data-testid="stFormSubmitButton"] button {
    border-radius:10px !important;
    min-height:46px;
    font-weight:750 !important;
    border:1px solid #087e8b !important;
    background:#087e8b !important;
    color:#ffffff !important;
    box-shadow:none !important;
}
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    background:#06616b !important;
    border-color:#06616b !important;
    color:#ffffff !important;
}
div.stButton > button:focus,
div[data-testid="stFormSubmitButton"] button:focus {
    box-shadow:0 0 0 3px rgba(8,126,139,.18) !important;
    border-color:#087e8b !important;
}
/* Number-input controls should not inherit Streamlit's default red accent. */
div[data-testid="stNumberInput"] button {
    color:#087e8b !important;
    border-color:#d5e0e7 !important;
    background:#f7fbfb !important;
}
div[data-testid="stNumberInput"] button:hover {
    color:#06616b !important;
    background:#e7f4f4 !important;
    border-color:#9bc9c9 !important;
}
/* Match the selected navigation indicator to the brand accent. */
[data-testid="stSidebar"] input[type="radio"] {
    accent-color:#35b5ad !important;
}
.result-panel {
    background:linear-gradient(120deg,#e5f4f2,#f3faf9);
    border:1px solid #cce6e2;
    border-radius:17px;
    padding:23px 25px;
}
.result-caption {
    color:#47716f;
    font-size:11px;
    font-weight:800;
    text-transform:uppercase;
    letter-spacing:1.2px;
}
.result-amount {
    color:#075e61;
    font-size:38px;
    font-weight:800;
    letter-spacing:-1px;
    margin:7px 0;
}
.result-sub {
    color:#5f7777;
    font-size:12px;
}
.info-card {
    background:#ffffff;
    border:1px solid var(--line);
    border-radius:14px;
    padding:17px 19px;
}
.info-card h4 {
    color:#1b3b4e;
    font-size:14px;
    margin:0 0 8px 0;
}
.info-card p {
    color:#65798a;
    font-size:12px;
    line-height:1.65;
    margin:0;
}
div[data-testid="stAlert"] {
    border-radius:11px;
}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("""
    <div class="brand-lockup">
      <div class="brand-icon">🚘</div>
      <div>
        <div class="brand-name">AutoValue</div>
        <div class="brand-caption">SMART CAR VALUATION</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Price estimator", "Model information", "About the project"],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown('<div class="side-label">Market coverage</div>', unsafe_allow_html=True)
    st.markdown("🇮🇳 **India**  ·  Indian Rupee (INR)", unsafe_allow_html=True)

    st.markdown('<div class="side-label">Quick guide</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="side-note">Choose a vehicle from the available suggestions, '
        'enter its specifications and request an estimated resale value.</div>',
        unsafe_allow_html=True
    )

    st.divider()
    st.markdown(
        '<div class="side-note">A machine-learning portfolio project built with '
        'Python, Scikit-learn and Streamlit.</div>',
        unsafe_allow_html=True
    )


# =========================================================
# PRICE ESTIMATOR PAGE
# =========================================================
if page == "Price estimator":
    st.markdown("""
    <div class="hero-panel">
      <div class="page-kicker">USED CAR VALUATION · INDIA</div>
      <div class="page-title">Find the right value for your car.</div>
      <div class="page-subtitle">
        Enter the vehicle details to get an estimated resale price.
        Suggestions are drawn from the categories available in the training dataset.
      </div>
      <div style="margin-top:17px">
        <span class="top-chip">● Data-driven estimate</span>
        <span class="top-chip">● Instant prediction</span>
        <span class="top-chip">● Prices in INR</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Clean dashboard summary: user-facing context, not internal model details.
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-label">Prediction type</div><div class="metric-value">Resale valuation</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-label">Coverage</div><div class="metric-value">Indian market</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-label">Output</div><div class="metric-value">Estimated price · ₹</div></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="section-title">Vehicle details</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">Select from the suggestions wherever available. The dropdowns use values learned from the dataset.</div>', unsafe_allow_html=True)

    # Use the original dataset to preserve real car_name -> brand -> model
    # relationships. The encoder categories alone are independent lists.
    brand_options = sorted(vehicle_lookup["brand"].unique().tolist(), key=str.casefold)
    car_options = sorted(vehicle_lookup["car_name"].unique().tolist(), key=str.casefold)
    seller_options = get_category_options("seller_type", ["Individual", "Dealer", "Trustmark Dealer"])
    seat_options = sorted({int(value) for value in vehicle_data["seats"].dropna().unique()})

    # Initialise widget state once.
    if "car_name" not in st.session_state or st.session_state["car_name"] not in car_options:
        st.session_state["car_name"] = car_options[0]
    initial_row = vehicle_lookup[vehicle_lookup["car_name"] == st.session_state["car_name"]].iloc[0]
    if "brand" not in st.session_state or st.session_state["brand"] not in brand_options:
        st.session_state["brand"] = initial_row["brand"]
    if "model_name" not in st.session_state:
        st.session_state["model_name"] = initial_row["model"]

    def sync_from_car():
        selected = vehicle_lookup[vehicle_lookup["car_name"] == st.session_state["car_name"]].iloc[0]
        st.session_state["brand"] = selected["brand"]
        st.session_state["model_name"] = selected["model"]

    def sync_from_brand():
        subset = vehicle_lookup[vehicle_lookup["brand"] == st.session_state["brand"]]
        current = st.session_state.get("car_name")
        if current not in subset["car_name"].values:
            selected = subset.iloc[0]
            st.session_state["car_name"] = selected["car_name"]
            st.session_state["model_name"] = selected["model"]

    def sync_from_model():
        subset = vehicle_lookup[
            (vehicle_lookup["brand"] == st.session_state["brand"]) &
            (vehicle_lookup["model"] == st.session_state["model_name"])
        ]
        if not subset.empty:
            st.session_state["car_name"] = subset.iloc[0]["car_name"]

    with st.container(border=True):
        st.markdown('<div class="section-title">01 · Vehicle identity</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-help">Changing any identity field updates the other fields using the original dataset mapping.</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            car_name = st.selectbox(
                "Car listing name", car_options, key="car_name",
                on_change=sync_from_car,
                help="Choose a car. Its brand and model will update automatically."
            )
        with b:
            brand = st.selectbox(
                "Brand", brand_options, key="brand",
                on_change=sync_from_brand,
                help="Choose a brand to update the available car and model."
            )
        model_options = sorted(
            vehicle_lookup.loc[vehicle_lookup["brand"] == st.session_state["brand"], "model"].unique().tolist(),
            key=str.casefold
        )
        if st.session_state.get("model_name") not in model_options:
            st.session_state["model_name"] = model_options[0]
        with c:
            model_name = st.selectbox(
                "Model", model_options, key="model_name",
                on_change=sync_from_model,
                help="Models are filtered by the selected brand."
            )

    # Restrict fuel/transmission to combinations actually present for this car.
    car_rows = vehicle_data[vehicle_data["car_name"] == car_name]
    valid_fuels = sorted(car_rows["fuel_type"].dropna().unique().tolist(), key=str.casefold)
    fuel_state_key = "fuel_type"
    if st.session_state.get(fuel_state_key) not in valid_fuels:
        st.session_state[fuel_state_key] = valid_fuels[0]

    fuel_rows = car_rows[car_rows["fuel_type"] == st.session_state[fuel_state_key]]
    valid_transmissions = sorted(
        fuel_rows["transmission_type"].dropna().unique().tolist(), key=str.casefold
    )
    if st.session_state.get("transmission_type") not in valid_transmissions:
        st.session_state["transmission_type"] = valid_transmissions[0]

    selected_rows = fuel_rows[
        fuel_rows["transmission_type"] == st.session_state["transmission_type"]
    ]
    if selected_rows.empty:
        selected_rows = car_rows

    def median_or_default(column, default):
        values = pd.to_numeric(selected_rows[column], errors="coerce").dropna()
        return float(values.median()) if not values.empty else default

    with st.container(border=True):
        st.markdown('<div class="section-title">02 · Usage and condition</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-help">Enter the vehicle age and distance driven.</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            vehicle_age = st.number_input("Vehicle age (years)", min_value=0, max_value=40, value=5, step=1)
        with b:
            km_driven = st.number_input("Kilometres driven", min_value=0, max_value=5_000_000, value=50_000, step=1_000)
        with c:
            seats_default = int(round(median_or_default("seats", 5)))
            seats = st.selectbox("Seating capacity", seat_options, index=seat_options.index(seats_default) if seats_default in seat_options else 0)

    with st.container(border=True):
        st.markdown('<div class="section-title">03 · Engine and performance</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-help">Defaults are based on the selected car and available fuel/transmission combination. You can edit them.</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            mileage = st.number_input("Mileage", min_value=0.1, max_value=100.0, value=max(0.1, median_or_default("mileage", 20.0)), step=0.1, help="Typically km/l.")
        with b:
            engine = st.number_input("Engine capacity (CC)", min_value=100, max_value=10_000, value=int(round(median_or_default("engine", 1197))), step=1)
        with c:
            max_power = st.number_input("Maximum power (BHP)", min_value=1.0, max_value=1_500.0, value=max(1.0, median_or_default("max_power", 80.0)), step=0.5)

    with st.container(border=True):
        st.markdown('<div class="section-title">04 · Fuel and seller information</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-help">Only combinations found for this selected car are offered.</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            seller_type = st.selectbox("Seller type", seller_options)
        with b:
            fuel_type = st.selectbox("Fuel type", valid_fuels, key="fuel_type")
        with c:
            transmission_type = st.selectbox(
                "Transmission", valid_transmissions, key="transmission_type"
            )

    st.write("")
    submitted = st.button("Estimate resale price  →", type="primary", use_container_width=True)


    if submitted:
        input_row = pd.DataFrame([{
            "car_name": car_name,
            "brand": brand,
            "model": model_name,
            "vehicle_age": vehicle_age,
            "km_driven": km_driven,
            "seller_type": seller_type,
            "fuel_type": fuel_type,
            "transmission_type": transmission_type,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats
        }])

        try:
            estimate = float(pipeline.predict(input_row)[0])
            st.write("")
            st.markdown('<div class="section-title">Your estimated valuation</div>', unsafe_allow_html=True)
            r1, r2 = st.columns([1.25, 1])
            with r1:
                st.markdown(f"""
                <div class="result-panel">
                  <div class="result-caption">Estimated resale price</div>
                  <div class="result-amount">{format_indian_currency(estimate)}</div>
                  <div class="result-sub">Indicative estimate based on historical listings in the training data.</div>
                </div>
                """, unsafe_allow_html=True)
            with r2:
                st.markdown('<div class="info-card"><h4>Vehicle summary</h4><p>'
                    + f"<b>Car:</b> {car_name}<br>"
                    + f"<b>Brand / model:</b> {brand} / {model_name}<br>"
                    + f"<b>Age:</b> {vehicle_age} years<br>"
                    + f"<b>Driven:</b> {km_driven:,} km<br>"
                    + f"<b>Fuel:</b> {fuel_type}<br>"
                    + f"<b>Transmission:</b> {transmission_type}<br>"
                    + f"<b>Seller type:</b> {seller_type}<br>"
                    + f"<b>Mileage:</b> {mileage:.1f} km/l<br>"
                    + f"<b>Engine:</b> {engine:,} CC<br>"
                    + f"<b>Maximum power:</b> {max_power:.1f} BHP<br>"
                    + f"<b>Seats:</b> {seats}"
                    + '</p></div>', unsafe_allow_html=True)
            st.caption("This is an educational model estimate, not a guaranteed selling price. Actual value also depends on location, condition, service history, ownership and market demand.")
        except Exception as error:
            st.error(f"Prediction failed: {error}")
            st.info("Please check that the saved pipeline and input feature names match the notebook used for training.")


# =========================================================
# MODEL INFORMATION PAGE
# =========================================================
elif page == "Model information":
    st.markdown('<div class="page-kicker">MODEL DETAILS</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">How the estimator works.</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Technical information is kept here so the price estimator stays focused on the user task.</div>', unsafe_allow_html=True)

    st.write("")
    m1, m2, m3 = st.columns(3)
    m1.metric("Model algorithm", "Random Forest")
    m2.metric("Problem type", "Regression")
    m3.metric("Test R² score", "87.26%")

    st.write("")
    with st.container(border=True):
        st.markdown("#### Preprocessing workflow")
        st.markdown("""
        - **Numerical features:** median imputation followed by StandardScaler.
        - **Categorical features:** most-frequent imputation followed by OneHotEncoder.
        - **Unknown categories:** handled with `handle_unknown='ignore'`.
        - **Pipeline:** preprocessing and the trained regressor are saved together.
        """)
    with st.container(border=True):
        st.markdown("#### Evaluation metrics")
        st.markdown("""
        | Metric | Test result |
        |---|---:|
        | R² score | 0.8726 |
        | MAE | ₹102,710 |
        | RMSE | ₹321,536 |
        """)
        st.caption("R² is not classification accuracy. It indicates the proportion of target-price variation explained by the model on the test split.")


# =========================================================
# ABOUT PAGE
# =========================================================
else:
    st.markdown('<div class="page-kicker">ABOUT AUTOVALUE</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">A machine-learning project for the Indian used-car market.</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">AutoValue demonstrates an end-to-end regression workflow, from preprocessing mixed data types to serving predictions through a web interface.</div>', unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        st.markdown("#### Project objective")
        st.write("Estimate a used car's selling price from its identity, age, usage, engine specifications, fuel type, transmission and seller information.")
    with st.container(border=True):
        st.markdown("#### Technology stack")
        st.markdown("- Python and Pandas for data handling")
        st.markdown("- Scikit-learn for preprocessing and model training")
        st.markdown("- Joblib for saving the trained pipeline")
        st.markdown("- Streamlit for the interactive application")
    with st.container(border=True):
        st.markdown("#### Important limitation")
        st.write("The model learns from historical dataset patterns. It does not access live listings, vehicle inspection reports or real-time market prices. Predictions should be treated as indicative estimates.")
