import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import json
import urllib.request
import urllib.parse
import joblib
from datetime import datetime
from download_artifacts import ensure_artifacts

st.set_page_config(
    page_title="Used Car Value AI",
    page_icon="🚗",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(135deg, #f4f8ff 0%, #edf7f5 100%);
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b2545 0%, #112d4e 100%);
    }
    .stAppHeader {
        background: rgba(255,255,255,0.8);
    }
    .title-text {
        color: #0b2545;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .subtitle-text {
        color: #4a5d75;
        font-size: 1.1rem;
        margin-bottom: 1.2rem;
    }
    .score-card {
        background: linear-gradient(135deg, #0b2545 0%, #1d4f91 100%);
        border-radius: 18px;
        padding: 1.8rem 1.5rem;
        box-shadow: 0 8px 20px rgba(11, 37, 69, 0.15);
    }
    .score-card h3 {
        color: white;
        margin: 0;
    }
    .score-card p {
        color: rgba(255,255,255,0.8);
        margin-top: 0.4rem;
    }
    .score-value {
        color: #f6c453;
        font-weight: 800;
        font-size: 2.3rem;
    }
    .badge {
        display: inline-block;
        padding: 0.35rem 0.7rem;
        background: #dff7ee;
        color: #0d6b52;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    # Ensure artifacts are present or attempt download (artifact URLs must be
    # configured in `artifact_urls.json` or replaced below)
    ensure_artifacts()

    # Prefer retrained artifacts (with target encoding) if available
    try:
        model = joblib.load("used_car_model_with_te.pkl")
        feature_columns = joblib.load("used_car_feature_columns_with_te.pkl")
    except FileNotFoundError:
        model = joblib.load("used_car_model.pkl")
        feature_columns = joblib.load("used_car_feature_columns.pkl")

    # frequency maps and dummy columns (optional)
    try:
        freq_maps = joblib.load("used_car_freq_maps.pkl")
    except FileNotFoundError:
        freq_maps = {}

    try:
        dummy_columns = joblib.load("used_car_dummy_columns.pkl")
    except FileNotFoundError:
        dummy_columns = []

    try:
        target_maps = joblib.load("used_car_target_maps.pkl")
    except FileNotFoundError:
        target_maps = {}

except Exception as e:
    st.error(f"Model loading failed: {type(e).__name__}: {e}")
    st.exception(e)
    st.stop()

feature_columns = list(dict.fromkeys(feature_columns))
dummy_columns = list(dict.fromkeys(dummy_columns))


def clean_numeric(value):
    value = str(value)
    value = value.replace(",", "").replace(" mi.", "").replace(" mi", "")
    value = value.replace("$", "").replace(",", "")
    return pd.to_numeric(value, errors="coerce")


def extract_engine_info(engine_text):
    s = str(engine_text)

    hp_match = re.search(r"(\d+\.?\d*)\s*HP", s, flags=re.I)
    hp = float(hp_match.group(1)) if hp_match else float("nan")

    liters_match = re.search(r"(\d+\.?\d*)\s*L\b", s)
    if liters_match:
        liters = float(liters_match.group(1))
    else:
        liters_match = re.search(r"(\d+\.?\d*)\s*Liter", s, flags=re.I)
        liters = float(liters_match.group(1)) if liters_match else float("nan")

    cylinder_match = re.search(r"(\d+)\s*Cylinder", s, flags=re.I)
    if cylinder_match:
        cylinders = int(cylinder_match.group(1))
    else:
        v_match = re.search(r"\bV(\d+)\b", s)
        if v_match:
            cylinders = int(v_match.group(1))
        else:
            i_match = re.search(r"\bI(\d+)\b", s)
            cylinders = int(i_match.group(1)) if i_match else 0

    return hp, liters, cylinders


def build_input_row(
    brand,
    model_name,
    fuel_type,
    transmission,
    accident,
    model_year,
    mileage,
    engine,
    clean_title,
    ext_col,
    int_col,
):
    row = {
        "brand": brand,
        "model": model_name,
        "fuel_type": fuel_type,
        "transmission": transmission,
        "accident": accident,
        "model_year": int(model_year),
        "milage": clean_numeric(mileage),
        "engine": engine,
        "clean_title": 1 if clean_title == "Yes" else 0,
        "ext_col": ext_col,
        "int_col": int_col,
    }

    current_year = datetime.now().year
    row["car_age"] = max(current_year - int(model_year), 1)
    row["mileage_per_year"] = row["milage"] / row["car_age"] if pd.notna(row["milage"]) else 0
    row["car_age_squared"] = row["car_age"] ** 2

    hp, liters, cylinders = extract_engine_info(engine)
    row["engine_hp"] = hp
    row["engine_liters"] = liters
    row["engine_cylinders"] = cylinders

    for col in ["brand", "model", "engine", "transmission", "ext_col", "int_col"]:
        freq_lookup = freq_maps.get(col, {}) if isinstance(freq_maps, dict) else {}
        row[f"{col}_freq"] = freq_lookup.get(str(row[col]), 0.0)

    # target encoding features (if available)
    if isinstance(target_maps, dict):
        # brand_te
        brand_map = target_maps.get("brand", {})
        if len(brand_map) > 0:
            brand_mean = np.mean(list(brand_map.values()))
            row["brand_te"] = brand_map.get(str(row["brand"]), brand_mean)
        else:
            row["brand_te"] = 0.0

        # model_te
        model_map = target_maps.get("model", {})
        if len(model_map) > 0:
            model_mean = np.mean(list(model_map.values()))
            model_key = str(row.get("model") or row.get("model_name") or "")
            row["model_te"] = model_map.get(model_key, model_mean)
        else:
            row["model_te"] = 0.0


    df = pd.DataFrame([row])
    df = df.loc[:, ~df.columns.duplicated()]

    for col in ["fuel_type", "accident"]:
        if col in df.columns:
            dummy_df = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=int)
            dummy_df = dummy_df.loc[:, ~dummy_df.columns.duplicated()]
            dummy_df = dummy_df.reindex(columns=dummy_columns, fill_value=0)
            df = pd.concat([df, dummy_df], axis=1)

    df = df.loc[:, ~df.columns.duplicated()]
    df = df.reindex(columns=feature_columns, fill_value=0)
    return df


car_options_df = pd.read_csv("used_cars.csv")
brand_model_df = car_options_df[["brand", "model"]].drop_duplicates().sort_values(["brand", "model"]).reset_index(drop=True)
brand_model_map = {
    brand: sorted(group["model"].dropna().astype(str).unique().tolist())
    for brand, group in brand_model_df.groupby("brand")
}

engine_options = sorted(car_options_df["engine"].dropna().astype(str).unique().tolist())
ext_color_options = sorted(car_options_df["ext_col"].dropna().astype(str).unique().tolist())
int_color_options = sorted(car_options_df["int_col"].dropna().astype(str).unique().tolist())

st.markdown('<div class="badge">AI PRICE ESTIMATOR</div>', unsafe_allow_html=True)
st.markdown('<div class="title-text">Used Car Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">A professional used-car valuation system designed for AI/ML coursework and deployment demonstration.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.image("https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?auto=format&fit=crop&w=800&q=80", use_container_width=True)
    st.markdown("### Project Overview")
    st.caption("This app uses a trained predictive model to estimate a used car's market value from real vehicle attributes.")
    st.markdown("---")
    st.markdown("### Builder")
    col_img, col_text = st.columns([1, 3])
    with col_img:
        # Load builder photo saved during training (kept out of public uploader)
        builder_photo_path = "builder_photo.jpg"
        alt_photo = "https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?auto=format&fit=crop&w=800&q=80"
        if os.path.exists(builder_photo_path):
            st.image(builder_photo_path, width=96)
        else:
            st.image(alt_photo, width=96)
    with col_text:
        st.markdown("**Name:** Ibe Bright")
        st.markdown("**Project Title:** Used Car Prediction System")
    st.markdown("**Course:** AI/ML")
    st.markdown("---")
    st.markdown("### Project Details")
    st.markdown("- Vehicle price prediction")
    st.markdown("- Model comparison workflow")
    st.markdown("- Deployment-ready Streamlit interface")

col_left, col_right = st.columns([1.5, 1])

with col_left:
    with st.container():
        st.markdown("### Vehicle Details")
        brands = sorted(brand_model_map.keys())
        brand = st.selectbox("Brand", brands)
        model_options = brand_model_map.get(brand, ["Other"])
        model_name = st.selectbox("Model", model_options)
        fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "Electric"])
        transmission = st.selectbox("Transmission", ["Automatic", "Manual"])
        accident = st.selectbox("Accident", ["No", "Yes", "Unknown"])

        year_col, mileage_col = st.columns(2)
        with year_col:
            model_year = st.slider("Model Year", 1990, 2025, 2020)
        with mileage_col:
            mileage = st.number_input("Mileage", min_value=0, max_value=500000, value=50000)

        engine = st.selectbox("Engine", engine_options)
        clean_title = st.selectbox("Clean Title", ["Yes", "No"])

        ext_col, int_col = st.columns(2)
        with ext_col:
            ext_col = st.selectbox("Exterior Color", ext_color_options)
        with int_col:
            int_col = st.selectbox("Interior Color", int_color_options)

with col_right:
    st.markdown("### Estimated Market Value")
    st.markdown("---")
    st.info("Developed by Ibe Bright — Machine Learning project for used car valuation and pricing estimation.")

input_df = build_input_row(
    brand=brand,
    model_name=model_name,
    fuel_type=fuel_type,
    transmission=transmission,
    accident=accident,
    model_year=model_year,
    mileage=mileage,
    engine=engine,
    clean_title=clean_title,
    ext_col=ext_col,
    int_col=int_col,
)

prediction = model.predict(input_df)[0]


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def fetch_unsplash_photo(query: str):
    """Fetch a real photo URL from the official Unsplash API. Returns None on any failure
    (missing key, rate limit, no results, network error) so callers can fall back safely."""
    access_key = st.secrets.get("UNSPLASH_ACCESS_KEY", None) if hasattr(st, "secrets") else None
    if not access_key:
        return None
    try:
        params = urllib.parse.urlencode({"query": query, "per_page": 1, "orientation": "landscape"})
        req = urllib.request.Request(
            f"https://api.unsplash.com/search/photos?{params}",
            headers={"Authorization": f"Client-ID {access_key}"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        results = data.get("results", [])
        if not results:
            return None
        return results[0]["urls"]["regular"]
    except Exception:
        return None


with col_right:
    # display a representative car image: real photo first, then local illustrations as fallback
    def norm_filename(s: str) -> str:
        return "_".join(str(s).lower().strip().split())

    exact_img_name = f"images/car_{norm_filename(brand)}_{norm_filename(model_name)}_{norm_filename(ext_col)}.jpg"
    brand_img_name = f"images/car_{norm_filename(brand)}.jpg"
    default_img_name = "images/car_default.jpg"

    remote_photo_url = fetch_unsplash_photo(f"{brand} {model_name} car")

    if remote_photo_url:
        st.image(remote_photo_url, width=360)
        st.caption(f"Photo of a {brand} {model_name} (via Unsplash)")
    elif os.path.exists(exact_img_name):
        st.image(exact_img_name, width=360)
    elif os.path.exists(brand_img_name):
        st.image(brand_img_name, width=360)
        st.caption(f"Representative {brand} image (live photo unavailable right now)")
    elif os.path.exists(default_img_name):
        st.image(default_img_name, width=360)
        st.caption("Generic vehicle image (live photo unavailable right now)")
    else:
        st.info("No car image available.")

    st.markdown(
        f"""
        <div class="score-card">
            <h3>Predicted Price</h3>
            <p>Based on your selected vehicle details</p>
            <div class="score-value">${prediction:,.0f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.success("Model status: Ready for prediction")