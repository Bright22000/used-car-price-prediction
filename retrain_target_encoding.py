import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
import joblib
import argparse
import shutil
import os
from datetime import datetime
import save_model


def clean_numeric(value):
    value = str(value)
    value = value.replace(",", "").replace(" mi.", "").replace(" mi", "")
    value = value.replace("$", "").replace(",", "")
    try:
        return pd.to_numeric(value, errors="coerce")
    except Exception:
        return np.nan


def extract_engine_info(engine_text):
    s = str(engine_text)
    hp_match = pd.Series([None])
    import re
    hp_match = re.search(r"(\d+\.?\d*)\s*HP", s, flags=re.I)
    hp = float(hp_match.group(1)) if hp_match else np.nan

    liters_match = re.search(r"(\d+\.?\d*)\s*L\b", s)
    if liters_match:
        liters = float(liters_match.group(1))
    else:
        liters_match = re.search(r"(\d+\.?\d*)\s*Liter", s, flags=re.I)
        liters = float(liters_match.group(1)) if liters_match else np.nan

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


def kfold_target_encoding(df, col, target, n_splits=5, random_state=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    te_col = f"{col}_te"
    df[te_col] = np.nan
    global_mean = df[target].mean()

    for train_idx, val_idx in kf.split(df):
        train, val = df.iloc[train_idx], df.iloc[val_idx]
        mapping = train.groupby(col)[target].mean()
        df.loc[df.index[val_idx], te_col] = val[col].map(mapping).fillna(global_mean).values

    # final mapping on full data for inference
    final_mapping = df.groupby(col)[target].mean().to_dict()
    return df, final_mapping


def main():
    parser = argparse.ArgumentParser(description="Retrain model with optional builder photo path and car image")
    parser.add_argument("--builder-photo", dest="builder_photo", help="Path to builder photo to include in deployment", default=None)
    parser.add_argument("--car-image", dest="car_image", help="Path to a car image to include in deployment", default=None)
    parser.add_argument("--car-brand", dest="car_brand", help="Brand name for the provided car image", default=None)
    parser.add_argument("--car-model", dest="car_model", help="Model name for the provided car image", default=None)
    parser.add_argument("--car-color", dest="car_color", help="Exterior color for the provided car image", default=None)
    args = parser.parse_args()

    df = pd.read_csv("used_cars.csv")
    # clean price strings like "$10,300" -> 10300
    df["price"] = df["price"].astype(str).str.replace(r"[\$,]", "", regex=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"]).reset_index(drop=True)

    df["milage"] = df["milage"].apply(clean_numeric)
    # ensure numeric dtype to avoid pyarrow/string division issues
    df["milage"] = pd.to_numeric(df["milage"], errors="coerce")
    df["model_year"] = pd.to_numeric(df["model_year"], errors="coerce").fillna(2000).astype(int)

    current_year = datetime.now().year
    df["car_age"] = (current_year - df["model_year"]).clip(lower=1).astype(float)
    # fill milage median before division
    df["milage"] = df["milage"].fillna(df["milage"].median())
    df["mileage_per_year"] = df["milage"].astype(float) / df["car_age"].astype(float)
    df["car_age_squared"] = df["car_age"] ** 2

    engine_parsed = df["engine"].fillna("").apply(lambda x: pd.Series(extract_engine_info(x), index=["engine_hp", "engine_liters", "engine_cylinders"]))
    df = pd.concat([df, engine_parsed], axis=1)

    # basic fills
    if "engine_hp" in df.columns:
        df["engine_hp"] = pd.to_numeric(df["engine_hp"], errors="coerce").fillna(df["engine_hp"].median())
    else:
        df["engine_hp"] = df.get("engine_hp", pd.Series(0, index=df.index))

    if "engine_liters" in df.columns:
        df["engine_liters"] = pd.to_numeric(df["engine_liters"], errors="coerce").fillna(df["engine_liters"].median())
    else:
        df["engine_liters"] = df.get("engine_liters", pd.Series(0, index=df.index))
    if "engine_cylinders" in df.columns:
        df["engine_cylinders"] = pd.to_numeric(df["engine_cylinders"], errors="coerce")
        df["engine_cylinders"] = df["engine_cylinders"].replace(0, np.nan).fillna(df["engine_cylinders"].median())
    else:
        df["engine_cylinders"] = pd.Series(df.get("engine_cylinders", 0), index=df.index)
    df["milage"] = df["milage"].fillna(df["milage"].median())

    # frequency encoding (as previous pipeline)
    freq_cols = ["brand", "model", "engine", "transmission", "ext_col", "int_col"]
    freq_maps = {}
    for col in freq_cols:
        if col in df.columns:
            # ensure we have a 1-D series (guard against accidental DataFrame slices)
            col_data = df[col]
            if isinstance(col_data, pd.DataFrame):
                col_data = col_data.iloc[:, 0]
            col_series = col_data.astype(str)
            freq_maps[col] = col_series.value_counts(normalize=True).to_dict()
            df[f"{col}_freq"] = col_series.map(freq_maps[col]).fillna(0.0)

    # one-hot for low-cardinality cols
    dummy_cols = ["fuel_type", "accident"]
    dummies = pd.get_dummies(df[dummy_cols].astype(str), prefix=dummy_cols, drop_first=True)
    df = pd.concat([df, dummies], axis=1)

    # K-Fold target encoding for brand and model
    df, brand_te_map = kfold_target_encoding(df, "brand", "price", n_splits=5)
    df, model_te_map = kfold_target_encoding(df, "model", "price", n_splits=5)

    # final mapping dicts to save
    target_maps = {"brand": brand_te_map, "model": model_te_map}
    joblib.dump(target_maps, "used_car_target_maps.pkl")

    feature_cols = [
        "model_year",
        "milage",
        "car_age",
        "mileage_per_year",
        "car_age_squared",
        "engine_hp",
        "engine_liters",
        "engine_cylinders",
    ]

    feature_cols += [f"{c}_freq" for c in freq_cols if f"{c}_freq" in df.columns]
    feature_cols += [c for c in dummies.columns.tolist()]
    feature_cols += ["brand_te", "model_te"]

    X = df[feature_cols].fillna(0)
    y = df["price"]

    rf = RandomForestRegressor(n_estimators=150, max_depth=18, min_samples_split=4, min_samples_leaf=3, max_features="sqrt", random_state=42, n_jobs=-1)
    rf.fit(X, y)

    # Save model and artifacts using existing util
    save_model.save_deployment_artifacts(rf, X, df)
    joblib.dump(rf, "used_car_model_with_te.pkl", compress=3)
    joblib.dump(feature_cols, "used_car_feature_columns_with_te.pkl")
    print("Retraining complete. New model and mappings saved.")

    # handle optional builder photo: copy into deployment folder as 'builder_photo.jpg'
    try:
        if args.builder_photo:
            src = args.builder_photo
            if os.path.exists(src):
                dst = os.path.join(os.getcwd(), "builder_photo.jpg")
                shutil.copyfile(src, dst)
                print(f"Builder photo copied to {dst}")
            else:
                print(f"Builder photo not found at {src}")
        else:
            # no arg provided: look for common filenames and copy first match
            for name in ["builder_photo.jpg", "builder_photo.png", "builder.jpg", "builder.png"]:
                if os.path.exists(name):
                    dst = os.path.join(os.getcwd(), "builder_photo.jpg")
                    shutil.copyfile(name, dst)
                    print(f"Builder photo copied to {dst}")
                    break
        # optional car image handling
        if args.car_image and args.car_brand and args.car_model and args.car_color:
            car_src = args.car_image
            if os.path.exists(car_src):
                # normalize names
                def norm(s):
                    return "_".join(str(s).lower().strip().split())

                car_name = f"car_{norm(args.car_brand)}_{norm(args.car_model)}_{norm(args.car_color)}.jpg"
                car_dst = os.path.join(os.getcwd(), car_name)
                shutil.copyfile(car_src, car_dst)
                print(f"Car image copied to {car_dst}")
            else:
                print(f"Car image not found at {car_src}")
    except Exception as e:
        print("Warning: could not save builder photo:", e)


if __name__ == "__main__":
    main()
