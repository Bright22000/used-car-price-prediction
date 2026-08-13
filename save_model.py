import joblib
import pandas as pd

# This file is meant to be run after training the model in your notebook.
# Copy the same model object you want to deploy into the variable below.
# Example:
# best_model = catboost_model
# X_train, X_test, y_train, y_test = train_test_split(...)


def save_deployment_artifacts(best_model, X, df):
    feature_columns = list(dict.fromkeys(X.columns.tolist()))
    joblib.dump(best_model, "used_car_model.pkl")
    joblib.dump(feature_columns, "used_car_feature_columns.pkl")

    freq_cols = ["brand", "model", "engine", "transmission", "ext_col", "int_col"]
    freq_maps = {}
    for col in freq_cols:
        if col in df.columns:
            freq_maps[col] = df[col].value_counts(normalize=True).to_dict()
    joblib.dump(freq_maps, "used_car_freq_maps.pkl")

    dummy_columns = []
    for col in ["fuel_type", "accident"]:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=int)
            dummy_columns.extend(dummies.columns.tolist())
    dummy_columns = list(dict.fromkeys(dummy_columns))
    joblib.dump(dummy_columns, "used_car_dummy_columns.pkl")

    print("Deployment files created successfully:")
    print("- used_car_model.pkl")
    print("- used_car_feature_columns.pkl")
    print("- used_car_freq_maps.pkl")
    print("- used_car_dummy_columns.pkl")


# Example usage after training:
# save_deployment_artifacts(best_model, X, df)
