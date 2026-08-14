# Used Car Price Prediction

This repository contains a Streamlit app and training scripts for estimating used car prices using feature engineering and target encoding.

## Notes
- Pickle artifacts (`*.pkl`) are excluded from the repo. The app will download required artifacts at startup if missing.

## Artifacts
- The repository does not contain the trained model `.pkl` artifacts. Upload these to a secure host (GitHub Release, S3, etc.) and provide download URLs.
- To configure the app to download artifacts automatically, create an `artifact_urls.json` file in the project root with mappings of filenames to URLs. Example:

```json
{
	"used_car_model_with_te.pkl": "https://your-host/used_car_model_with_te.pkl",
	"used_car_feature_columns_with_te.pkl": "https://your-host/used_car_feature_columns_with_te.pkl",
	"used_car_target_maps.pkl": "https://your-host/used_car_target_maps.pkl"
}
```

The app uses `download_artifacts.py` to fetch any missing files on startup. If you prefer, upload the `.pkl` files to a GitHub Release and copy the Release URLs into `artifact_urls.json`.

## Uploading artifacts with the helper script
You can use `upload_release.py` to create a GitHub Release and upload the `.pkl` files as release assets.

1. Install `requests` if needed:

```bash
pip install requests
```

2. Set your GitHub token (recommended) and run:

```powershell
setx GITHUB_TOKEN "<your_token>"
# then open a new shell or use: $env:GITHUB_TOKEN='<your_token>'
python upload_release.py --owner Bright22000 --repo used-car-price-prediction --tag v1.0 --files used_car_model_with_te.pkl used_car_feature_columns_with_te.pkl used_car_target_maps.pkl
```

After the script uploads assets, copy the resulting download URLs into `artifact_urls.json` so the app can fetch them at startup.

## Run locally
1. Create a Python environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the app:

```bash
streamlit run app.py
```