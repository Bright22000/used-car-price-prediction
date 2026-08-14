"""Helper to download required model artifacts when missing."""

import os
import json
import urllib.request


def load_urls_from_file(path="artifact_urls.json"):
    """Load artifact URLs from artifact_urls.json if it exists."""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: failed to read {path}: {e}")

    return {}


def ensure_artifacts(artifacts=None):
    """Ensure all required model artifacts exist locally.

    Missing artifacts are downloaded from URLs defined in
    artifact_urls.json.

    Returns:
        list of tuples: (filename, status)
    """

    default = {
        "used_car_model_with_te.pkl":
            "https://example.com/used_car_model_with_te.pkl",

        "used_car_feature_columns_with_te.pkl":
            "https://example.com/used_car_feature_columns_with_te.pkl",

        "used_car_freq_maps.pkl":
            "https://example.com/used_car_freq_maps.pkl",

        "used_car_dummy_columns.pkl":
            "https://example.com/used_car_dummy_columns.pkl",

        "used_car_target_maps.pkl":
            "https://example.com/used_car_target_maps.pkl",
    }

    file_urls = default.copy()

    # Allow real URLs to be supplied through artifact_urls.json
    file_urls.update(load_urls_from_file())

    # Allow URLs to be supplied directly by the caller
    if artifacts:
        file_urls.update(artifacts)

    results = []

    for fname, url in file_urls.items():

        # File already exists locally
        if os.path.exists(fname):
            results.append((fname, "ok"))
            continue

        # No real URL has been configured
        if not url or url.startswith("https://example.com"):
            print(
                f"Artifact {fname} is missing and "
                "no real URL is configured."
            )
            results.append((fname, "missing"))
            continue

        try:
            print(f"Downloading {fname}...")

            urllib.request.urlretrieve(url, fname)

            print(f"Downloaded {fname}")
            results.append((fname, "ok"))

        except Exception as e:
            print(
                f"Failed to download {fname} "
                f"from {url}: {e}"
            )
            results.append((fname, "missing"))

    return results


if __name__ == "__main__":
    print("Checking artifacts...")

    for filename, status in ensure_artifacts():
        print(filename, status)




 