"""Download the Wi-Fi sensing dataset into the project data directory."""

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


DATASET = "saur3x/wifi-sensing"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_PATH = PROJECT_ROOT / "data" / "wifi-sensing"


def download_dataset() -> None:
    DOWNLOAD_PATH.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        DATASET,
        path=str(DOWNLOAD_PATH),
        unzip=True,
    )
    print(f"Downloaded {DATASET} to {DOWNLOAD_PATH}")


if __name__ == "__main__":
    download_dataset()