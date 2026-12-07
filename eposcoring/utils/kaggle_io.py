import os
import json
from kaggle.api.kaggle_api_extended import KaggleApi

def _get_api() -> KaggleApi:
    """Authenticates and returns a Kaggle API instance.
    
    Requires KAGGLE_USERNAME and KAGGLE_KEY environment variables
    or a kaggle.json credentials file at winuser/.kaggle/kaggle.json
    """
    api = KaggleApi()
    api.authenticate()

    kaggle_user = api.config_values['username']
    print(f"Kaggle API authenticated as '{kaggle_user}'.")

    return api


def download_dataset(
    dataset: str,
    output_dir: str,
    unzip: bool = True,
) -> None:
    """Downloads a Kaggle dataset to a local directory.

    Args:
        dataset: Kaggle dataset identifier in the format 'owner/dataset-name'.
        output_dir: Local directory to download the dataset to.
        unzip: Whether to unzip the downloaded files. Defaults to True.
    """
    os.makedirs(output_dir, exist_ok=True)
    api = _get_api()

    print(f"Downloading Kaggle dataset '{dataset}' to '{output_dir}'...")
    api.dataset_download_files(dataset, path=output_dir, unzip=unzip)
    print("Download complete.")


def upload_dataset(
    file_path: str,
    dataset: str,
    message: str = "New version uploaded via eposcoring pipeline",
) -> None:
    """Uploads a file to an existing Kaggle dataset as a new version.

    The dataset must already exist on Kaggle. To create a new dataset
    for the first time, use the Kaggle web UI or CLI.

    Args:
        file_path: Path to the local file to upload.
        dataset: Kaggle dataset identifier in the format 'owner/dataset-name'.
        message: Version message shown on Kaggle. Defaults to a generic message.

    Raises:
        FileNotFoundError: If file_path does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    api = _get_api()

    # Kaggle API requires a directory with a datapackage metadata file.
    # We write a minimal one pointing to the file being uploaded:
    upload_dir = os.path.dirname(os.path.abspath(file_path))
    metadata_path = os.path.join(upload_dir, "dataset-metadata.json")

    owner, dataset_name = dataset.split("/")

    metadata = {
        "title": dataset_name,
        "id": dataset,
        "licenses": [{"name": "CC0-1.0"}],
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f)

    print(f"Uploading '{file_path}' to Kaggle dataset '{dataset}'...")
    api.dataset_create_version(upload_dir, version_notes=message, quiet=False)
    print("Upload complete.")

    # Clean up metadata file after upload:
    os.remove(metadata_path)