import os
import tarfile
from huggingface_hub import hf_hub_url, list_repo_files, hf_hub_download
from datasets import load_dataset
from tqdm import tqdm
import pandas as pd
import boto3
from botocore.exceptions import ClientError


def load_sair_parquet(destination_dir: str) -> pd.DataFrame:
    """
    Downloads the sair.parquet file from the SandboxAQ/SAIR dataset and loads it
    into a pandas DataFrame.

    Args:
        destination_dir (str): The local path where the parquet file will be
                               downloaded. The directory will be created if it
                               doesn't exist.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the data from the
                      sair.parquet file.
    """
    # --- 1. Setup and Repository Configuration ---
    repo_id = "SandboxAQ/SAIR"
    parquet_filename = "sair.parquet"

    print(f"Targeting repository: {repo_id}")
    print(f"Targeting file: {parquet_filename}")
    print(f"Destination directory: {destination_dir}")

    # Create the destination directory if it doesn't already exist
    os.makedirs(destination_dir, exist_ok=True)
    print(f"Ensured destination directory exists.")

    # --- 2. Download the Parquet file from the Hugging Face Hub ---
    download_path = os.path.join(destination_dir, parquet_filename)

    print(f"\nDownloading '{parquet_filename}'...")
    try:
        # Use hf_hub_download to get the file
        hf_hub_download(
            repo_id=repo_id,
            filename=parquet_filename,
            repo_type="dataset",
            local_dir=destination_dir,
            local_dir_use_symlinks=False,
        )
        print(f"Successfully downloaded to '{download_path}'")
    except Exception as e:
        print(f"An error occurred while downloading '{parquet_filename}': {e}")
        return None

   # --- 3. Load the Parquet file into a pandas DataFrame ---
    try:
        print(f"Loading '{parquet_filename}' into a pandas DataFrame...")
        df = pd.read_parquet(download_path)
        print("Successfully loaded DataFrame.")
        return df
    except Exception as e:
        print(f"Failed to load parquet file '{download_path}': {e}")
        return None


def download_and_extract_sair_structures(
    destination_dir: str,
    s3_bucket_name: str,
    s3_region: str,
    file_subset: list[str] = None,
    cleanup: bool = True
):
    """
    Downloads .tar.gz files from the SandboxAQ/SAIR dataset on Hugging Face and
    uploads them to a specified AWS S3 bucket.

    This function connects to the specified Hugging Face repository, identifies all
    .tar.gz files within the 'structures_compressed' directory, downloads them
    to a local destination, and then uploads them to the S3 bucket. It can download
    either all files or a specified subset. Extraction is NOT performed locally.

    Args:
        destination_dir (str): The local path where the files will be temporarily
                               downloaded before uploading to S3. The directory
                               will be created if it doesn't exist.
        s3_bucket_name (str): The name of the S3 bucket to upload the files to.
        s3_region (str): The AWS region of the S3 bucket.
        file_subset (list[str], optional): A list of specific .tar.gz filenames
                                           to download. If None, all .tar.gz files
                                           in the directory will be downloaded.
                                           Defaults to None.
        cleanup (bool, optional): If True, the downloaded .tar.gz archive will be
                                  deleted from the local filesystem after successful
                                  upload to S3. Defaults to True.

    Raises:
        ValueError: If any of the files specified in file_subset are not found
                    in the repository.
    """
    # --- 1. Setup and Repository Configuration ---
    repo_id = "SandboxAQ/SAIR"
    repo_folder = "structures_compressed"

    print(f"Targeting repository: {repo_id}")
    print(f"Temporary local destination directory: {destination_dir}")
    print(f"Target S3 bucket: {s3_bucket_name} in region {s3_region}")

    # Create the destination directory if it doesn't already exist
    os.makedirs(destination_dir, exist_ok=True)
    print(f"Ensured temporary local destination directory exists.")

    # Initialize S3 client
    try:
        s3_client = boto3.client('s3', region_name=s3_region)
        print(f"Initialized S3 client for region {s3_region}.")
    except Exception as e:
        print(f"Error initializing S3 client: {e}")
        return

    # --- Check and Create S3 Bucket ---
    print(f"Checking if S3 bucket '{s3_bucket_name}' exists...")
    try:
        s3_client.head_bucket(Bucket=s3_bucket_name)
        print(f"Bucket '{s3_bucket_name}' already exists.")
    except ClientError as e:
        # If a ClientError is raised, the bucket does not exist or there's a permission issue.
        error_code = int(e.response['Error']['Code'])
        if error_code == 404:
            print(f"Bucket '{s3_bucket_name}' does not exist. Creating...")
            try:
                if s3_region == 'us-east-1':
                    # us-east-1 doesn't require LocationConstraint
                    s3_client.create_bucket(Bucket=s3_bucket_name)
                else:
                    s3_client.create_bucket(
                        Bucket=s3_bucket_name,
                        CreateBucketConfiguration={
                            'LocationConstraint': s3_region
                        }
                    )
                print(f"Successfully created bucket '{s3_bucket_name}' in region {s3_region}.")
            except ClientError as create_error:
                 print(f"Error creating bucket '{s3_bucket_name}': {create_error}")
                 return # Stop execution if bucket creation fails
        else:
            print(f"Error checking for bucket '{s3_bucket_name}': {e}")
            return # Stop execution if checking for bucket fails

    # --- 2. Get the list of relevant files from the Hugging Face Hub ---
    try:
        all_files = list_repo_files(repo_id, repo_type="dataset")
        # Filter for files within the specified folder that are tar.gz archives
        repo_tars = [
            f.split('/')[-1] for f in all_files
            if f.startswith(repo_folder + '/') and f.endswith(".tar.gz")
        ]
        print(f"Found {len(repo_tars)} total .tar.gz files in '{repo_folder}'.")
    except Exception as e:
        print(f"Error: Could not list files from repository '{repo_id}'. Please check the name and your connection.")
        print(f"Details: {e}")
        return

    # --- 3. Determine which files to download ---
    if file_subset:
        # Validate that all requested files actually exist in the repository
        invalid_files = set(file_subset) - set(repo_tars)
        if invalid_files:
            raise ValueError(f"The following requested files were not found in the repository: {list(invalid_files)}")

        files_to_download = file_subset
        print(f"A subset of {len(files_to_download)} files was specified for download.")
    else:
        files_to_download = repo_tars
        print("No subset specified. All .tar.gz files will be processed.")

    # --- 4. Download to local temp and Upload to S3 ---
    for filename in tqdm(files_to_download, desc="Processing files"):
        # Construct the full path within the repository
        repo_filepath = f"{repo_folder}/{filename}"

        local_download_path = os.path.join(destination_dir, filename)
        s3_object_key = repo_filepath # Use the repository path as the S3 key

        print(f"\nProcessing '{filename}'...")
        try:
            # Download the file from the Hub to a local temporary location
            print(f"Downloading '{filename}' to temporary local path '{local_download_path}'...")
            hf_hub_download(
                repo_id=repo_id,
                filename=repo_filepath,
                repo_type="dataset",
                local_dir=destination_dir,
                local_dir_use_symlinks=False,
                force_filename=filename # Ensure the local file uses the filename directly
            )
            print(f"Successfully downloaded to '{local_download_path}'")

            # Upload the downloaded .tar.gz file to S3
            print(f"Uploading '{local_download_path}' to s3://{s3_bucket_name}/{s3_object_key}'...")
            with open(local_download_path, "rb") as f:
                s3_client.upload_fileobj(f, s3_bucket_name, s3_object_key)
            print(f"Successfully uploaded to S3.")

        except Exception as e:
            print(f"An error occurred while processing '{filename}': {e}")
            continue

        finally:
            # Clean up the downloaded archive if the flag is set and the file exists
            if cleanup and os.path.exists(local_download_path):
                os.remove(local_download_path)
                print(f"Cleaned up (deleted) local file '{local_download_path}'")

    print("\nOperation completed.")