from typing import List
from huggingface_hub import list_repo_files, hf_hub_url


def list_tar_files(repo_id: str, folder: str) -> List[str]:
    files = list_repo_files(repo_id, repo_type="dataset")
    tar_files = [
        f.split("/")[-1]
        for f in files
        if f.startswith(folder + "/") and f.endswith(".tar.gz")
    ]
    return sorted(tar_files)


def hub_tar_url(repo_id: str, folder: str, filename: str) -> str:
    return hf_hub_url(repo_id, filename=f"{folder}/{filename}", repo_type="dataset")


def build_hf_headers(token: str | None) -> dict:
    headers = {"User-Agent": "SAIR-ETL-App/1.0 (huggingface_hub)"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers
