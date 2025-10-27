import os
import posixpath
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import fsspec
import boto3
from botocore.exceptions import ClientError
from tqdm import tqdm


@dataclass
class HFS3Config:
    s3_bucket: str
    s3_region: Optional[str] = None
    hf_token: Optional[str] = None
    s3fs_kwargs: Dict = field(default_factory=dict)


class HFS3Streamer:
    """
    Stream files from Hugging Face Hub to Amazon S3 using fsspec (hf:// and s3://)
    without touching local disk.
    """

    def __init__(self, config: HFS3Config):
        self.config = config
        self._hf_fs = fsspec.filesystem("hf", token=config.hf_token)
        client_kwargs = {"region_name": config.s3_region} if config.s3_region else {}
        self._s3_fs = fsspec.filesystem("s3", client_kwargs=client_kwargs, **(config.s3fs_kwargs or {}))

    def ensure_bucket_exists(self) -> None:
        region = self.config.s3_region or os.getenv("AWS_DEFAULT_REGION")
        s3 = boto3.client("s3", region_name=region) if region else boto3.client("s3")
        bucket = self.config.s3_bucket
        try:
            s3.head_bucket(Bucket=bucket)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in ("404", "NoSuchBucket", "NotFound"):
                if not region or region == "us-east-1":
                    s3.create_bucket(Bucket=bucket)
                else:
                    s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
            else:
                raise

    @staticmethod
    def build_hf_path(repo_id: str, inner_path: str, repo_type: str = "datasets", revision: Optional[str] = None) -> str:
        rev = f"@{revision}" if revision else ""
        return f"{repo_type}/{repo_id}{rev}/{inner_path.lstrip('/')}"

    def _copy_stream(self, hf_path: str, s3_key: str, chunk_bytes: int = 8 * 1024 * 1024, overwrite: bool = False, progress: bool = True) -> Tuple[str, int]:
        s3_uri = f"s3://{self.config.s3_bucket}/{s3_key.lstrip('/')}"
        size = None
        try:
            info = self._hf_fs.info(hf_path)
            size = info.get("size")
        except Exception:
            pass

        mode = "wb"
        if not overwrite and self._s3_fs.exists(s3_uri):
            return s3_uri, 0

        pbar = tqdm(total=size, unit="B", unit_scale=True, disable=not progress, desc=posixpath.basename(hf_path))
        bytes_written = 0
        with self._hf_fs.open(hf_path, "rb") as src, self._s3_fs.open(s3_uri, mode) as dst:
            while True:
                chunk = src.read(chunk_bytes)
                if not chunk:
                    break
                dst.write(chunk)
                bytes_written += len(chunk)
                pbar.update(len(chunk))
        pbar.close()
        return s3_uri, bytes_written

    def copy_file(self, repo_id: str, inner_path: str, *, dest_prefix: str = "", repo_type: str = "datasets", revision: Optional[str] = None, chunk_bytes: int = 8 * 1024 * 1024, overwrite: bool = False, progress: bool = True) -> Tuple[str, int]:
        hf_path = self.build_hf_path(repo_id, inner_path, repo_type=repo_type, revision=revision)
        rel = inner_path.lstrip("/")
        s3_key = f"{dest_prefix.rstrip('/')}/{rel}" if dest_prefix else rel
        return self._copy_stream(hf_path, s3_key, chunk_bytes=chunk_bytes, overwrite=overwrite, progress=progress)

    def list_files(self, repo_id: str, folder_or_glob: str, *, repo_type: str = "datasets", revision: Optional[str] = None) -> List[str]:
        base = folder_or_glob.lstrip("/")
        is_glob = any(sym in base for sym in ["*", "?", "["])
        if is_glob:
            pattern = self.build_hf_path(repo_id, base, repo_type=repo_type, revision=revision)
            return sorted(self._hf_fs.glob(pattern))
        folder_path = self.build_hf_path(repo_id, base, repo_type=repo_type, revision=revision)
        paths = self._hf_fs.glob(f"{folder_path.rstrip('/')}/**")
        return [p for p in paths if not p.endswith("/")]

    def copy_many(self, repo_id: str, inner_paths: Iterable[str], *, dest_prefix: str = "", repo_type: str = "datasets", revision: Optional[str] = None, workers: int = 4, chunk_bytes: int = 8 * 1024 * 1024, overwrite: bool = False, progress: bool = True) -> List[Tuple[str, int]]:
        tasks = []
        results: List[Tuple[str, int]] = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for inner in inner_paths:
                hf_path = self.build_hf_path(repo_id, inner, repo_type=repo_type, revision=revision)
                rel = inner.lstrip("/")
                s3_key = f"{dest_prefix.rstrip('/')}/{rel}" if dest_prefix else rel
                tasks.append(ex.submit(self._copy_stream, hf_path, s3_key, chunk_bytes, overwrite, progress))
            for fut in as_completed(tasks):
                results.append(fut.result())
        return results


class SAIRSync:
    """
    Convenience wrapper for SandboxAQ/SAIR dataset.
    """

    def __init__(self, streamer: HFS3Streamer, repo_id: str = "SandboxAQ/SAIR", revision: Optional[str] = None):
        self.streamer = streamer
        self.repo_id = repo_id
        self.revision = revision

    def copy_parquet(self, dest_prefix: str = "", filename: str = "sair.parquet", overwrite: bool = False) -> Tuple[str, int]:
        return self.streamer.copy_file(self.repo_id, filename, dest_prefix=dest_prefix, revision=self.revision, overwrite=overwrite)

    def copy_structures_compressed(self, dest_prefix: str = "", subset: Optional[List[str]] = None, overwrite: bool = False, workers: int = 4) -> List[Tuple[str, int]]:
        folder = "structures_compressed"
        if subset is None:
            pattern = f"{folder}/*.tar.gz"
            hf_paths = self.streamer.list_files(self.repo_id, pattern, revision=self.revision)
            inner_paths = [_hfpath_to_inner(p, self.repo_id) for p in hf_paths]
        else:
            inner_paths = [f"{folder}/{name}" for name in subset]
        return self.streamer.copy_many(self.repo_id, inner_paths, dest_prefix=dest_prefix, revision=self.revision, workers=workers, overwrite=overwrite)


def _env_token() -> Optional[str]:
    return os.getenv("HUGGINGFACE_HUB_TOKEN") or os.getenv("HF_TOKEN")


def _hfpath_to_inner(hf_path: str, repo_id: str) -> str:
    """
    Convert an fsspec hf path (e.g., 'datasets/<repo>@rev/path' or 'datasets/<repo>/path')
    into the repository-internal path (e.g., 'path').
    """
    idx = hf_path.find(repo_id)
    if idx == -1:
        # Fallback: try to strip up to the 3rd slash if prefixed with 'datasets/'
        if hf_path.startswith("datasets/"):
            parts = hf_path.split("/", 3)
            return parts[3] if len(parts) > 3 else ""
        return hf_path
    rest = hf_path[idx + len(repo_id):]
    if rest.startswith("@"):
        # Drop revision segment up to first '/'
        rest = rest.split("/", 1)[1] if "/" in rest else ""
    else:
        rest = rest.lstrip("/")
    return rest


def example_main() -> None:
    bucket = os.getenv("SAIR_S3_BUCKET", "your-bucket")
    region = os.getenv("AWS_DEFAULT_REGION")
    hf_token = _env_token()

    cfg = HFS3Config(s3_bucket=bucket, s3_region=region, hf_token=hf_token)
    sync = SAIRSync(HFS3Streamer(cfg))

    sync.streamer.ensure_bucket_exists()

    sync.copy_parquet(dest_prefix="sair")

    sync.copy_structures_compressed(dest_prefix="sair", subset=None, workers=4)


if __name__ == "__main__":
    example_main()
