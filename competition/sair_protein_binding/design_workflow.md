 # SAIR: Direct Hugging Face → S3 Streaming (fsspec/s3fs)

 This workflow implements a zero-local-disk streaming path from the Hugging Face Hub to Amazon S3 using fsspec. It replaces ad‑hoc local downloads + boto3 uploads with a single, memory‑efficient stream copy.

 - **Module**: `competition/sair_protein_binding/hf_s3_stream_sync.py`
 - **Key classes**: `HFS3Streamer`, `SAIRSync`, `HFS3Config`
 - **Capabilities**:
   - Stream-copy any file or glob from `datasets/<repo>` on the Hub to `s3://<bucket>/<key>`
   - Optional multi-threaded fan-out for many files
   - Bucket auto-creation (via boto3)
   - Progress bars and overwrite control

 ## Requirements
 - Python 3.9+
 - Install deps:
 ```bash
 pip install fsspec s3fs huggingface_hub boto3 tqdm
 ```

 ## Credentials and environment
 - **AWS** (for s3fs/boto3):
   - `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`
   - `AWS_DEFAULT_REGION` (e.g., `us-east-1`, `eu-west-1`)
 - **Hugging Face** (only needed for private repos):
   - `HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN`
 - Optional module-specific envs used in the example:
   - `SAIR_S3_BUCKET` (defaults to `your-bucket` if unset)

 ## HF filesystem paths (HfFileSystem)
 - General form used by fsspec’s HF filesystem:
   - `datasets/<org-or-user>/<dataset>[/<inner/path>]`
   - With revision: `datasets/<org-or-user>/<dataset>@<revision>/<inner/path>`
 - Because we instantiate the HF filesystem (`fsspec.filesystem('hf')`), we pass paths without the `hf://` scheme.
 - Examples for `SandboxAQ/SAIR`:
   - Parquet: `datasets/SandboxAQ/SAIR/sair.parquet`
   - Structures (glob): `datasets/SandboxAQ/SAIR/structures_compressed/*.tar.gz`
   - Specific revision: `datasets/SandboxAQ/SAIR@<branch-or-commit>/sair.parquet`

 ## Module structure
 - **`HFS3Config`**
   - `s3_bucket: str` — target bucket
   - `s3_region: Optional[str]` — AWS region; if unset, uses `AWS_DEFAULT_REGION`
   - `hf_token: Optional[str]` — HF token for private datasets
   - `s3fs_kwargs: Dict` — forwarded to `fsspec.filesystem('s3', **s3fs_kwargs)` (e.g., profiles, SSE)

 - **`HFS3Streamer`**
   - `ensure_bucket_exists()` — creates bucket if missing (handles `us-east-1` special case)
   - `build_hf_path(repo_id, inner_path, repo_type='datasets', revision=None)` → `datasets/<repo>@rev/<inner>`
   - `list_files(repo_id, folder_or_glob, repo_type='datasets', revision=None)` → list of HF paths
   - `copy_file(repo_id, inner_path, dest_prefix='', repo_type='datasets', revision=None, chunk_bytes=8MB, overwrite=False, progress=True)` → `(s3_uri, bytes_written)`
   - `copy_many(repo_id, inner_paths, dest_prefix='', repo_type='datasets', revision=None, workers=4, ...)` → list of results

 - **`SAIRSync`** (dataset-specific convenience)
   - `copy_parquet(dest_prefix='sair', filename='sair.parquet', overwrite=False)`
   - `copy_structures_compressed(dest_prefix='sair', subset=None, overwrite=False, workers=4)`
     - `subset=None` copies all `*.tar.gz` from `structures_compressed/` (can be large)

 ## Quickstart example
 ```python
 import os
 from competition.sair_protein_binding.hf_s3_stream_sync import HFS3Config, HFS3Streamer, SAIRSync

 # Minimal config from env
 bucket = os.getenv("SAIR_S3_BUCKET", "your-bucket")
 region = os.getenv("AWS_DEFAULT_REGION")
 hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

 cfg = HFS3Config(s3_bucket=bucket, s3_region=region, hf_token=hf_token)
 streamer = HFS3Streamer(cfg)
 streamer.ensure_bucket_exists()

 sync = SAIRSync(streamer, repo_id="SandboxAQ/SAIR")

 # 1) Copy the parquet metadata
 sync.copy_parquet(dest_prefix="sair")

 # 2) Copy a subset of structures by exact filenames
 subset = [
     "structures_compressed/structs_00.tar.gz",
     "structures_compressed/structs_01.tar.gz",
 ]
 sync.copy_structures_compressed(dest_prefix="sair", subset=subset, workers=4)

 # 3) Or copy them all (large!)
 # sync.copy_structures_compressed(dest_prefix="sair", subset=None, workers=8)
 ```

 You can also call the built-in example runner in the module:
 ```bash
 python -m competition.sair_protein_binding.hf_s3_stream_sync
 ```

 ## S3 key layout
 - The destination S3 key is `dest_prefix + inner_path` within the repo.
 - Example: copying `structures_compressed/structs_00.tar.gz` with `dest_prefix='sair'` →
   - `s3://<bucket>/sair/structures_compressed/structs_00.tar.gz`

 ## Advanced options
 - **Concurrency**: `workers` in `copy_many`/`copy_structures_compressed` controls thread fan-out.
 - **Chunk size**: `chunk_bytes` in `copy_file` controls read/write chunking (default 8MB).
 - **Overwrite**: set `overwrite=True` to replace existing S3 keys; default skips existing.
 - **S3 client tuning** via `s3fs_kwargs` in `HFS3Config`, e.g.:
   ```python
   cfg = HFS3Config(
       s3_bucket=bucket,
       s3_region=region,
       hf_token=hf_token,
       s3fs_kwargs={
           # Use a profile
           # 'profile': 'myprofile',
           # Server-side encryption
           # 's3_additional_kwargs': {'ServerSideEncryption': 'AES256'},
       },
   )
   ```

 ## Troubleshooting
 - **HF 401/403**: Set `HF_TOKEN` for private datasets.
 - **S3 403/AccessDenied**: Check IAM permissions for `s3:HeadBucket`, `s3:PutObject`, etc.
 - **Bucket region errors**: Ensure `AWS_DEFAULT_REGION` matches or set `s3_region` in `HFS3Config`.
 - **Performance**: Increase `workers` and/or `chunk_bytes`. Beware API limits and bandwidth.
 - **Disable progress**: Pass `progress=False` to `copy_file`/`copy_many`.

 ## Validation (after copy)
 - With AWS CLI:
 ```bash
 aws s3 ls s3://$SAIR_S3_BUCKET/sair/ --recursive --human-readable --summarize
 ```

 ## Notes on prior scripts
 - The legacy scripts `s3_uploading_setup.py` and `setup_s3_integration.py` used local staging + boto3 upload.
 - Prefer `hf_s3_stream_sync.py` for direct streaming; it avoids disk usage and simplifies the flow.

