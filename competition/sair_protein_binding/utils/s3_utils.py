from typing import List, Tuple, Callable
import boto3
from botocore.exceptions import ClientError
import requests
import pandas as pd


def ensure_bucket(bucket: str, region: str):
    client = boto3.client("s3", region_name=region)
    try:
        client.head_bucket(Bucket=bucket)
        return
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code")
        if code and str(code) != "404":
            raise
    if region == "us-east-1":
        client.create_bucket(Bucket=bucket)
    else:
        client.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})


def multipart_upload_from_http(
    url: str,
    bucket: str,
    key: str,
    region: str,
    part_size: int = 8 * 1024 * 1024,
    cancel_cb: Callable[[], bool] | None = None,
    headers: dict | None = None,
):
    if cancel_cb is None:
        cancel_cb = lambda: False
    client = boto3.client("s3", region_name=region)
    mpu = client.create_multipart_upload(Bucket=bucket, Key=key)
    upload_id = mpu["UploadId"]
    parts = []
    part_number = 1
    try:
        with requests.get(url, stream=True, timeout=60, headers=headers or {}) as r:
            r.raise_for_status()
            buf = bytearray()
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if cancel_cb():
                    raise KeyboardInterrupt("Cancelled")
                if chunk:
                    buf.extend(chunk)
                if len(buf) >= part_size:
                    resp = client.upload_part(Bucket=bucket, Key=key, PartNumber=part_number, UploadId=upload_id, Body=bytes(buf))
                    parts.append({"ETag": resp["ETag"], "PartNumber": part_number})
                    part_number += 1
                    buf = bytearray()
            if buf:
                resp = client.upload_part(Bucket=bucket, Key=key, PartNumber=part_number, UploadId=upload_id, Body=bytes(buf))
                parts.append({"ETag": resp["ETag"], "PartNumber": part_number})
        client.complete_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id, MultipartUpload={"Parts": parts})
    except KeyboardInterrupt:
        client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        raise
    except Exception:
        client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        raise


def list_s3_objects(bucket: str, region: str, prefix: str, max_keys: int = 1000):
    try:
        client = boto3.client("s3", region_name=region)
        paginator = client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=bucket, Prefix=prefix, PaginationConfig={"PageSize": 1000})
        rows = []
        total = 0
        for page in page_iterator:
            contents = page.get("Contents", [])
            for obj in contents:
                rows.append({
                    "Key": obj.get("Key"),
                    "Size (MB)": round((obj.get("Size", 0) or 0) / (1024 * 1024), 3),
                    "LastModified": obj.get("LastModified"),
                    "StorageClass": obj.get("StorageClass"),
                })
                total += 1
                if total >= max_keys:
                    break
            if total >= max_keys:
                break
        df = pd.DataFrame(rows)
        info = f"Objects listed: {len(df)}"
        return df, info
    except ClientError as e:
        return pd.DataFrame(), f"ClientError: {e}"
    except Exception as e:
        return pd.DataFrame(), f"Error: {e}"
