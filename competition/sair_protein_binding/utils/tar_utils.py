import os
import tarfile
import requests
from typing import Callable


def is_safe_tar_member(member: tarfile.TarInfo, base_dir: str) -> bool:
    target_path = os.path.abspath(os.path.join(base_dir, member.name))
    return target_path.startswith(os.path.abspath(base_dir))


def stream_extract_tarfileobj(fileobj, dest_dir: str, cancel_cb: Callable[[], bool] | None = None):
    if cancel_cb is None:
        cancel_cb = lambda: False
    with tarfile.open(fileobj=fileobj, mode="r|gz") as tar:
        for member in tar:
            if cancel_cb():
                print("Cancellation requested during extraction.")
                break
            if not member.isfile():
                continue
            if not is_safe_tar_member(member, dest_dir):
                print(f"Skipping unsafe member: {member.name}")
                continue
            tar.extract(member, path=dest_dir)


session = requests.Session()

def stream_extract_tar_from_http(url: str, dest_dir: str, cancel_cb: Callable[[], bool] | None = None, headers: dict | None = None):
    if cancel_cb is None:
        cancel_cb = lambda: False
    with session.get(url, stream=True, timeout=60, headers=headers or {}) as r:
        r.raise_for_status()
        stream_extract_tarfileobj(r.raw, dest_dir, cancel_cb=cancel_cb)
