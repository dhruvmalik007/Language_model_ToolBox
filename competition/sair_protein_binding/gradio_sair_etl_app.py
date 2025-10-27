import os
import io
import sys
import logging
import pandas as pd
import gradio as gr
from typing import List, Optional, Tuple
from contextlib import redirect_stdout
import s3fs

# Ensure repository root is importable when running this file directly
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

logger = logging.getLogger("sair_etl_app")
if not logger.handlers:
    # Write to the original stdout so logs still show in the terminal
    # even inside redirect_stdout contexts used for UI log capture
    _h = logging.StreamHandler(stream=sys.__stdout__)
    _h.setLevel(logging.INFO)
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)

from competition.sair_protein_binding.utils.hf_utils import list_tar_files as hf_list_tars, hub_tar_url, build_hf_headers
from competition.sair_protein_binding.utils.s3_utils import ensure_bucket, multipart_upload_from_http, list_s3_objects as s3_list_objects
from competition.sair_protein_binding.utils.tar_utils import stream_extract_tar_from_http, stream_extract_tarfileobj
from competition.sair_protein_binding.utils.cif_utils import find_cif_files, parse_cif_stats

from competition.sair_protein_binding.setup_protein_binding_reading import (
    download_and_extract_sair_structures as extract_structures_locally,
)
from competition.sair_protein_binding.s3_uploading_setup import (
    download_and_extract_sair_structures as upload_structures_to_s3,
    load_sair_parquet,
)

REPO_ID = "SandboxAQ/SAIR"
REPO_FOLDER_STRUCTS = "structures_compressed"

# Simple global cancel flags (per action)
CANCEL = {
    "local_extract": False,
    "s3_upload": False,
    "s3_extract": False,
}


def hf_list_tar_files_update():
    files = hf_list_tars(REPO_ID, REPO_FOLDER_STRUCTS)
    logger.info("Loaded HF tar list: %d files", len(files))
    return gr.update(choices=files)


def run_local_extract(destination_dir: str, selected_files: Optional[List[str]], hf_token: str):
    buf = io.StringIO()
    status = ""
    with redirect_stdout(buf):
        try:
            subset = selected_files if selected_files else None
            # Streaming extraction without storing tar.gz files locally
            if subset is None:
                subset = hf_list_tars(REPO_ID, REPO_FOLDER_STRUCTS)
            os.makedirs(destination_dir, exist_ok=True)
            logger.info("Local extract start -> %s; files: %d", destination_dir, len(subset))
            for fname in subset:
                if CANCEL["local_extract"]:
                    print("Cancellation requested. Stopping local extraction.")
                    logger.info("Local extract cancelled")
                    status = "Cancelled"
                    break
                url = hub_tar_url(REPO_ID, REPO_FOLDER_STRUCTS, fname)
                print(f"Streaming and extracting {fname} -> {destination_dir}")
                headers = build_hf_headers(hf_token or os.getenv("HF_TOKEN"))
                stream_extract_tar_from_http(url, destination_dir, cancel_cb=lambda: CANCEL["local_extract"], headers=headers)
            if not status:
                status = "Completed"
                logger.info("Local extract completed -> %s", destination_dir)
        except Exception as e:
            status = f"Error: {e}"
            logger.exception("Local extract error: %s", e)
    logs = buf.getvalue()
    return status, logs


def run_s3_upload(temp_dir: str, bucket: str, region: str, selected_files: Optional[List[str]], hf_token: str):
    buf = io.StringIO()
    status = ""
    with redirect_stdout(buf):
        try:
            subset = selected_files if selected_files else None
            if subset is None:
                subset = hf_list_tars(REPO_ID, REPO_FOLDER_STRUCTS)
            ensure_bucket(bucket, region)
            logger.info("S3 upload start -> s3://%s/%s; region=%s; files=%d", bucket, REPO_FOLDER_STRUCTS, region, len(subset))
            for fname in subset:
                if CANCEL["s3_upload"]:
                    print("Cancellation requested. Stopping S3 upload.")
                    logger.info("S3 upload cancelled")
                    status = "Cancelled"
                    break
                key = f"{REPO_FOLDER_STRUCTS}/{fname}"
                url = hub_tar_url(REPO_ID, REPO_FOLDER_STRUCTS, fname)
                print(f"Streaming upload {fname} -> s3://{bucket}/{key}")
                logger.info("Uploading %s to s3://%s/%s", fname, bucket, key)
                headers = build_hf_headers(hf_token or os.getenv("HF_TOKEN"))
                multipart_upload_from_http(url=url, bucket=bucket, key=key, region=region, cancel_cb=lambda: CANCEL["s3_upload"], headers=headers)
            if not status:
                status = "Completed"
                logger.info("S3 upload completed -> s3://%s/%s", bucket, REPO_FOLDER_STRUCTS)
        except Exception as e:
            status = f"Error: {e}"
            logger.exception("S3 upload error: %s", e)
    logs = buf.getvalue()
    return status, logs


def cancel_action(kind: str):
    if kind in CANCEL:
        CANCEL[kind] = True
        return f"Cancel signal sent for {kind}"
    return "Unknown action"


def restart_action(kind: str):
    if kind in CANCEL:
        CANCEL[kind] = False
        return f"Ready to restart {kind}"
    return "Unknown action"


def list_s3_tar_keys(bucket: str, region: str, prefix: str):
    df, info = s3_list_objects(bucket, region, prefix, max_keys=5000)
    if df is None or df.empty:
        logger.info("S3 list empty for s3://%s/%s", bucket, prefix)
        # Clear any stale selection to avoid Gradio value-not-in-choices errors
        return gr.update(choices=[], value=[], interactive=True, visible=True), "", "Objects listed: 0; tar.gz keys: 0"
    keys = [k for k in df["Key"].tolist() if k.endswith(".tar.gz")]
    logger.info("S3 list found %d tar.gz under s3://%s/%s", len(keys), bucket, prefix)
    if keys:
        sample = keys[:10]
        logger.info("S3 tar.gz sample (up to 10): %s", sample)
    # Update choices and clear previous selection to keep value consistent
    keys_text = "\n".join(keys)
    summary = f"Objects listed: {len(df)}; tar.gz keys: {len(keys)}"
    return gr.update(choices=keys, value=[], interactive=True, visible=True), keys_text, summary


def extract_s3_tars_to_local(bucket: str, region: str, keys: List[str], dest_dir: str, manual_keys_text: str = ""):
    buf = io.StringIO()
    status = ""
    with redirect_stdout(buf):
        try:
            os.makedirs(dest_dir, exist_ok=True)
            fs = s3fs.S3FileSystem(anon=False)
            # Normalize keys input (can be None, str, or list[str])
            if keys is None:
                keys = []
            if isinstance(keys, str):
                keys = [keys]
            # If UI dropdown selection empty, try manual textarea
            if not keys and manual_keys_text:
                keys = [line.strip() for line in manual_keys_text.splitlines() if line.strip()]
            logger.info("S3 extract start -> %s; keys=%d", dest_dir, len(keys) if keys else 0)
            if keys:
                preview = keys[:10]
                logger.info("Extracting keys (up to 10 shown): %s", preview)
            if not keys:
                print("No keys selected for extraction.")
                logger.info("No keys selected; skipping extraction")
                return "No keys selected", buf.getvalue()
            for key in keys:
                if CANCEL["s3_extract"]:
                    print("Cancellation requested. Stopping S3 extraction.")
                    logger.info("S3 extract cancelled")
                    status = "Cancelled"
                    break
                s3_path = f"s3://{bucket}/{key}"
                print(f"Streaming extract {s3_path} -> {dest_dir}")
                logger.info("Extracting %s -> %s", s3_path, dest_dir)
                with fs.open(s3_path, "rb") as fobj:
                    stream_extract_tarfileobj(fobj, dest_dir, cancel_cb=lambda: CANCEL["s3_extract"])
            if not status:
                status = "Completed"
                logger.info("S3 extract completed -> %s", dest_dir)
        except Exception as e:
            status = f"Error: {e}"
            logger.exception("S3 extract error: %s", e)
    logs = buf.getvalue()
    return status, logs


def preview_parquet(cache_dir: str):
    try:
        logger.info("Parquet preview start from %s", cache_dir)
        df = load_sair_parquet(cache_dir)
        if df is None:
            logger.error("Parquet load failed from %s", cache_dir)
            return pd.DataFrame(), "Failed to load parquet"
        head = df.head(50)
        info = f"Rows: {len(df)}, Columns: {len(df.columns)}"
        logger.info("Parquet preview loaded: rows=%d cols=%d", len(df), len(df.columns))
        return head, info
    except Exception as e:
        logger.exception("Parquet preview error: %s", e)
        return pd.DataFrame(), f"Error: {e}"


def bedrock_stub(region: str, role_arn: str, base_model_id: str):
    plan = (
        "Bedrock fine-tuning integration is not yet implemented. "
        "Next steps: provision Bedrock permissions, define training config, "
        "prepare data in S3, and orchestrate jobs."
    )
    return plan



def build_ui():
    with gr.Blocks(title="SAIR Dataset ETL & S3 Manager") as demo:
        gr.Markdown("""
        # SAIR Dataset ETL & S3 Manager
        Manage SAIR downloads, local extraction, and S3 uploads. Preview parquet and browse S3. Bedrock training stub included.
        """)

        with gr.Tab("Explore"):
            cache_dir = gr.Textbox(value="data/sair_cache", label="Local cache directory")
            preview_btn = gr.Button("Preview sair.parquet")
            df_out = gr.Dataframe(label="Preview (head)")
            df_info = gr.Textbox(label="Info", interactive=False)
            preview_btn.click(preview_parquet, inputs=[cache_dir], outputs=[df_out, df_info])

        with gr.Tab("Local Extract"):
            dest_dir = gr.Textbox(value="data/sair_structures", label="Destination directory")
            files_box_local = gr.CheckboxGroup(label="Select .tar.gz files (optional) - click Refresh to load list")
            refresh_local = gr.Button("Refresh file list")
            start_local = gr.Button("Start Extraction (streaming)")
            stop_local = gr.Button("Stop Extraction")
            restart_local = gr.Button("Restart Ready")
            status_local = gr.Label(label="Status")
            logs_local = gr.Textbox(label="Logs", lines=15)
            hf_token_local = gr.Textbox(value="", label="HF Token (optional)", type="password")

            refresh_local.click(hf_list_tar_files_update, outputs=[files_box_local])
            start_local.click(run_local_extract, inputs=[dest_dir, files_box_local, hf_token_local], outputs=[status_local, logs_local])
            stop_local.click(lambda: cancel_action("local_extract"), outputs=[status_local])
            restart_local.click(lambda: restart_action("local_extract"), outputs=[status_local])

        with gr.Tab("S3 Upload"):
            temp_dir = gr.Textbox(value="data/sair_tmp", label="Temporary local directory")
            bucket = gr.Textbox(label="S3 Bucket")
            region = gr.Textbox(value="us-east-1", label="AWS Region")
            files_box_s3 = gr.CheckboxGroup(label="Select .tar.gz files (optional) - click Refresh to load list")
            refresh_s3 = gr.Button("Refresh file list")
            start_s3 = gr.Button("Start Upload to S3 (streaming, no local tar)")
            stop_s3 = gr.Button("Stop Upload")
            restart_s3 = gr.Button("Restart Ready")
            status_s3 = gr.Label(label="Status")
            logs_s3 = gr.Textbox(label="Logs", lines=15)
            hf_token_s3 = gr.Textbox(value="", label="HF Token (optional)", type="password")

            refresh_s3.click(hf_list_tar_files_update, outputs=[files_box_s3])
            start_s3.click(run_s3_upload, inputs=[temp_dir, bucket, region, files_box_s3, hf_token_s3], outputs=[status_s3, logs_s3])
            stop_s3.click(lambda: cancel_action("s3_upload"), outputs=[status_s3])
            restart_s3.click(lambda: restart_action("s3_upload"), outputs=[status_s3])

        with gr.Tab("S3 Browser"):
            b_bucket = gr.Textbox(label="S3 Bucket")
            b_region = gr.Textbox(value="us-east-1", label="AWS Region")
            b_prefix = gr.Textbox(value="structures_compressed/", label="Prefix")
            b_max = gr.Slider(1, 5000, value=1000, step=1, label="Max Keys")
            list_btn = gr.Button("List Objects")
            s3_df = gr.Dataframe(label="S3 Objects")
            s3_info = gr.Textbox(label="Info", interactive=False)
            list_btn.click(s3_list_objects, inputs=[b_bucket, b_region, b_prefix, b_max], outputs=[s3_df, s3_info])

            gr.Markdown("Extract remote .tar.gz archives directly from S3 to local directory")
            get_keys_btn = gr.Button("Load .tar.gz Keys")
            tar_keys = gr.Dropdown(choices=[], multiselect=True, label="Select remote .tar.gz keys", interactive=True)
            manual_keys_text = gr.Textbox(value="", lines=6, label="Manual keys (one per line)")
            dest_extract = gr.Textbox(value="data/sair_structures", label="Local destination for extraction")
            start_extract = gr.Button("Start S3->Local Extraction (streaming)")
            stop_extract = gr.Button("Stop Extraction")
            status_extract = gr.Label(label="Status")
            logs_extract = gr.Textbox(label="Logs", lines=12)

            get_keys_btn.click(list_s3_tar_keys, inputs=[b_bucket, b_region, b_prefix], outputs=[tar_keys, manual_keys_text, s3_info])
            start_extract.click(extract_s3_tars_to_local, inputs=[b_bucket, b_region, tar_keys, dest_extract, manual_keys_text], outputs=[status_extract, logs_extract])
            stop_extract.click(lambda: cancel_action("s3_extract"), outputs=[status_extract])

        with gr.Tab("Bedrock Training (stub)"):
            br_region = gr.Textbox(value="us-east-1", label="AWS Region")
            br_role = gr.Textbox(label="IAM Role ARN")
            br_model = gr.Textbox(value="hf/your-base-model", label="Base model ID")
            br_btn = gr.Button("Plan Fine-tuning")
            br_out = gr.Textbox(label="Plan")
            br_btn.click(bedrock_stub, inputs=[br_region, br_role, br_model], outputs=[br_out])

        with gr.Tab("CIF Analysis"):
            cif_dir = gr.Textbox(value="data/sair_structures/structures", label="Local CIF directory")
            refresh_cif = gr.Button("Refresh CIF files")
            cif_files = gr.Dropdown(label="Select CIF file")
            parse_btn = gr.Button("Parse & Visualize")
            stats_df = gr.Dataframe(label="Stats")
            stats_info = gr.Textbox(label="Info", interactive=False)
            viewer_html = gr.HTML(label="Viewer")

            refresh_cif.click(lambda p: gr.update(choices=find_cif_files(p)), inputs=[cif_dir], outputs=[cif_files])
            parse_btn.click(parse_cif_stats, inputs=[cif_files], outputs=[stats_df, stats_info, viewer_html])

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch()
