#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

from dataset_utils import load_clean_dedup_seeds
from agent_workflow import AgentInstructMiniPipeline, GenerationConfig


def parse_args():
    p = argparse.ArgumentParser(description="Mini AgentInstruct-style synthesis demo (Hermes-4 Section 2 aligned)")
    p.add_argument("--dataset_name", type=str, default="ag_news", help="HF dataset to draw seed passages from")
    p.add_argument("--split", type=str, default="train", help="Dataset split")
    p.add_argument("--text_column", type=str, default="text", help="Text column in the dataset")
    p.add_argument("--sample_n", type=int, default=20, help="Number of seed passages to sample")
    p.add_argument("--use_embedding_dedup", action="store_true", help="Use sentence-transformers dedup instead of hash")
    p.add_argument("--threshold", type=float, default=0.7, help="Cosine similarity threshold for semantic dedup")
    p.add_argument("--limit", type=int, default=10, help="Max number of synthetic samples to produce")
    p.add_argument("--max_self_reflections", type=int, default=1, help="Judge-Reflect iterations before dropping")
    p.add_argument("--out", type=str, default="out/agentinstruct_demo.jsonl", help="Output JSONL path")
    return p.parse_args()


def main():
    args = parse_args()

    seeds, stats = load_clean_dedup_seeds(
        dataset_name=args.dataset_name,
        split=args.split,
        text_column=args.text_column,
        sample_n=args.sample_n,
        use_embedding_dedup=args.use_embedding_dedup,
        threshold=args.threshold,
    )
    print("[load]", stats)

    cfg = GenerationConfig(max_self_reflections=args.max_self_reflections)
    pipe = AgentInstructMiniPipeline(config=cfg)
    print(f"[llm] backend={pipe.llm.name}")

    records = pipe.synthesize_batch(seeds, limit=args.limit)
    Path(os.path.dirname(args.out) or ".").mkdir(parents=True, exist_ok=True)
    AgentInstructMiniPipeline.save_jsonl(args.out, records)

    print(f"[done] wrote {len(records)} records -> {args.out}")
    if len(records) < args.limit:
        print("[notice] Some seeds may have been dropped by the judge.")


if __name__ == "__main__":
    main()
