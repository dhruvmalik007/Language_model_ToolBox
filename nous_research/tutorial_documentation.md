# Hermes‑4 AgentInstruct‑style Graph Agent Tutorial (Short)

This tutorial shows how to build a minimal AgentInstruct‑style “generative teaching” pipeline aligned with Hermes‑4 Section 2 (post‑training data) using:

- Hugging Face `datasets` for seed data, cleaning, and deduplication.
- LangChain for an agentic, graph‑like workflow with judge/reflect loops.

Code lives in `nous_research/hermes4_agentinstruct_demo/` and produces small synthetic instruction‑answer pairs from raw texts, demonstrating the core ideas of Hermes‑4’s DataForge graphs and AgentInstruct flows without long‑running data generation.

## References (grounding)

- AgentInstruct: Toward Generative Teaching with Agentic Flows (arXiv:2407.03502) — graph‑based agentic flows that synthesize prompts and responses from raw documents.
- AgentInstruct GitHub: https://github.com/wang-research-lab/agentinstruct (pipeline structure, generation → reasoning → formatting).
- Hermes‑4 Technical Report (arXiv:2508.18255) — Section 2+ describes DataForge (graph‑based synthesis over seed data), semantic dedup, rejection sampling with task‑specific verifiers, and training refinements (loss masking, length‑control, packing).

These notes were prepared by scraping the above sources and summarizing Hermes‑4 Sec. 2+ with search assistance.

## What you’ll build

A compact DAG‑like pipeline:

- Transform: convert a seed passage into a target style (e.g., Wikipedia section, rap lyrics, abstract) while preserving core facts.
- InstructionGen: generate either a contextual or standalone instruction conditioned on the transformed passage.
- AnswerGen: produce an answer; keep it concise and grounded.
- Judge: grade adherence/coherence/grounding (1–10).
- Reflect: revise based on judge feedback; accept if rating ≥ 7; else drop.

Output is a JSONL with fields capturing seed, transformation, instruction, answer, and judge metadata.

## Setup

- Path: `nous_research/hermes4_agentinstruct_demo/`
- Install:
  ```bash
  pip install -r nous_research/hermes4_agentinstruct_demo/requirements.txt
  ```
- Optional LLM backends (defaults to a deterministic mock backend):
  - OpenAI: set `DEMO_USE_OPENAI=true` and `OPENAI_API_KEY`, optional `DEMO_OPENAI_MODEL` (default: `gpt-4o-mini`).
  - Local HF pipeline: set `DEMO_USE_LOCAL_HF=true`, optional `DEMO_HF_MODEL` (default: `sshleifer/tiny-gpt2`).

## Quickstart

- Mock (no keys needed):
  ```bash
  python nous_research/hermes4_agentinstruct_demo/run_demo.py \
    --dataset_name ag_news --sample_n 20 --limit 10 \
    --out out/agentinstruct_demo.jsonl
  ```
- OpenAI backend:
  ```bash
  export DEMO_USE_OPENAI=true OPENAI_API_KEY=sk-... DEMO_OPENAI_MODEL=gpt-4o-mini
  python nous_research/hermes4_agentinstruct_demo/run_demo.py --limit 10
  ```
- Local HF backend:
  ```bash
  export DEMO_USE_LOCAL_HF=true DEMO_HF_MODEL=sshleifer/tiny-gpt2
  python nous_research/hermes4_agentinstruct_demo/run_demo.py --limit 5
  ```

The script writes `out/agentinstruct_demo.jsonl` and prints the active LLM backend.

## Data pipeline (Hermes‑4 Sec. 2 alignment)

- Load seeds with Hugging Face `datasets` (`ag_news` default) via `dataset_utils.load_clean_dedup_seeds()`.
- Clean & filter: whitespace normalization and length constraints.
- Deduplication:
  - Hash‑based exact dedup by default.
  - Optional semantic dedup with `sentence-transformers` at cosine threshold (default 0.7), echoing Hermes‑4’s semantic dedup prior to graph synthesis.

File: `nous_research/hermes4_agentinstruct_demo/dataset_utils.py`

## Agentic DAG (AgentInstruct/DataForge‑style)

- File: `nous_research/hermes4_agentinstruct_demo/agent_workflow.py`
- Nodes:
  - `TransformNode` — style‑preserving transform of seed text.
  - `InstructionGenNode` — contextual vs standalone instruction generation.
  - `AnswerGenNode` — grounded answer.
  - `JudgeNode` — critique + `Rating: [[N]]` extraction; accept if N ≥ 7.
  - `ReflectorNode` — revise answer using judge feedback; limited self‑reflections.
- Orchestrator: `AgentInstructMiniPipeline` with `synthesize_batch()` and `save_jsonl()`.
- Entrypoint: `run_demo.py` wires seeds → DAG → JSONL.

This mimics DataForge’s graph‑based flows (Hermes‑4 Sec. 2.1–2.2) and AgentInstruct’s generate→reason→evaluate loop on small scale, suitable for fast, local demonstrations.

## Output schema (JSONL)

Each line includes (subset):

- `seed`
- `transform_mode`, `transformed_passage`
- `instruction_mode`, `instruction`
- `answer`
- `judge_explanation`, `judge_rating`, `accepted`

## How this maps to Hermes‑4 training (Sec. 3 pointers)

While this repo does not train a model, the generated JSONL can be adapted to Hermes‑4 training practices:

- Loss masking: during SFT, mask out user/system prompts and keep loss only on assistant outputs; optionally mask thinking spans.
- Length‑control fine‑tuning: include task hints (e.g., “answer in ≤120 tokens”) and evaluate compliance; later train a small head or use reward shaping to encourage target lengths.
- Efficient packing: pack multiple short samples per sequence window to reduce padding waste.

You can also add explicit rationale delimiters (e.g., `<think>…</think>`) if you intend to train reasoners with masked thoughts.

## Extending quality control (Hermes‑4 Sec. 2.2)

- Rejection sampling: keep only `accepted` samples; optionally raise the score threshold or add task‑specific verifiers (math checkers, code execution, citation matchers).
- Multiple trajectories: store intermediate attempts and final accepted answer for richer training signals.

## Repository layout

- `nous_research/hermes4_agentinstruct_demo/`
  - `requirements.txt` — dependencies
  - `dataset_utils.py` — seed loading, cleaning, dedup
  - `langchain_agents.py` — pluggable LLM backends (OpenAI, HF local, mock)
  - `agent_workflow.py` — Transform → Instruction → Answer → Judge ↔ Reflect
  - `run_demo.py` — CLI to run the pipeline

## Notes & limitations

- This is a compact teaching demo; it does not implement large‑scale crawling, tool‑augmented agents, or full DataForge graph authoring.
- The judge is LLM‑based and heuristic; for production you should add structured verifiers and automated format/constraint checks.
- The mock backend allows running anywhere but won’t generate meaningful content.

## Next steps

- Add task‑specific verifiers (math/format_checkers) and richer node taxonomy (e.g., tool‑use nodes).
- Emit rationale/final‑answer fields explicitly for masked‑loss training.
- Scale seed sources beyond `ag_news` and layer curriculum controls.
