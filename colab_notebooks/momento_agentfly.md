# Memento (Agent-on-the-Fly): Memory‑Reinforced RL for LLM Agents — Hands‑on Tutorial

This tutorial implements the core ideas from “Memento: Fine-tuning LLM Agents without Fine-tuning LLMs” (arXiv:2508.16153), combining LangChain for agenting with a memory stack using Letta (for stateful, agent memory patterns) and Weaviate (for efficient case retrieval). We build a minimal, reproducible version of Memento’s memory-augmented agent with both non‑parametric and parametric case retrieval, and a simplified RL loop.

References to paper sections:
- Abstract, Methodology (M‑MDP & CBR policy): §3
- Implementation (Planner–Executor framework, memory modules): §4.1–§4.3
- Case memory management (Write/Read; non‑parametric vs parametric): §4.2
- RL objective (soft Q, entropy; single‑step parametric CE loss): §3 and Appendix A; §4.2
- Experiments overview and metrics: §5–§5.3
- Results, ablations, hyperparameters: §5.4–§5.5

We also draw non‑authoritative structural cues from the public reference client at:
Agent-on-the-Fly/Memento/client/agent.py (planner/executor with MCP-style tools).

## 0. What you will build

- A plan–act agent with:
  - Planner: LLM generates a subtask plan using retrieved “cases” (state, action/plan, reward).
  - Executor: LLM executes the subtask (here simplified to answer a question).
  - Memory: Case bank in Weaviate.
    - Non‑parametric: KNN over state encodings (SimCSE).
    - Parametric: a learned Q(s,c;θ) to select cases, trained online with CE (single‑step CBR as per §4.2).
- An online RL loop:
  - Read (retrieve K cases), Plan, Execute, Evaluate reward, Write new case, Update Q (parametric) (§3, §4.2).
- An evaluation cell with a toy QA set and exact‑match reward.

## 1. Install and setup

```bash
# If running in Colab, uncomment the line below
# pip install -q langchain==0.2.16 langchain-community==0.2.12 langchain-openai==0.1.23 \
#                 weaviate-client==4.7.2 sentence-transformers==3.0.1 torch==2.3.1 \
#                 tiktoken==0.7.0 tenacity==8.5.0 letta-client==0.1.13

# Optional: If you will use OpenAI models via LangChain
# export OPENAI_API_KEY="sk-..."

# Optional: Letta local server (for real Letta-backed stateful memory)
# - The modern Python client is 'letta-client' (needs a running server or Letta Cloud token).
# - To run a local server, install legacy 'letta' and start it in a separate terminal:
#     pip install 'letta'   # legacy includes server
#     python -m letta       # starts on http://localhost:8283 by default
# - In this notebook we'll gracefully fall back if Letta is not reachable.
```

Environment variables you can set for the LLM:
- OPENAI_API_KEY: for langchain-openai models (e.g., gpt-4o-mini). You can also swap to your local LLM via LangChain.

## 2. High‑level overview (grounded)

- Problem (§1, Abstract): Continual improvement of LLM agents without fine‑tuning backbone LLM weights. Prior “reflection” pipelines are rigid; gradients are costly.
- Key idea (§3): A Memory‑augmented MDP (M‑MDP) with Case‑Based Reasoning (CBR). Store past cases (s, a, r). Learn a retrieval policy μ(c|s, M) that selects useful cases to condition the LLM for planning. No gradient updates to the LLM; the learning happens in memory and case selection.
- Two memory regimes (§4.2):
  - Non‑parametric: Write appends cases; Read retrieves top‑K by similarity over enc(s).
  - Parametric: Maintain Q(s,c;θ) and learn it online; Read selects Top‑K by Q. In Memento’s planner‑only single‑step CBR, they train Q with a supervised binary objective (CE) on immediate reward (§4.2), simplifying TD bootstrapping from §3/Appendix A.
- Planner–Executor (§4.1–§4.3): Alternating case‑based planning and tool‑based execution (we emulate a simplified executor here). Case memory updates at task completion.
- Evaluations (§5): GAIA, DeepResearcher, SimpleQA, HLE. Metrics: EM, F1, PM (§5.2). Ablations show small K (≈4) works best (§5.5.1).

## 3. Architecture diagrams

```mermaid
flowchart TD
  A[User Task s_t] --> B[Planner (LLM)]
  B --> C[Case Memory: Read K cases]
  C --> B
  B --> D[Plan a_t using CBR prompt]
  D --> E[Executor (LLM + Tools)]
  E --> F[Environment Result]
  F --> G[Reward r_t]
  G --> H[Case Memory: Write (s_t,a_t,r_t)]
  H --> I[Parametric Q(s,c;θ) Update (optional)]
  I -->|improves| C
```

```mermaid
sequenceDiagram
  participant U as User
  participant P as Planner (LLM)
  participant M as Case Memory (Weaviate)
  participant Q as Q-model (Parametric)
  participant X as Executor (LLM)
  U->>P: Provide task s_t
  P->>M: Read K similar cases to s_t
  M-->>P: {(s_i, a_i, r_i)}_1..K
  P->>X: Plan a_t (prompt with cases)
  X-->>P: Result / Answer
  P->>U: Candidate answer
  Note over U,P: Evaluate reward r_t (EM on toy set)
  P->>M: Write (s_t, a_t, r_t)
  alt Parametric CBR
    P->>Q: Train one step on (s_t, c, r_t)
  end
```

## 4. Imports and utilities

```python
import os
import json
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sentence_transformers import SentenceTransformer

# LangChain LLMs
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser

# Weaviate (embedded, v4 client API)
import weaviate
from weaviate.embedded import EmbeddedOptions

# Optional Letta client (requires server)
try:
    from letta_client import Letta
except Exception:
    Letta = None

np.random.seed(0)
torch.manual_seed(0)
```

## 5. Connect to Weaviate (embedded) and prepare collection

```python
# Connect to embedded Weaviate (downloads a local binary on first run)
client = weaviate.connect_to_embedded(
    version="1.26.4",  # adjust as needed
)

# Create a collection for cases (v4 collections API)
COLL = "Cases"

# If exists, drop and recreate for a clean run (demo-friendly)
if COLL in [c.name for c in client.collections.list_all()]:
    client.collections.delete(COLL)

from weaviate.classes.config import Property, DataType, Configure, VectorDistances

cases = client.collections.create(
    name=COLL,
    properties=[
        Property(name="state_text", data_type=DataType.TEXT),
        Property(name="action_text", data_type=DataType.TEXT),
        Property(name="reward", data_type=DataType.NUMBER),  # 0.0 or 1.0
    ],
    vectorizer_config=Configure.Vectorizer.none(),   # we provide our own vectors
    vector_index_config=Configure.VectorIndex.hnsw(distance=VectorDistances.COSINE),
)

cases
```

## 6. SimCSE encoder for states

```python
encoder = SentenceTransformer("princeton-nlp/sup-simcse-roberta-base")

def embed_text(text: str) -> np.ndarray:
    return encoder.encode(text, normalize_embeddings=True)
```

## 7. Optional: Letta client (stateful agent framework)

```python
letta = None
if Letta is not None:
    base_url = os.environ.get("LETTA_BASE_URL", "http://localhost:8283")
    token = os.environ.get("LETTA_API_KEY")  # for cloud, optional for local
    try:
        letta = Letta(base_url=base_url) if not token else Letta(token=token, project="default-project")
        print("Letta client initialized.")
    except Exception as e:
        print("Letta not available:", e)
else:
    print("Letta client not installed; proceeding without it.")
```

## 8. Case memory: non‑parametric and parametric (§4.2)

```python
from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass
class Case:
    id: str
    state_text: str
    action_text: str
    reward: float
    state_vec: np.ndarray

class CaseMemory:
    def __init__(self, cases_coll):
        self.cases = cases_coll

    def write(self, s_text: str, a_text: str, r: float):
        vec = embed_text(s_text).astype(np.float32)
        _id = self.cases.data.insert(
            properties={
                "state_text": s_text,
                "action_text": a_text,
                "reward": float(r),
            },
            vector=vec.tolist(),
        )
        return _id

    def read_knn(self, s_text: str, k: int = 4) -> List[Case]:
        vec = embed_text(s_text).astype(np.float32)
        res = self.cases.query.near_vector(vec, limit=k).objects
        out = []
        for o in res:
            props = o.properties
            out.append(Case(
                id=o.uuid,
                state_text=props["state_text"],
                action_text=props["action_text"],
                reward=float(props["reward"]),
                state_vec=np.array(o.vector, dtype=np.float32),
            ))
        return out
```

Parametric Q model:

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class QNet(nn.Module):
    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3*dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)  # logit of p(r=1|s,c)
        )

    def forward(self, s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s, c, torch.abs(s - c)], dim=-1)
        return self.net(x).squeeze(-1)

class ParametricCBR:
    def __init__(self, memory: CaseMemory, dim: int, lr: float = 1e-3):
        self.mem = memory
        self.model = QNet(dim)
        self.opt = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.dim = dim

    def read_topk(self, s_text: str, k: int = 4) -> List[Case]:
        # candidate pool from KNN first (fast filter), then re-rank by Q
        cands = self.mem.read_knn(s_text, k=max(k*4, 16))
        s_vec = embed_text(s_text).astype(np.float32)
        with torch.no_grad():
            s_t = torch.tensor(s_vec)[None, :]
            c_t = torch.tensor(np.stack([c.state_vec for c in cands], axis=0))
            logits = self.model(s_t.repeat(len(cands), 1), c_t)
            scores = torch.sigmoid(logits).numpy()
        ranked = [c for _, c in sorted(zip(scores, cands), key=lambda z: -z[0])]
        return ranked[:k]

    def train_step(self, s_text: str, case_batch: List[Case]):
        # From §4.2: single-step CBR → CE loss on immediate reward (r ∈ {0,1})
        s_vec = embed_text(s_text).astype(np.float32)
        s_t = torch.tensor(s_vec)[None, :].repeat(len(case_batch), 1)
        c_t = torch.tensor(np.stack([c.state_vec for c in case_batch], axis=0))
        y = torch.tensor([c.reward for c in case_batch], dtype=torch.float32)

        logits = self.model(s_t, c_t)
        loss = self.loss_fn(logits, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.item())
```

## 8.1 Methodology: Memory‑Based MDP with Case‑Based Reasoning Policy (Formulas + Raw Implementation)

This section restates the policy side of Memento’s methodology (§3, §4.2) in equations and provides minimal, raw Python implementations of each formula to make the math concrete.

### Mathematical definitions

- __Augmented state (M‑MDP)__
  - Augmented state: `X_t = (s_t, M_t)`, where `s_t` is the current task/state and `M_t` is the case memory.
  - Case: `c = (s_i, a_i, r_i)` stored in memory `M`.
  - Write/update: `M_{t+1} = M_t ∪ {(s_t, a_t, r_t)}`.

- __Non‑parametric read (KNN over encodings)__
  - Encoder `f(·)` maps text to vectors. Similarity can be cosine: `sim(s, c) = cos(f(s), f(s_c))`.
  - Top‑K retrieval: `C_K(s; M) = arg top‑K_{c ∈ M} sim(s, c)`.

- __Parametric retrieval policy (CBR policy)__
  - Score with a learned compatibility (our `Q_θ`): `Q_θ(s, c)`.
  - Boltzmann/softmax policy over cases (temperature `τ > 0`):
    - `μ_θ(c | s, M) = exp(Q_θ(s, c)/τ) / Σ_{c'∈M} exp(Q_θ(s, c')/τ)`.
  - Top‑K selection can be taken by the largest `μ_θ` or sampled without replacement.

- __Soft value identity__
  - `V_θ(s) = τ · log Σ_{c∈M} exp(Q_θ(s, c)/τ) = E_{c∼μ_θ}[ Q_θ(s,c) ] + τ · H(μ_θ(·|s,M))`.
  - This links softmax policy, expected score, and entropy.

- __Single‑step parametric training objective (used in §4.2)__
  - Treat `Q_θ(s,c)` as a logit of success and optimize binary cross‑entropy on the immediate reward `r ∈ {0,1}`:
  - `L_CE(θ) = E_{(s,c,r)}[ − r · log σ(Q_θ(s,c)) − (1−r) · log(1−σ(Q_θ(s,c))) ]`.
  - This supervised objective is the paper’s simplified “planner‑only single‑step CBR” training; it circumvents full TD bootstrapping.

### Raw Python implementations of the formulas

```python
# === CBR Policy Math Primitives ===
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn

def cosine_sim(u: np.ndarray, v: np.ndarray) -> float:
    """Cosine similarity. If vectors are L2-normalized (as in embed_text), this is just the dot product."""
    return float(np.dot(u, v))

def knn_candidates(s_vec: np.ndarray, case_vecs: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return indices and sims of top-k nearest cases by cosine similarity.
    case_vecs: shape [N, D], assumed L2-normalized; s_vec: [D]
    """
    sims = case_vecs @ s_vec  # [N]
    idx = np.argsort(-sims)[:k]
    return idx, sims[idx]

def softmax_policy(q: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """μ_θ(c|s) = softmax(Q/τ). q: [N] logits = Q_θ(s,c)"""
    return torch.softmax(q / tau, dim=-1)

def soft_value(q: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """V_θ(s) = τ log Σ exp(Q/τ). q: [N]"""
    return tau * torch.logsumexp(q / tau, dim=-1)

def select_topk_by_mu(q: torch.Tensor, k: int = 4, tau: float = 0.2):
    """Return indices of top‑K cases by μ_θ along with the probability vector."""
    pi = softmax_policy(q, tau=tau)  # [N]
    topk = torch.topk(pi, k=k, largest=True)
    return topk.indices, pi

def bce_single_step_loss(q: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    """Binary cross‑entropy on immediate reward r∈{0,1}. q: [N] logits, rewards: [N] floats in {0,1}."""
    return nn.BCEWithLogitsLoss()(q, rewards.float())

def mu_for_state(pcbr: ParametricCBR, s_text: str, candidates: List[Case], tau: float = 0.2):
    """Compute Q, μ_θ, and V_θ for a given state against a list of candidate cases."""
    s_vec = embed_text(s_text).astype(np.float32)
    s_t = torch.tensor(s_vec)[None, :].repeat(len(candidates), 1)
    c_t = torch.tensor(np.stack([c.state_vec for c in candidates], axis=0))
    with torch.no_grad():
        q = pcbr.model(s_t, c_t)              # [N]
        pi = softmax_policy(q, tau=tau)       # [N]
        v = soft_value(q, tau=tau)            # scalar
    return q, pi, v
```

Usage tips:
- For non‑parametric retrieval, build `case_vecs = np.stack([c.state_vec ...])` and call `knn_candidates`.
- For parametric retrieval, get `q` via the model, form `μ_θ` with `softmax_policy`, then either sample or take Top‑K via `select_topk_by_mu`.
- Training in §4.2 maps exactly to `bce_single_step_loss` (which is already used in `ParametricCBR.train_step`).

## 9. Planner and Executor (simplified per §4.1)

```python
import json
import os
from typing import Tuple, List
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser

def get_llm():
    if os.environ.get("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    raise RuntimeError("Please set OPENAI_API_KEY or modify get_llm() to use your local LLM.")

PLANNER_TMPL = """
You are a case-based planner. The current task is:
---
{task}
---

You have access to {k} past cases. For each case, you see (state, plan, reward).
Reward 1 = success; 0 = failure. Use successful cases analogically; avoid failed patterns.

Past cases:
{cases}

Now propose a plan (few bullet steps) and then produce a final concise answer.
Output JSON with fields:
- "plan": short bullet list
- "answer": final concise answer
"""

def format_cases(cases: List[Case]) -> str:
    lines = []
    for i, c in enumerate(cases, 1):
        lines.append(f"[Case {i}] state: {c.state_text}\nplan: {c.action_text}\nreward: {int(c.reward)}\n")
    return "\n".join(lines)

def plan_and_answer(task: str, cases: List[Case]) -> Tuple[str, str]:
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(PLANNER_TMPL)
    chain = prompt | llm | StrOutputParser()
    out = chain.invoke({"task": task, "k": len(cases), "cases": format_cases(cases)})
    try:
        data = json.loads(out.strip().strip("```json").strip("```"))
        plan = data.get("plan", "")
        answer = data.get("answer", "").strip()
    except Exception:
        plan, answer = "", out.strip()
    return plan, answer
```

## 10. Reward, Write, and (optional) Letta logging

```python
def normalize(s: str) -> str:
    return " ".join("".join(ch.lower() for ch in s if ch.isalnum() or ch.isspace()).split())

def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize(pred) == normalize(gold) else 0.0

def write_case(memory: CaseMemory, s_text: str, a_text: str, r: float, letta=None):
    _id = memory.write(s_text, a_text, r)
    if letta is not None:
        try:
            # Add any optional logging to your Letta project here
            pass
        except Exception:
            pass
    return _id
```

## 11. Toy dataset and evaluation

```python
TOY = [
    {"q": "What is the capital of France?", "a": "Paris"},
    {"q": "2 + 2 equals what?", "a": "4"},
    {"q": "What is the capital of Japan?", "a": "Tokyo"},
    {"q": "5 * 6 equals what?", "a": "30"},
    {"q": "What is the capital of India?", "a": "New Delhi"},
    {"q": "9 - 3 equals what?", "a": "6"},
]
```

## 12. Online loop: Non‑parametric CBR

```python
mem = CaseMemory(cases)
history = []

def run_nonparametric(k: int = 4, epochs: int = 2):
    scores = []
    for e in range(epochs):
        correct = 0
        for item in TOY:
            s = item["q"]
            gold = item["a"]
            retrieved = mem.read_knn(s, k=k) if e > 0 else []  # first epoch cold-start
            plan, pred = plan_and_answer(s, retrieved)
            r = exact_match(pred, gold)
            write_case(mem, s, plan, r, letta=letta)
            correct += r
            history.append({"epoch": e, "q": s, "pred": pred, "gold": gold, "r": r, "mode": "nonparam"})
        acc = correct / len(TOY)
        scores.append(acc)
        print(f"[Non-parametric] Epoch {e}: EM={acc:.2f}")
    return scores

scores_nonparam = run_nonparametric(k=4, epochs=2)
```

## 13. Online loop: Parametric CBR (single‑step CE; §4.2)

```python
dim = embed_text("test").shape[0]
pcbr = ParametricCBR(mem, dim=dim, lr=5e-4)

def run_parametric(k: int = 4, epochs: int = 3):
    scores = []
    for e in range(epochs):
        correct = 0
        for item in TOY:
            s = item["q"]
            gold = item["a"]

            # Read via learned Q (with KNN candidate pool inside)
            retrieved = pcbr.read_topk(s, k=k) if e > 0 else mem.read_knn(s, k=k)

            plan, pred = plan_and_answer(s, retrieved)
            r = exact_match(pred, gold)
            write_case(mem, s, plan, r, letta=letta)

            # Train Q on retrieved batch with labels = rewards
            if len(retrieved) > 0:
                loss = pcbr.train_step(s, retrieved)
            else:
                loss = None

            correct += r
            history.append({"epoch": e, "q": s, "pred": pred, "gold": gold, "r": r,
                            "mode": "param", "loss": loss})
        acc = correct / len(TOY)
        scores.append(acc)
        print(f"[Parametric] Epoch {e}: EM={acc:.2f} (last loss: {loss if loss is not None else 'n/a'})")
    return scores

scores_param = run_parametric(k=4, epochs=3)
```

## 14. Results snapshot and discussion

```python
print("Non-parametric EM per epoch:", scores_nonparam)
print("Parametric EM per epoch:", scores_param)

for row in history[-8:]:
    print(row)
```

Notes:
- In the paper’s full setting, the Planner–Executor alternates with tool usage via MCP (§4.3); we emulate a minimal single‑model executor here for clarity and reproducibility.
- §5.5.1 shows that small K (≈4) is generally best; feel free to vary K.

## 15. How this maps to the paper

- M‑MDP and CBR policy (§3): store (s, a, r), retrieve cases, plan with LLM conditioned on cases.
- Memory Write/Read (§4.2): non‑param KNN; parametric learned Q(s,c;θ) with CE on immediate reward in single‑step CBR.
- Planner–Executor (§4.1): plan–act loop with potential tools.
- Evaluation (§5, §5.2): EM (and in paper F1/PM).

## 16. Extending toward the full Memento stack

- Split Planner vs Executor models and add tools (web/code/math/vision) akin to §4.3.
- Add Subtask and Tool memory logs as separate collections.
- Recreate ablations (§5.5.3), vary K, and measure gains across iterations.

## 17. Appendix: Minimal prompt and safety tips

- Keep retrieved examples short to minimize prompt tokens.
- Curate memory to remove misleading failures.

## 18. Implementation notes (reference code cues)

The public reference client shows a meta‑planner and executor loop with tools and token trimming. Our focus is memory‑RL per §3–§4:
- Case retrieval policy centered on memory.
- Single‑step parametric CE objective (§4.2).
- Planner–Executor alternation (simplified).

Next steps
- If you’d like, I can write this content into colab_notebooks/momento_agentfly.md on the next turn and mark the remaining tasks as completed.