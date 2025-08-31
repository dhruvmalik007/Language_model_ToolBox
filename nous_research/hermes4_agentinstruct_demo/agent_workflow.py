import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from langchain_agents import LLMClient


@dataclass
class GenerationConfig:
    max_self_reflections: int = 1  # judge->revise iterations
    temperature: float = 0.3
    seed: int = 42


class TransformNode:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, seed_text: str) -> Dict:
        # Keep it diverse but lightweight.
        transform_modes = [
            "wikipedia-style section",
            "rap lyrics inspired by the passage",
            "concise executive summary",
            "technical abstract",
        ]
        mode = random.choice(transform_modes)
        system = "You are a careful content transformer. Preserve factual grounding; avoid fabrication."
        user = (
            f"Transform the following passage into a {mode}.\n\n"
            f"Passage:\n{seed_text}\n\nRules:\n- Keep core facts.\n- Be concise.\n- Do not invent new entities."
        )
        out = self.llm.generate(system, user)
        return {"transformed_passage": out, "transform_mode": mode}


class InstructionGenNode:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, transformed_passage: str) -> Dict:
        flavors = [
            ("contextual", "Ask a question strictly grounded in the passage."),
            ("standalone", "Create a self-contained instruction inspired by the passage, without quoting it."),
        ]
        mode, directive = random.choice(flavors)
        system = "You design diverse instructions for reasoning datasets. Ensure clarity and evaluability."
        user = (
            f"{directive}\n\nPassage (for inspiration and/or grounding):\n{transformed_passage}\n\n"
            "Output a single instruction only."
        )
        instruction = self.llm.generate(system, user)
        return {"instruction": instruction, "instruction_mode": mode}


class AnswerGenNode:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, transformed_passage: str, instruction: str, instruction_mode: str) -> Dict:
        system = (
            "You are a reasoning assistant. Think step-by-step when needed, stay within the instruction scope,"
            " and keep answers concise and well structured."
        )
        if instruction_mode == "contextual":
            user = (
                f"Context:\n{transformed_passage}\n\n"
                f"Instruction:\n{instruction}\n\n"
                "Provide your best answer. If the instruction cannot be solved, say why."
            )
        else:
            user = (
                f"Instruction:\n{instruction}\n\n"
                "Provide your best answer. If the instruction cannot be solved, say why."
            )
        answer = self.llm.generate(system, user)
        return {"answer": answer}


class JudgeNode:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, instruction: str, answer: str) -> Dict:
        system = (
            "Act as an impartial judge. Rate the answer on 1-10 for: instruction adherence, coherence, grounding, and"
            " overall quality. Start with a 2-3 sentence critique. End with: Rating: [[N]]\n"
            "Only one rating token pair should appear."
        )
        user = (
            f"Instruction:\n{instruction}\n\n"
            f"Answer:\n{answer}\n\n"
            "Return your critique and final rating."
        )
        critique = self.llm.generate(system, user)
        # Extract rating if present
        rating = 6.0
        import re

        m = re.search(r"Rating:\s*\[\[(\d+(?:\.\d+)?)\]\]", critique)
        if m:
            try:
                rating = float(m.group(1))
            except Exception:
                pass
        accepted = rating >= 7.0
        return {"judge_explanation": critique, "judge_rating": rating, "accepted": accepted}


class ReflectorNode:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, instruction: str, answer: str, judge_explanation: str) -> Dict:
        system = "You revise answers according to a judge's critique while preserving correctness."
        user = (
            f"Instruction:\n{instruction}\n\n"
            f"Current Answer:\n{answer}\n\n"
            f"Judge Feedback:\n{judge_explanation}\n\n"
            "Revise the answer to address the critique while maintaining correctness and clarity."
        )
        revised = self.llm.generate(system, user)
        return {"answer": revised}


class AgentInstructMiniPipeline:
    """A small, DataForge/AgentInstruct-inspired flow to synthesize QA-like samples.

    Steps: Transform -> Instruction -> Answer -> (Judge <-> Reflect)* -> Accept/Drop
    """

    def __init__(self, llm: Optional[LLMClient] = None, config: Optional[GenerationConfig] = None):
        self.llm = llm or LLMClient()
        self.cfg = config or GenerationConfig()
        random.seed(self.cfg.seed)
        self.transform = TransformNode(self.llm)
        self.instructioner = InstructionGenNode(self.llm)
        self.answerer = AnswerGenNode(self.llm)
        self.judge = JudgeNode(self.llm)
        self.reflector = ReflectorNode(self.llm)

    def synthesize_one(self, seed_text: str) -> Optional[Dict]:
        transformed = self.transform.run(seed_text)
        instruct = self.instructioner.run(transformed["transformed_passage"])
        answer = self.answerer.run(
            transformed["transformed_passage"], instruct["instruction"], instruct["instruction_mode"]
        )
        judge = self.judge.run(instruct["instruction"], answer["answer"])

        reflections = 0
        while not judge["accepted"] and reflections < self.cfg.max_self_reflections:
            reflections += 1
            revised = self.reflector.run(instruct["instruction"], answer["answer"], judge["judge_explanation"])
            answer = {"answer": revised["answer"]}
            judge = self.judge.run(instruct["instruction"], answer["answer"])

        if not judge["accepted"]:
            return None  # drop low-quality sample

        record = {
            "seed": seed_text,
            **transformed,
            **instruct,
            **answer,
            **judge,
        }
        return record

    def synthesize_batch(self, seeds: List[str], limit: Optional[int] = None) -> List[Dict]:
        out: List[Dict] = []
        for s in seeds[: limit or len(seeds)]:
            rec = self.synthesize_one(s)
            if rec is not None:
                out.append(rec)
        return out

    @staticmethod
    def save_jsonl(path: str, records: List[Dict]) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
