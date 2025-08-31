import os
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

# Backends are optional to keep the demo runnable without keys or downloads.
# - OpenAI (via langchain-openai) if DEMO_USE_OPENAI=true and OPENAI_API_KEY is set
# - Local HF pipeline (transformers) if DEMO_USE_LOCAL_HF=true
# - Otherwise, fall back to a deterministic Mock backend


class LLMClient:
    """Lightweight LLM client with 3 backends: openai | hf_local | mock.

    Usage:
        llm = LLMClient()
        text = llm.generate(system_prompt, user_prompt)
    """

    def __init__(self):
        self.backend = self._choose_backend()
        self._openai = None
        self._hf_pipe = None

    @property
    def name(self) -> str:
        return self.backend

    def _choose_backend(self) -> str:
        use_openai = os.getenv("DEMO_USE_OPENAI", "false").lower() == "true"
        use_hf = os.getenv("DEMO_USE_LOCAL_HF", "false").lower() == "true"

        if use_openai and os.getenv("OPENAI_API_KEY"):
            return "openai"
        if use_hf:
            return "hf_local"
        return "mock"

    def _ensure_openai(self):
        if self._openai is not None:
            return
        try:
            from langchain_openai import ChatOpenAI  # lazy import

            model = os.getenv("DEMO_OPENAI_MODEL", "gpt-4o-mini")
            temperature = float(os.getenv("DEMO_TEMPERATURE", "0.2"))
            self._openai = ChatOpenAI(model=model, temperature=temperature)
        except Exception as e:
            # Fallback to mock if OpenAI cannot initialize
            print(f"[LLMClient] Falling back to mock backend (OpenAI init failed: {e})")
            self.backend = "mock"

    def _ensure_hf(self):
        if self._hf_pipe is not None:
            return
        try:
            from transformers import pipeline  # lazy import

            model_id = os.getenv("DEMO_HF_MODEL", "sshleifer/tiny-gpt2")
            self._hf_pipe = pipeline(
                "text-generation", model=model_id, max_new_tokens=160, do_sample=True, temperature=0.6
            )
        except Exception as e:
            print(f"[LLMClient] Falling back to mock backend (HF init failed: {e})")
            self.backend = "mock"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        if self.backend == "openai":
            self._ensure_openai()
            if self.backend != "openai":  # OpenAI failed, switched to mock
                return self.generate(system_prompt, user_prompt)
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            resp = self._openai.invoke(messages)
            return getattr(resp, "content", str(resp))

        if self.backend == "hf_local":
            self._ensure_hf()
            if self.backend != "hf_local":  # HF failed, switched to mock
                return self.generate(system_prompt, user_prompt)
            prompt = f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"
            out = self._hf_pipe(prompt)[0]["generated_text"]
            # Return only the assistant continuation if possible
            if "Assistant:" in out:
                return out.split("Assistant:", 1)[-1].strip()
            return out

        # Mock backend: deterministic template-return to keep the pipeline runnable
        return (
            "[MOCK OUTPUT]\n"
            f"SystemIntent: {system_prompt[:100]}...\n"
            f"UserPrompt: {user_prompt[:140]}...\n"
            "Assistant: This is a placeholder response for offline/demo runs."
        )
