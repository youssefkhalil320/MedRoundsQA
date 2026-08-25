import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple


Message = Dict[str, str]


def _split_model(spec: str) -> Tuple[str, str]:
    aliases = {
        "gpt-4o": "openai:gpt-4o-2024-08-06",
        "deepseek-chat": "deepseek:deepseek-chat",
        "gemini-2.5-flash": "gemini:gemini-2.5-flash",
        "claude-sonnet-4": "anthropic:claude-sonnet-4-20250514",
    }
    spec = aliases.get(spec, spec)
    if ":" not in spec:
        raise ValueError(
            "Model must use provider:model syntax, for example "
            "openai:gpt-4o-2024-08-06 or vllm:org/model."
        )
    return tuple(spec.split(":", 1))  # type: ignore[return-value]


class Backend(ABC):
    def __init__(self, model: str):
        self.model = model

    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> str:
        raise NotImplementedError


class OpenAICompatibleBackend(Backend):
    def __init__(self, model: str, api_key_env: str, base_url: Optional[str] = None):
        super().__init__(model)
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"{api_key_env} is not set.")
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, messages, temperature, top_p, max_tokens):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as first_error:
            # Some reasoning models do not expose sampling controls.
            for key in ("temperature", "top_p"):
                kwargs.pop(key, None)
            try:
                response = self.client.chat.completions.create(**kwargs)
            except Exception:
                raise first_error
        return (response.choices[0].message.content or "").strip()


class AnthropicBackend(Backend):
    def __init__(self, model: str):
        super().__init__(model)
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        from anthropic import Anthropic

        self.client = Anthropic(api_key=api_key)

    def generate(self, messages, temperature, top_p, max_tokens):
        system = "\n\n".join(item["content"] for item in messages if item["role"] == "system")
        conversation = [item for item in messages if item["role"] != "system"]
        if not conversation or conversation[0]["role"] != "user":
            conversation.insert(0, {"role": "user", "content": "Begin."})
        response = self.client.messages.create(
            model=self.model,
            system=system,
            messages=conversation,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        return "".join(block.text for block in response.content if getattr(block, "type", "") == "text").strip()


class GeminiBackend(Backend):
    def __init__(self, model: str):
        super().__init__(model)
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        self.genai = genai

    def generate(self, messages, temperature, top_p, max_tokens):
        system = "\n\n".join(item["content"] for item in messages if item["role"] == "system")
        contents = []
        for item in messages:
            if item["role"] == "user":
                contents.append({"role": "user", "parts": [item["content"]]})
            elif item["role"] == "assistant":
                contents.append({"role": "model", "parts": [item["content"]]})
        model = self.genai.GenerativeModel(
            model_name=self.model,
            system_instruction=system,
            generation_config={
                "temperature": temperature,
                "top_p": top_p,
                "max_output_tokens": max_tokens,
            },
        )
        response = model.generate_content(contents)
        return (response.text or "").strip()


class VLLMBackend(Backend):
    def __init__(self, model: str):
        super().__init__(model)
        from transformers import AutoTokenizer
        from vllm import LLM

        tensor_parallel = int(os.getenv("VLLM_TENSOR_PARALLEL", "1"))
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.llm = LLM(model=model, trust_remote_code=True, tensor_parallel_size=tensor_parallel)

    def generate(self, messages, temperature, top_p, max_tokens):
        from vllm import SamplingParams

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        output = self.llm.generate([prompt], params, use_tqdm=False)
        return output[0].outputs[0].text.strip()


class MockBackend(Backend):
    """Deterministic backend used only for smoke tests."""

    def generate(self, messages, temperature, top_p, max_tokens):
        combined = "\n".join(item["content"] for item in messages[-3:]).lower()
        if "respond with exactly: correct or incorrect" in combined:
            return "correct"
        if "final turn" in combined or "maximum turns" in combined:
            return "Provisional diagnosis: mock diagnosis"
        if "private structured medical report" in "\n".join(item["content"] for item in messages[:2]).lower():
            return "I am not sure about that."
        return "Hello, how can I help you today?"


def create_backend(spec: str) -> Backend:
    provider, model = _split_model(spec)
    provider = provider.lower()
    if provider == "openai":
        return OpenAICompatibleBackend(model, "OPENAI_API_KEY")
    if provider == "deepseek":
        return OpenAICompatibleBackend(model, "DEEPSEEK_API_KEY", "https://api.deepseek.com")
    if provider == "openrouter":
        return OpenAICompatibleBackend(model, "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1")
    if provider == "anthropic":
        return AnthropicBackend(model)
    if provider == "gemini":
        return GeminiBackend(model)
    if provider == "vllm":
        return VLLMBackend(model)
    if provider == "mock":
        return MockBackend(model)
    raise ValueError(f"Unsupported provider: {provider}")
