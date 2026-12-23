import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from agent import config

Message = dict[str, Any]

TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
THINKING_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelReply:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    is_malformed: bool = False


class ChatModel(Protocol):
    def reply(
        self, messages: Sequence[Message], tools: Sequence[Callable[..., str]]
    ) -> ModelReply: ...


class LocalModel:
    def __init__(self, model_id: str = config.MODEL_ID) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype="auto", device_map="auto"
        )

    def reply(
        self, messages: Sequence[Message], tools: Sequence[Callable[..., str]]
    ) -> ModelReply:
        inputs = self._tokenizer.apply_chat_template(
            list(messages),
            tools=list(tools),
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)
        output = self._model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return parse_reply(self._tokenizer.decode(new_tokens, skip_special_tokens=True))


def parse_reply(raw_text: str) -> ModelReply:
    text = THINKING_PATTERN.sub("", raw_text).strip()
    try:
        tool_calls = tuple(
            _parse_tool_call(block) for block in TOOL_CALL_PATTERN.findall(text)
        )
    except (ValueError, KeyError, TypeError):
        return ModelReply(text=text, is_malformed=True)

    remaining_text = TOOL_CALL_PATTERN.sub("", text).strip()
    if "<tool_call>" in remaining_text:
        return ModelReply(text=text, is_malformed=True)
    return ModelReply(text=remaining_text, tool_calls=tool_calls)


def _parse_tool_call(block: str) -> ToolCall:
    data = json.loads(block)
    if not isinstance(data, dict):
        raise TypeError("A tool call must be a JSON object.")
    arguments = data.get("arguments") or {}
    if not isinstance(arguments, dict):
        raise TypeError("Tool arguments must be a JSON object.")
    return ToolCall(name=data["name"], arguments=arguments)
