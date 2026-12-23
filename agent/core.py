import inspect
from collections.abc import Callable, Sequence
from datetime import date, timedelta

from agent import config
from agent.model import ChatModel, Message, ModelReply, ToolCall
from agent.tools import TOOLS, ToolError, today

SYSTEM_PROMPT = """You are a study assistant for a university student.

Decide for yourself whether a tool is needed:
- To save, show, remove or count days to deadlines, use the deadline tools.
- For questions about the user's lectures, notes or course topics, always search
  their notes before you explain anything.
- For other facts, or when the notes have nothing, search Wikipedia.
- For greetings and small talk, answer without a tool.

Rules:
- Base facts on tool results and say whether they came from the notes or Wikipedia.
- If a tool fails or finds nothing, say so honestly. Never invent a result.
- If a deadline has no clear title or date, ask the user instead of guessing.
- When a tool is needed, reply with only the tool call and no other text.
- Answer in short, clear English.

Today is {today}.
The coming days are: {coming_days}."""

INVALID_CALL_MESSAGE = (
    "Your tool call was not valid JSON. Send it again in the correct format, "
    "or answer without a tool."
)
GAVE_UP_MESSAGE = (
    "Sorry, I could not finish this request. Please try asking in a simpler way."
)

ToolObserver = Callable[[ToolCall, str], None]


class StudyAgent:
    def __init__(
        self,
        model: ChatModel,
        tools: Sequence[Callable[..., str]] = TOOLS,
        on_tool_result: ToolObserver | None = None,
    ) -> None:
        self._model = model
        self._tools = {tool.__name__: tool for tool in tools}
        self._on_tool_result = on_tool_result
        self._history: list[Message] = []
        self._user_text = ""

    def ask(self, question: str) -> str:
        self._history.append({"role": "user", "content": question})
        self._user_text += f"{_normalize(question)}\n"
        for _ in range(config.MAX_STEPS):
            reply = self._model.reply(
                [_system_message(today()), *self._history],
                list(self._tools.values()),
            )
            if reply.is_malformed:
                self._history += [
                    {"role": "assistant", "content": reply.text},
                    {"role": "user", "content": INVALID_CALL_MESSAGE},
                ]
            elif reply.tool_calls:
                self._run_tools(reply)
            else:
                return self._finish(reply.text or GAVE_UP_MESSAGE)
        return self._finish(GAVE_UP_MESSAGE)

    def _finish(self, answer: str) -> str:
        self._history.append({"role": "assistant", "content": answer})
        return answer

    def _run_tools(self, reply: ModelReply) -> None:
        self._history.append(
            {
                "role": "assistant",
                "content": reply.text,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    }
                    for call in reply.tool_calls
                ],
            }
        )
        for call in reply.tool_calls:
            result = self._run_tool(call)
            self._history.append({"role": "tool", "name": call.name, "content": result})
            if self._on_tool_result:
                self._on_tool_result(call, result)

    def _run_tool(self, call: ToolCall) -> str:
        tool = self._tools.get(call.name)
        if tool is None:
            return f"Error: there is no tool '{call.name}'. Use: {', '.join(self._tools)}."
        try:
            inspect.signature(tool).bind(**call.arguments)
        except TypeError as error:
            return f"Error: wrong parameters for '{call.name}': {error}."
        if not self._quotes_are_real(call):
            return (
                "Error: the user never said that. Do not guess. "
                "Ask the user for the missing information."
            )
        try:
            return tool(**call.arguments)
        except ToolError as error:
            return f"Error: {error}"
        except Exception as error:
            return f"Error: '{call.name}' failed unexpectedly ({type(error).__name__})."

    def _quotes_are_real(self, call: ToolCall) -> bool:
        return all(
            _normalize(str(value)) in self._user_text
            for name, value in call.arguments.items()
            if name.endswith("_quote")
        )


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .,!?\"'")


def _system_message(current_date: date) -> Message:
    coming_days = ", ".join(
        f"{day:%A} {day.isoformat()}"
        for day in (current_date + timedelta(days=offset) for offset in range(1, 8))
    )
    content = SYSTEM_PROMPT.format(
        today=f"{current_date:%A} {current_date.isoformat()}", coming_days=coming_days
    )
    return {"role": "system", "content": content}
