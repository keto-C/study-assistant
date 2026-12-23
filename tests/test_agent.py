import unittest

from agent import config
from agent.core import GAVE_UP_MESSAGE, StudyAgent
from agent.model import ModelReply, ToolCall, parse_reply


class ScriptedModel:
    def __init__(self, *replies: ModelReply) -> None:
        self._replies = list(replies)
        self.seen: list[list[dict]] = []

    def reply(self, messages, tools) -> ModelReply:
        self.seen.append(list(messages))
        return self._replies.pop(0)


def echo(text: str) -> str:
    return f"echo: {text}"


def broken() -> str:
    raise RuntimeError("secret details")


def call(name: str, **arguments: object) -> ModelReply:
    return ModelReply(text="", tool_calls=(ToolCall(name, arguments),))


class AgentTests(unittest.TestCase):
    def tool_message_after(self, reply: ModelReply) -> str:
        model = ScriptedModel(reply, ModelReply("done"))
        self.assertEqual(StudyAgent(model, [echo, broken]).ask("hi"), "done")
        return model.seen[1][-1]["content"]

    def test_answers_without_a_tool(self) -> None:
        self.assertEqual(StudyAgent(ScriptedModel(ModelReply("Hello!"))).ask("hi"), "Hello!")

    def test_tool_result_goes_back_to_the_model(self) -> None:
        self.assertEqual(self.tool_message_after(call("echo", text="a")), "echo: a")

    def test_mistakes_are_explained_to_the_model(self) -> None:
        self.assertIn("no tool 'fly'", self.tool_message_after(call("fly")))
        self.assertIn("wrong parameters", self.tool_message_after(call("echo", wrong=1)))
        self.assertIn("not valid JSON", self.tool_message_after(ModelReply("x", is_malformed=True)))

    def test_quotes_must_be_the_users_own_words(self) -> None:
        def save(date_quote: str) -> str:
            return "saved"

        for quote, expected in (("Next  friday.", "saved"), ("tomorrow", "Error: the user never")):
            model = ScriptedModel(call("save", date_quote=quote), ModelReply("done"))
            StudyAgent(model, [save]).ask("My essay is due next Friday!")
            self.assertTrue(model.seen[1][-1]["content"].startswith(expected))

    def test_tool_crash_does_not_leak_details(self) -> None:
        message = self.tool_message_after(call("broken"))
        self.assertIn("failed unexpectedly", message)
        self.assertNotIn("secret", message)

    def test_stops_when_the_model_never_answers(self) -> None:
        model = ScriptedModel(*[call("echo", text="a")] * config.MAX_STEPS)
        self.assertEqual(StudyAgent(model, [echo]).ask("hi"), GAVE_UP_MESSAGE)

    def test_remembers_the_conversation(self) -> None:
        model = ScriptedModel(ModelReply("one"), ModelReply("two"))
        agent = StudyAgent(model)
        agent.ask("first")
        agent.ask("second")
        self.assertEqual([m["content"] for m in model.seen[1][1:]], ["first", "one", "second"])


class ParseReplyTests(unittest.TestCase):
    def test_reads_tool_calls_and_hides_thinking(self) -> None:
        reply = parse_reply(
            '<think>hm</think><tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>'
            '<tool_call>{"name": "b"}</tool_call>'
        )
        self.assertEqual(reply.tool_calls, (ToolCall("a", {"x": 1}), ToolCall("b", {})))
        self.assertEqual(reply.text, "")

    def test_flags_malformed_calls(self) -> None:
        for block in ("<tool_call>{oops</tool_call>", '<tool_call>{"name": "a"', "<tool_call>[1]</tool_call>",
                      '<tool_call>{"arguments": {}}</tool_call>', '<tool_call>{"name":"a","arguments":[1]}</tool_call>'):
            with self.subTest(block=block):
                self.assertTrue(parse_reply(block).is_malformed)


if __name__ == "__main__":
    unittest.main()
