from agent.core import StudyAgent
from agent.model import LocalModel, ToolCall

EXIT_WORDS = {"exit", "quit"}


def show_tool_result(call: ToolCall, result: str) -> None:
    print(f"  [tool] {call.name}({call.arguments})")
    print("  [result] " + result.replace("\n", "\n           "))


def main() -> None:
    print("Loading the model. The first time takes a few minutes...")
    agent = StudyAgent(LocalModel(), on_tool_result=show_tool_result)
    print("Ready. Type 'exit' to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in EXIT_WORDS:
            break
        if question:
            print(f"Agent: {agent.ask(question)}")


if __name__ == "__main__":
    main()
