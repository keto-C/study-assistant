# Study Assistant

This is an AI agent that helps students keep track of their studies. You can tell it when an exam is, ask what your lecture notes say about a topic, or have it look something up on Wikipedia. It decides on its own which tool to use.

The project currently covers stage 2.

## Why this topic

Deadlines tend to be written down in one place, lecture notes sit in another, and everything else has to be searched for online. The idea here is simple: you ask a question in plain English, and the agent works out where to look.

## PEAS

**Performance measure.** The agent does well when it picks the right tool, saves deadlines with the correct name and date, and answers from the notes or Wikipedia instead of making things up. Getting there without unnecessary steps is a plus.

**Environment.** The user and their messages, the deadlines file, the lecture notes, Wikipedia and today's date.

**Actuators.** It can write a reply, save or remove a deadline, and send a search to the notes or to Wikipedia.

**Sensors.** It sees the user's messages, whatever the tools return, and the current date.

## The environment

- **Partially observable.** The agent only knows what you tell it and what its tools return, so it can't warn you about an exam you never mentioned.
- **Stochastic.** The same search can work today and fail tomorrow because the internet is down or Wikipedia has a problem.
- **Sequential.** A deadline saved now affects later answers, and the agent also remembers the earlier part of the conversation.
- **Dynamic.** Time passes and Wikipedia articles change even while the agent is doing nothing.
- **Discrete.** Messages, tools and dates are all separate, countable things.
- **Single-agent.** Only this agent makes decisions; the user is treated as part of the environment.
- **Known.** We know in advance what each tool does and what kind of result it gives back.

## What type of agent it is

It is a goal-based agent. The goal is to do what the user asked for. At each step the model looks at what it knows so far and decides whether it needs another tool or can already answer.

A simple reflex agent wouldn't work here. The environment is partially observable and sequential, so the latest message alone often isn't enough. A model-based reflex agent would remember the state, but it would still follow fixed rules. Because the environment is stochastic, the plan sometimes has to change along the way: if the notes have nothing on a topic, for example, Wikipedia may be the next place to look.

It isn't utility-based, because it doesn't score different outcomes against each other. It isn't a learning agent either: it doesn't improve from experience, and the model stays the same while it runs.

## How it works

The user's message goes to the language model together with descriptions of all the tools. If the model picks a tool, the program runs it and sends the result back to the model. This repeats until the model writes a final answer, with a limit of 6 steps per message.

The choice is always the model's. Nowhere does the code say "if the message contains this word, run that tool".

## Tools

| Name | What it does | Parameters | What it returns |
|---|---|---|---|
| `add_deadline` | Saves a deadline | `title`, `due_date`, `date_quote` | A confirmation and the days left |
| `list_deadlines` | Shows all deadlines, soonest first | none | A list with the days left for each |
| `remove_deadline` | Removes a deadline | `title` | The name and date of the removed deadline |
| `search_notes` | Searches the lecture notes | `query` | Matching passages with their file names |
| `search_wikipedia` | Searches English Wikipedia | `topic` | A short summary and a link |

`due_date` uses the YYYY-MM-DD format. `date_quote` holds the words the user used for the date, such as "next Friday". The section on where the agent breaks explains why it's there.

## When something goes wrong

A failing tool doesn't crash the agent. The model gets a description of the error, and it either tries again or tells the user what happened.

- If there is no internet, the agent says it couldn't reach Wikipedia.
- If the model passes a bad parameter, such as a date in the wrong format, nothing is saved and the model is told what to fix.
- If a search finds nothing, the tool says so.
- If the model asks for a tool that doesn't exist, it gets a list of the ones that do.
- If the model writes a tool call in the wrong format, it is asked to try again.
- If there is still no answer after 6 steps, the agent stops and asks the user to put the question more simply.

## Where the agent breaks

Most mistakes come from the model itself. In tests with Qwen3-1.7B, a smaller model than the one used here, it sometimes said "I will look it up" and then didn't, or explained a lecture topic from its own knowledge without opening the notes. Rewording its instructions helped, but there is no guarantee it won't happen again. Even when it finds the right note, it may add details that aren't in it. It also used to invent a due date when the user hadn't given one. That is why `date_quote` exists: the code checks that the user really wrote those words. If the user did mention a date but the model converts it wrongly, though, nothing catches the mistake. The notes search matches words, not meanings, so it misses synonyms. Wikipedia sometimes returns a temporary error too; the agent tries once more, and if that fails it tells the user.

## Model

The agent uses [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), downloaded from Hugging Face and run on Colab's GPU. The model is open, so you don't need a token or an API key. It's best to write to the agent in English, since models this small tend to be weaker in Georgian.

## How to run it

### In Google Colab

This is the easiest way.

1. [Open the notebook in Colab](https://colab.research.google.com/github/keto-C/study-assistant/blob/main/study_assistant.ipynb).
2. Choose Runtime → Change runtime type → T4 GPU.
3. Run the cells in order, from top to bottom. Loading the model takes a few minutes the first time.

### On your own computer

You need Python 3.10 or newer and, ideally, an NVIDIA graphics card with at least 10 GB of memory. Without one the agent is very slow.

```bash
git clone https://github.com/keto-C/study-assistant.git
cd study-assistant
pip install -r requirements.txt
python main.py
```

The tests don't need the model:

```bash
python -m unittest
```

## What is where

- `agent/tools.py`: the tools
- `agent/core.py`: the main loop and the instructions for the model
- `agent/model.py`: loads the model and reads its replies
- `agent/config.py`: settings
- `main.py`: chat in the terminal
- `notes/`: lecture notes
- `tests/`: tests

The files in `notes/` are only samples for now. To use your own, drop `.md` or `.txt` files in there and leave an empty line between paragraphs.
