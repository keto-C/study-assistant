import json
import re
import time
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

import requests

from agent import config

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_TIMEOUT_SECONDS = 10
WIKIPEDIA_MAX_CHARS = 1200
WIKIPEDIA_ATTEMPTS = 2
WIKIPEDIA_RETRY_SECONDS = 1
MAX_NOTE_RESULTS = 3
WORD_PATTERN = re.compile(r"\b\w[*+#]+|\w+")
DATE_WORD_PATTERN = re.compile(
    r"\d|\b(today|tonight|tomorrow|weekend|days?|weeks?|months?"
    r"|(mon|tues|wednes|thurs|fri|satur|sun)day"
    r"|january|february|march|april|may|june|july|august|september|october"
    r"|november|december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\b",
    re.IGNORECASE,
)
STOP_WORDS = frozenset(
    "a about an and are do does for from how in is it me my notes of on or "
    "say says tell the to what when which who why with".split()
)


class ToolError(Exception):
    pass


def today() -> date:
    return datetime.now(config.LOCAL_TIMEZONE).date()


def add_deadline(title: str, due_date: str, date_quote: str) -> str:
    """Save a new study deadline, such as an exam or homework.

    Only use this when the user has said when it is due. If they gave no
    date, do not call this tool: ask them for the date first.

    Args:
        title: Short name of the task, for example "Math exam".
        due_date: The user's date converted to YYYY-MM-DD, for example
            "2026-03-09". Never guess a date the user did not give.
        date_quote: The user's own words for the date, copied exactly from
            their message, for example "next Friday".

    Returns:
        A confirmation that includes the number of days left.
    """
    title = title.strip()
    if not title:
        raise ToolError("The title is empty. Ask the user what the deadline is for.")
    if not DATE_WORD_PATTERN.search(date_quote):
        raise ToolError("The user gave no date. Ask them when it is due.")
    due = _parse_date(due_date)
    if due < today():
        raise ToolError(f"{due} is in the past. Today is {today()}.")

    deadlines = [*_load_deadlines(), {"title": title, "due_date": due.isoformat()}]
    _save_deadlines(deadlines)
    return f"Saved: {title}, due {due} ({_describe_days_left(due)})."


def list_deadlines() -> str:
    """List all saved study deadlines, soonest first, with the days left for each.

    Returns:
        One line per deadline, or a message saying that there are none.
    """
    deadlines = sorted(_load_deadlines(), key=lambda item: item["due_date"])
    if not deadlines:
        return "There are no saved deadlines."
    return "\n".join(
        f"- {item['title']}: {item['due_date']} "
        f"({_describe_days_left(date.fromisoformat(item['due_date']))})"
        for item in deadlines
    )


def remove_deadline(title: str) -> str:
    """Remove a saved deadline that is finished, cancelled or wrong.

    Only use this when the user asks to remove or delete a deadline.

    Args:
        title: The title of the deadline, as it was saved.

    Returns:
        A confirmation that names the removed deadline.
    """
    deadlines = _load_deadlines()
    wanted = title.strip().casefold()
    matches = [item for item in deadlines if item["title"].casefold() == wanted]
    if not matches:
        saved = ", ".join(item["title"] for item in deadlines) or "none"
        raise ToolError(f"No deadline is called '{title}'. Saved titles: {saved}.")
    if len(matches) > 1:
        raise ToolError(f"{len(matches)} deadlines are called '{title}'. None was removed.")

    _save_deadlines([item for item in deadlines if item is not matches[0]])
    return f"Removed: {matches[0]['title']}, due {matches[0]['due_date']}."


def search_notes(query: str) -> str:
    """Search the user's own lecture notes.

    Args:
        query: One to four English keywords, for example "utility-based agent".

    Returns:
        The best matching passages with their file names, or a message
        saying that nothing was found.
    """
    keywords = _keywords(query)
    if not keywords:
        raise ToolError("The query needs at least one meaningful keyword.")

    matches = [
        (len(keywords & _keywords(passage)), file_name, passage)
        for file_name, passage in _read_passages()
    ]
    best = sorted(
        (match for match in matches if match[0] > 0),
        key=lambda match: match[0],
        reverse=True,
    )[:MAX_NOTE_RESULTS]
    if not best:
        return f"Nothing about '{query}' was found in the notes."
    return "\n\n".join(f"[{file_name}]\n{passage}" for _, file_name, passage in best)


def search_wikipedia(topic: str) -> str:
    """Look up a general knowledge topic on English Wikipedia.

    Args:
        topic: The topic in English, for example "Alan Turing".

    Returns:
        The article title, a short summary and a link, or a message saying
        that nothing was found.
    """
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "search",
        "gsrsearch": topic,
        "gsrlimit": 1,
        "prop": "extracts|info",
        "inprop": "url",
        "exintro": 1,
        "explaintext": 1,
        "exchars": WIKIPEDIA_MAX_CHARS,
    }
    data = _request_wikipedia(params)
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return f"Wikipedia has no article about '{topic}'."
    page = pages[0]
    summary = page.get("extract") or "This article has no summary."
    return f"{page['title']}\n{summary}\nSource: {page['fullurl']}"


TOOLS: tuple[Callable[..., str], ...] = (
    add_deadline,
    list_deadlines,
    remove_deadline,
    search_notes,
    search_wikipedia,
)


def _request_wikipedia(params: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(WIKIPEDIA_ATTEMPTS):
        if attempt:
            time.sleep(WIKIPEDIA_RETRY_SECONDS)
        try:
            response = requests.get(
                WIKIPEDIA_API,
                params=params,
                headers={"User-Agent": "StudyAssistant/1.0 (student project)"},
                timeout=WIKIPEDIA_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as error:
            raise ToolError("Wikipedia could not be reached right now.") from error
        if "error" not in data and "batchcomplete" in data:
            return data
    raise ToolError("Wikipedia had a temporary problem. The article may exist.")


def _parse_date(text: str) -> date:
    try:
        return datetime.strptime(text.strip(), "%Y-%m-%d").date()
    except ValueError as error:
        raise ToolError(
            f"'{text}' is not a valid YYYY-MM-DD date. If the user's date is "
            "clear, convert it yourself and call the tool again now."
        ) from error


def _describe_days_left(due: date) -> str:
    days = (due - today()).days
    if days < 0:
        return f"{-days} day(s) overdue"
    return "due today" if days == 0 else f"{days} day(s) left"


def _load_deadlines() -> list[dict[str, str]]:
    if not config.DEADLINES_FILE.exists():
        return []
    try:
        return json.loads(config.DEADLINES_FILE.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ToolError("The deadlines file is damaged and cannot be read.") from error


def _save_deadlines(deadlines: list[dict[str, str]]) -> None:
    config.DEADLINES_FILE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(deadlines, ensure_ascii=False, indent=2)
    config.DEADLINES_FILE.write_text(text, encoding="utf-8")


def _read_passages() -> list[tuple[str, str]]:
    passages = []
    for path in sorted(config.NOTES_DIR.glob("*")):
        if path.suffix not in {".md", ".txt"}:
            continue
        heading = ""
        for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
            block = block.strip()
            if block.startswith("#") and "\n" not in block:
                heading = block
            elif block:
                passages.append((path.name, f"{heading}\n{block}".strip()))
    return passages


def _keywords(text: str) -> set[str]:
    words = WORD_PATTERN.findall(text.lower())
    return {word.rstrip("s") or word for word in words if word not in STOP_WORDS}
