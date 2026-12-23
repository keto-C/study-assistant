import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from agent import config, tools
from agent.tools import ToolError


class ToolTestCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for patcher in (
            patch.object(config, "NOTES_DIR", self.folder),
            patch.object(config, "DEADLINES_FILE", self.folder / "d" / "deadlines.json"),
            patch.object(tools, "today", return_value=date(2026, 12, 23)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)


class DeadlineTests(ToolTestCase):
    def test_lists_saved_deadlines_soonest_first(self) -> None:
        tools.add_deadline("გამოცდა", "2027-01-10", "10 January")
        self.assertIn("2 day(s) left", tools.add_deadline("Essay", "2026-12-25", "Friday"))
        first, second = tools.list_deadlines().splitlines()
        self.assertIn("Essay", first)
        self.assertIn("გამოცდა: 2027-01-10 (18 day(s) left)", second)

    def test_empty_list_has_a_clear_message(self) -> None:
        self.assertEqual(tools.list_deadlines(), "There are no saved deadlines.")

    def test_rejects_bad_input_without_saving(self) -> None:
        for title, due in (("X", "tomorrow"), ("X", "2026-02-30"), ("X", "2020-01-01"), (" ", "2027-01-01")):
            with self.subTest(title=title, due=due), self.assertRaises(ToolError):
                tools.add_deadline(title, due, "tomorrow")
        self.assertFalse(config.DEADLINES_FILE.exists())

    def test_rejects_a_quote_without_a_date(self) -> None:
        for quote in ("", "my homework", "maybe"):
            with self.subTest(quote=quote), self.assertRaises(ToolError):
                tools.add_deadline("Homework", "2026-12-30", quote)
        self.assertFalse(config.DEADLINES_FILE.exists())

    def test_removes_only_the_named_deadline(self) -> None:
        tools.add_deadline("Essay", "2026-12-25", "Friday")
        tools.add_deadline("Quiz", "2026-12-26", "Saturday")
        with self.assertRaisesRegex(ToolError, "Essay, Quiz"):
            tools.remove_deadline("Exam")
        self.assertIn("Removed: Essay", tools.remove_deadline("essay"))
        self.assertEqual(tools.list_deadlines(), "- Quiz: 2026-12-26 (3 day(s) left)")

    def test_does_not_guess_between_equal_titles(self) -> None:
        tools.add_deadline("Essay", "2026-12-25", "Friday")
        tools.add_deadline("Essay", "2026-12-26", "Saturday")
        with self.assertRaises(ToolError):
            tools.remove_deadline("Essay")
        self.assertEqual(len(tools.list_deadlines().splitlines()), 2)

    def test_damaged_file_is_reported_and_kept(self) -> None:
        config.DEADLINES_FILE.parent.mkdir()
        config.DEADLINES_FILE.write_text("{broken", encoding="utf-8")
        with self.assertRaises(ToolError):
            tools.add_deadline("Essay", "2026-12-25", "Friday")
        self.assertEqual(config.DEADLINES_FILE.read_text(encoding="utf-8"), "{broken")


class NotesTests(ToolTestCase):
    def setUp(self) -> None:
        super().setUp()
        text = "A reflex agent reacts.\n\nA utility-based agent compares outcomes."
        (self.folder / "ai.md").write_text(text, encoding="utf-8")

    def test_best_match_comes_first_with_its_file_name(self) -> None:
        result = tools.search_notes("utility-based agents")
        self.assertTrue(result.startswith("[ai.md]\nA utility-based agent"))

    def test_finds_names_with_symbols_and_shows_the_heading(self) -> None:
        text = "# Search\n\nBFS is a search.\n\nDFS is a search.\n\nA* search uses f(n)."
        (self.folder / "search.md").write_text(text, encoding="utf-8")
        result = tools.search_notes("A* search")
        self.assertTrue(result.startswith("[search.md]\n# Search\nA* search"))

    def test_no_match_and_empty_query(self) -> None:
        self.assertIn("Nothing about", tools.search_notes("photosynthesis"))
        with self.assertRaises(ToolError):
            tools.search_notes("what is the")


class WikipediaTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch.object(tools.time, "sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_tries_again_after_a_temporary_problem(self) -> None:
        busy = Mock(json=Mock(return_value={"error": {"code": "busy"}}))
        empty = Mock(json=Mock(return_value={"batchcomplete": True}))
        with patch.object(requests, "get", side_effect=[busy, empty]) as get:
            self.assertIn("no article", tools.search_wikipedia("x"))
        self.assertEqual(get.call_count, 2)

    def test_returns_summary_and_source(self) -> None:
        page = {"title": "Alan Turing", "extract": "A mathematician.", "fullurl": "https://w/T"}
        response = Mock(json=Mock(return_value={"batchcomplete": True, "query": {"pages": [page]}}))
        with patch.object(requests, "get", return_value=response):
            result = tools.search_wikipedia("Turing")
        self.assertEqual(result, "Alan Turing\nA mathematician.\nSource: https://w/T")

    def test_no_article(self) -> None:
        with patch.object(requests, "get", return_value=Mock(json=Mock(return_value={"batchcomplete": True}))):
            self.assertIn("no article", tools.search_wikipedia("qqzzxx"))

    def test_wikipedia_error_is_not_reported_as_a_missing_article(self) -> None:
        for data in ({"error": {"code": "busy"}, "batchcomplete": True}, {}):
            response = Mock(json=Mock(return_value=data))
            with patch.object(requests, "get", return_value=response):
                with self.subTest(data=data), self.assertRaises(ToolError):
                    tools.search_wikipedia("Ada Lovelace")

    def test_no_internet(self) -> None:
        with patch.object(requests, "get", side_effect=requests.ConnectionError):
            with self.assertRaises(ToolError):
                tools.search_wikipedia("Turing")


if __name__ == "__main__":
    unittest.main()
