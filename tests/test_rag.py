"""Tests that need no internet and no Gemini key. Run with: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from google.genai import errors

sys.path.insert(0, str(Path(__file__).parent.parent))
import evaluate
import get_documents
import rag

PAGE = """<html><body><ul><li>Home<li>Project</ul>
<h3>THE MAP</h3><p>The plan was drawn at a scale of <b>1:240</b>.<p>Doorways are breaks in a wall.</p>
<h4>History</h4><p>In 1562 the fragments were found again behind a church in Rome.</p>
<h4>References</h4><p>Somebody 1960, a long book that should not be read by the assistant.</p></body></html>"""
SOURCE = {"id": "demo", "container": ["#nope", "body"], "start_at": "The Map", "stop_at": ["References"]}
DOCUMENT = {"id": "demo", "title": "Demo", "credit": "Nobody", "url": "http://example.com"}


class FakeGemini:
    """Stands in for Google: gives texts that share words similar vectors, and returns a prepared answer."""

    def __init__(self, reply=None):
        self.reply, self.embedded, self.prompts = reply, 0, []

    def embed(self, texts, patient=False):
        self.embedded += len(texts)
        vectors = np.zeros((len(texts), 64), dtype=np.float32) + 1e-6
        for row, text in zip(vectors, texts):
            for word in rag.tokens(text):
                row[sum(map(ord, word)) % 64] += 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def write(self, prompt, shape):
        self.prompts.append(prompt)
        return self.reply


def passages():
    sections = get_documents.read_html(PAGE, SOURCE)
    return rag.cut_into_passages({**DOCUMENT, "sections": sections})


class Reading(unittest.TestCase):
    def test_page_is_split_at_headings_without_menu_or_references(self):
        sections = get_documents.read_html(PAGE, SOURCE)
        self.assertEqual([s["where"] for s in sections], ["THE MAP", "History"])
        self.assertIn("scale of 1:240. Doorways", sections[0]["text"])
        self.assertNotIn("Home", str(sections))
        self.assertNotIn("Somebody", str(sections))

    def test_passages_overlap_and_lose_no_words(self):
        words = [f"w{i}" for i in range(500)]
        parts = rag.cut_into_passages({**DOCUMENT, "sections": [{"where": "x", "text": " ".join(words)}]})
        self.assertEqual({w for p in parts for w in p["text"].split()}, set(words))
        self.assertEqual(parts[0]["text"].split()[-rag.OVERLAP_WORDS:], parts[1]["text"].split()[:rag.OVERLAP_WORDS])


class Searching(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(rag, "PROJECT", Path(folder.name))
        patch.start()
        self.addCleanup(patch.stop)

    def test_every_method_finds_the_right_passage(self):
        library = rag.Library(passages(), FakeGemini())
        for method in rag.METHODS:
            self.assertEqual(library.search("When were the fragments found?", method, 1)[0]["where"], "History", method)

    def test_keyword_search_needs_no_gemini(self):
        self.assertTrue(rag.Library(passages()).search("scale", "keyword"))

    def test_embeddings_are_saved_and_reused(self):
        first, second = FakeGemini(), FakeGemini()
        rag.Library(passages(), first).prepare()
        rag.Library(passages(), second).prepare()
        self.assertEqual((first.embedded, second.embedded), (2, 0))


class Answering(unittest.TestCase):
    def ask(self, **reply):
        self.gemini = FakeGemini(rag.Answer(**reply))
        return rag.ask(rag.Library(passages(), self.gemini), "What is the scale?", "keyword")

    def test_only_real_passages_are_cited(self):
        result = self.ask(can_answer=True, answer="1:240", used_passages=[1, 1, 99, 0])
        self.assertEqual([p["where"] for p in result["used"]], ["THE MAP"])
        self.assertIn("1:240", self.gemini.prompts[0])

    def test_a_refusal_cites_nothing(self):
        self.assertEqual(self.ask(can_answer=False, answer="Not covered.", used_passages=[1])["used"], [])


class Limits(unittest.TestCase):
    def call(self, message, patient=False):
        gemini = rag.Gemini("test-key", patient=patient)
        function = mock.Mock(side_effect=errors.ClientError(429, {"error": {"message": message}}))
        with mock.patch("time.sleep"), self.assertRaises(Exception) as caught:
            gemini._call(function)
        return function.call_count, type(caught.exception)

    def test_daily_limit_stops_at_once(self):
        self.assertEqual(self.call("Quota GenerateRequestsPerDayPerProjectPerModel-FreeTier", True), (1, rag.DailyLimit))

    def test_minute_limit_is_retried(self):
        self.assertEqual(self.call("Quota GenerateRequestsPerMinute", patient=True), (6, errors.ClientError))


class Scoring(unittest.TestCase):
    def test_evidence_needs_every_fact_but_any_source(self):
        question = {"evidence": [[{"source": "a", "text": "150 slabs"}, {"source": "b", "text": "150 slabs"}],
                                 [{"source": "c", "text": "151 slabs"}]]}
        one, two = {"source": "b", "text": "It had 150 slabs."}, {"source": "c", "text": "It had 151 slabs."}
        self.assertEqual(evaluate.found_evidence(question, [one]), "no")
        self.assertEqual(evaluate.found_evidence(question, [one, two]), "yes")

    def test_your_grade_beats_geminis(self):
        self.assertFalse(evaluate.grade({"your_grade": "wrong", "gemini_grade": "right"}))
        self.assertTrue(evaluate.grade({"your_grade": " Right ", "gemini_grade": "wrong"}))

    def test_chance(self):
        self.assertEqual(evaluate.chance(0, 0), 1.0)
        self.assertAlmostEqual(evaluate.chance(8, 1), 0.0391, places=4)

    def test_a_stopped_run_continues_and_keeps_your_grades(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(evaluate, "RESULTS", Path(folder)), \
                mock.patch("builtins.print"):
            answer = {"can_answer": True, "answer": "yes", "used": [], "found": []}
            library = mock.Mock()
            library.gemini.write.return_value = evaluate.Grades(grades=[{"id": i, "correct": True} for i in range(1, 51)])
            with mock.patch.object(evaluate, "ask", side_effect=[answer] * 20 + [rag.DailyLimit("limit")]):
                evaluate.answer_all(library, "both")
            rows = evaluate.load("both")
            self.assertEqual(len(rows), 20)
            rows[0]["your_grade"] = "wrong"
            evaluate.save("both", rows)
            with mock.patch.object(evaluate, "ask", side_effect=[answer] * 30) as asked:
                evaluate.answer_all(library, "both")
            rows = evaluate.load("both")
            self.assertEqual((asked.call_count, len(rows), rows[0]["your_grade"]), (30, 50, "wrong"))
            refusals = [r["gemini_grade"] for r in rows if r["type"] == "Should refuse"]
            self.assertEqual(set(refusals), {"wrong"})   # it answered when it should have refused


if __name__ == "__main__":
    unittest.main()
