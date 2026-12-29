"""Tests for Agent mode. No internet or Gemini key needed: Gemini's side of the conversation is scripted."""
import sys
import unittest
from pathlib import Path
from unittest import mock

from google.genai import types

sys.path.insert(0, str(Path(__file__).parent.parent))
import agent
import rag

TEXTS = [("map", "The plan was drawn at a scale of 1:240."),
         ("map", "Fragments 330 and 354 were compared by computer."),
         ("map", "This join was then checked on the real marble."),
         ("other", "In 1562 the fragments were found behind a church.")]
PASSAGES = [{"source": s, "title": s, "where": "", "credit": "", "url": "", "text": t} for s, t in TEXTS]


def turn(*calls):
    """One turn from Gemini: the tools it asks for, or 'done' when it asks for none."""
    parts = [types.Part(function_call=types.FunctionCall(id=f"call-{i}", name=name, args=args))
             for i, (name, args) in enumerate(calls)]
    return types.Content(role="model", parts=parts or [types.Part(text="done")])


def search(query):
    return "search_documents", {"query": query}


class ScriptedGemini:
    def __init__(self, *turns):
        self.turns, self.required, self.conversation, self.prompt = list(turns), [], None, None

    def choose_tools(self, conversation, tools, instructions, required):
        self.required.append(required)
        self.conversation = conversation
        return self.turns.pop(0)

    def write(self, prompt, shape):
        self.prompt = prompt
        return rag.Answer(can_answer=True, answer="An answer.", used_passages=[1])


class AgentMode(unittest.TestCase):
    def ask(self, *turns):
        self.gemini = ScriptedGemini(*turns)
        library = rag.Library(PASSAGES, self.gemini)
        find = library.search
        # Keyword search only, one passage each time, so the results are easy to predict.
        with mock.patch.object(library, "search", lambda q, method="keyword", k=1: find(q, "keyword", 1)):
            return agent.ask_agent(library, "What was checked on the marble?")

    def results(self):
        """What the tools sent back to Gemini, in order."""
        return [p.function_response for c in self.gemini.conversation for p in c.parts if p.function_response]

    def test_it_must_search_first_and_may_stop_after_that(self):
        result = self.ask(turn(search("scale")), turn())
        self.assertEqual(self.gemini.required, [True, False])
        self.assertEqual(result["steps"], ["Searched for “scale”"])
        self.assertEqual(result["used"], [PASSAGES[0]])
        self.assertEqual(len(self.gemini.conversation), 3)   # question, request, result

    def test_each_result_goes_back_with_the_id_of_its_call(self):
        asked = turn(search("scale"), search("church"))
        self.ask(asked, turn())
        self.assertIs(self.gemini.conversation[1], asked)   # unchanged: Gemini rejects an edited turn
        self.assertEqual([r.id for r in self.results()], ["call-0", "call-1"])
        self.assertEqual([r.response["passages"][0]["passage"] for r in self.results()], [0, 3])

    def test_reading_around_a_passage_stays_in_the_same_document(self):
        self.ask(turn(search("join checked")), turn(("read_around", {"passage": 2})), turn())
        read = [p["passage"] for p in self.results()[1].response["passages"]]
        self.assertEqual(read, [1])   # not passage 3, which is from the other document

    def test_the_answer_is_written_from_joined_up_text(self):
        """Gemini once read both halves as separate passages and named the wrong fragments."""
        result = self.ask(turn(search("join checked")), turn())
        self.assertEqual([p["text"] for p in result["found"]], [f"{TEXTS[1][1]} {TEXTS[2][1]}"])
        self.assertIn("330 and 354 were compared by computer. This join was then checked", self.gemini.prompt)

    def test_joining_does_not_repeat_the_overlap(self):
        words = [f"w{i}" for i in range(500)]
        document = {**PASSAGES[0], "id": "long", "sections": [{"where": "x", "text": " ".join(words)}]}
        toolbox = agent.Toolbox(rag.Library(rag.cut_into_passages(document)))
        toolbox.seen = [2, 1]
        self.assertEqual([p["text"].split() for p in toolbox.reading()], [words[:460]])

    def test_gemini_is_told_when_a_passage_begins_partway_through(self):
        self.ask(turn(search("scale"), search("join checked"), search("church")), turn())
        self.assertEqual([r.response["passages"][0]["begins_mid_text"] for r in self.results()], [False, True, False])

    def test_a_wrong_request_gets_an_error_and_the_answer_still_has_passages(self):
        result = self.ask(turn(search("  "), ("read_around", {"passage": 99}), ("delete_everything", {})), turn())
        self.assertTrue(all("error" in r.response for r in self.results()))
        self.assertEqual(result["found"], [PASSAGES[2]])   # fell back to a plain search with the question

    def test_it_cannot_go_on_forever(self):
        with self.subTest("rounds"):
            self.ask(*[turn(search("scale"))] * 10)
            self.assertEqual(len(self.gemini.required), agent.MAX_ROUNDS)
        with self.subTest("calls in one round"):
            result = self.ask(turn(*[search("scale")] * 10), turn())
            self.assertEqual(len(result["steps"]), agent.MAX_CALLS)

    def test_no_reply_from_gemini_falls_back_to_a_plain_search(self):
        self.assertEqual(self.ask(None)["found"], [PASSAGES[2]])


class Request(unittest.TestCase):
    def test_gemini_gets_the_tools_but_never_runs_them(self):
        gemini = rag.Gemini("test-key")
        gemini.client = mock.MagicMock()
        gemini.choose_tools([], agent.TOOLS, agent.INSTRUCTIONS, required=True)
        config = gemini.client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual([t.name for t in config.tools[0].function_declarations], ["search_documents", "read_around"])
        self.assertEqual(config.tool_config.function_calling_config.mode, types.FunctionCallingConfigMode.ANY)
        self.assertTrue(config.automatic_function_calling.disable)


if __name__ == "__main__":
    unittest.main()
