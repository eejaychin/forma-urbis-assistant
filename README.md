# Forma Urbis assistant

A question-answering assistant for the **Forma Urbis Romae**, a marble map of ancient Rome carved around 203 to 211 CE that survives in more than a thousand pieces. It answers only from nine published sources, shows where each answer came from, and says so when the sources don't cover something.

It is a RAG (retrieval-augmented generation) app: Python, Streamlit, and Google's Gemini API.

**Live app:** https://forma-urbis-assistant.streamlit.app

[![Tests](https://github.com/eejaychin/forma-urbis-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/eejaychin/forma-urbis-assistant/actions/workflows/tests.yml)

## Why I built it

I work on Forma Urbis fragments as an undergraduate researcher at Indiana University Indianapolis. The facts are spread across papers and web pages that sometimes disagree, for example on whether the plan had 150 or 151 slabs. I wanted an assistant that points to its sources and admits what it doesn't know.

## How it works

1. **Prepare.** `get_documents.py` turns nine web pages and PDFs into plain text, split by heading or page. `rag.py` cuts that into 361 overlapping passages of about 180 words.
2. **Search.** Each question goes through one of three searches:
   - **Keyword (BM25):** finds passages that share the question's words, giving rare words more weight.
   - **Meaning (embeddings):** compares vectors from Gemini, so "made" can match "constructed".
   - **Both:** combines the two rankings with reciprocal rank fusion.
3. **Answer.** Gemini gets the six best passages. It must answer from those alone, list the ones it used, and refuse if they don't help. The reply is JSON checked by Pydantic.

### Agent mode (tool calling)

The searches above run once, with the visitor's exact words. In Agent mode, Gemini decides what to search for. It gets two tools:

- `search_documents` looks something up, as often as it needs.
- `read_around` reads the text just before and after a passage. It is there because of the "this join" mistake described below.

Gemini only asks for a tool. `agent.py` checks the request, runs it, and sends back the result. It stops after 4 rounds or 6 tool calls. Each passage found is then joined to the text just before it, and the same answer step as above writes the reply. The app lists each step the agent took.

Agent mode hasn't been scored on the 50 questions yet, so the results below don't cover it.

## Results

The test set has 50 questions: 27 facts, 13 explanations, 3 where sources disagree, 6 the assistant should refuse, and 1 built on a false claim. I checked every expected answer against its source.

| Search | Correct answers | Evidence found in top 6 passages |
|---|---|---|
| Keyword | 40 of 50 (80%) | 34 of 44 (77%) |
| Meaning | 41 of 50 (82%) | 37 of 44 (84%) |
| **Both** | **45 of 50 (90%)** | **39 of 44 (89%)** |

All three searches correctly refused all 6 questions that have no answer in the sources. The app uses **Both** by default.

*Evidence found* checks whether the search returned a passage that states the answer. It leaves out the 6 questions that have no answer.

With 50 questions, these gaps could still be luck. "Both" beat keyword search on 6 questions and lost on 1 (exact McNemar test, p = 0.125). The full comparison is in [`results/report.md`](results/report.md).

### How the answers were graded

Gemini graded all 150 answers first, but it was inconsistent: it gave different grades to answers that said the same thing. So I graded 50 by hand, including every one that ended up marked wrong. Claude checked the other 100, which were clear matches. A grade in the `your_grade` column of the results files is mine and replaces Gemini's.

Grading also exposed two flaws in the test itself. Question 41 treated "about 10%" and "10 to 15%" as a conflict, and question 32 expected details that weren't part of the reason. I corrected both, for all three searches alike.

### What it still gets wrong

- **Outdated facts:** asked where to see the fragments today, it describes exhibitions from 2001 and misses the museum that opened in 2024.
- **Text cut in the wrong place:** it found the passage saying that the join between fragments 330 and 354 was checked on the real marble. The passage only says "this join", because the fragment numbers were cut into the passage before it.
- **Minority views:** most sources count 1,186 fragments, and it never finds the one that says about 1,300.

## Run it

You need a Mac or Linux computer, Python 3.11 or newer, and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
bash start.sh                 # set up and open the app
bash start.sh search          # compare the three searches
bash start.sh answer both     # answer all 50 questions (or: keyword, meaning, agent)
bash start.sh report          # compare the finished runs
python3 -m unittest discover tests   # needs the libraries in requirements.txt
```

GitHub runs the tests automatically every time the code changes (`.github/workflows/tests.yml`). They use a stand-in for Gemini, so they need no key.

## Limits

- The test set is small, and the questions were drafted by the same AI model that wrote the first version of the code.
- Some PDF tables lose their layout when they become text.
- The free Gemini plan has a daily limit, so the public app allows 15 questions per visit, or 5 in Agent mode.

## Sources

| Source | License |
|---|---|
| [The Map](http://formaurbis.stanford.edu/docs/FURmap.html), [The Project](http://formaurbis.stanford.edu/docs/FURproject.html), [Scanning the Forma Urbis Romae](http://formaurbis.stanford.edu/docs/scan_essay.html), Stanford Digital Forma Urbis Romae Project | Copyright, not included here |
| Koller et al. 2006, [Fragments of the City](https://graphics.stanford.edu/papers/forma-williams/) | Not included here |
| Koller and Levoy 2006, [Computer-aided Reconstruction and New Matches](https://graphics.stanford.edu/papers/forma-bullcom/) | Not included here |
| Lu et al. 2024, [survey on reassembling fractured objects](https://arxiv.org/abs/2410.14770) | Not included here |
| Casas et al. 2021, [Exploring New Ways to Reconstruct the Forma Urbis Romae](https://doi.org/10.3390/min11121400) | CC BY 4.0 |
| Becker, [Severan marble plan](https://human.libretexts.org/Bookshelves/Art/Art_History_and_Theory/SmartHistory_of_Art_2e/02:_SmartHistory_of_Art_II-_Ancient_Mediterranean/05:_Ancient_Rome_III/5.01:_Middle_Empire/5.1.14:_Severan_marble_plan_%28Forma_Urbis_Romae%29), Smarthistory | CC BY-NC-SA 4.0 |
| Wikipedia, [Forma Urbis Romae](https://en.wikipedia.org/wiki/Forma_Urbis_Romae) | CC BY-SA 4.0 |

`open_documents/` holds text from the last three. I converted it from their web pages, evened out the punctuation, and left out the reference lists, images and end sections. The others are downloaded from their own sites when the app starts.

## AI assistance
Claude wrote the first version of the code, drafted the test questions, and compared the expected answers with the source passages behind them. I checked all 50 expected answers against the sources, ran the experiments, and made the final call on the 50 answers I graded. My checks led to corrections in both the answer key and the grading. Claude also wrote Agent mode and its tests.
