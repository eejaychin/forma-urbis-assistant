"""Score the assistant on the 50 test questions.

    bash start.sh search          which search finds the evidence? (uses few Gemini requests)
    bash start.sh answer both     answer all 50 with one search method: keyword, meaning, both or agent
    bash start.sh report          compare the methods

Stopping is safe: 'answer' continues where it left off, so a daily limit only means finishing tomorrow.
Answers are saved in results/answers_<method>.csv. Fill in the your_grade column with right or wrong.
Your grade always counts over Gemini's.
"""
import csv
import json
import sys
from math import comb
from pathlib import Path

from pydantic import BaseModel

from agent import ask_agent
from get_documents import PROJECT, squash
from rag import METHODS, TOP_K, DailyLimit, Gemini, Library, ask, load_passages

MODES = (*METHODS, "agent")
RESULTS = PROJECT / "results"
COLUMNS = ["id", "type", "question", "expected", "answer", "can_answer", "sources_used",
           "found_evidence", "gemini_grade", "your_grade"]
QUESTIONS = json.loads((PROJECT / "questions.json").read_text(encoding="utf-8"))


def found_evidence(question, passages):
    """Did the search return a passage stating every fact the answer needs?

    Several documents can state the same fact, and any of them will do. Questions marked
    'Sources disagree' need two facts, one from each side.
    """
    if not question["evidence"]:
        return ""
    found = [(p["source"], squash(p["text"])) for p in passages]
    return "yes" if all(any(place["source"] == source and squash(place["text"]) in text
                            for place in fact for source, text in found)
                        for fact in question["evidence"]) else "no"


def load(method):
    file = RESULTS / f"answers_{method}.csv"
    if not file.exists():
        return []
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(method, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"answers_{method}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# ---------- search ----------

def compare_searches(library):
    asked = [q for q in QUESTIONS if q["evidence"]]
    print(f"Evidence found in the top {TOP_K} passages, for the {len(asked)} questions that have an answer:")
    for method in METHODS:
        missed = [q["id"] for q in asked if found_evidence(q, library.search(q["question"], method)) == "no"]
        right = len(asked) - len(missed)
        print(f"  {method:8} {right}/{len(asked)} ({right / len(asked):.0%})   missed: {missed or 'none'}")


# ---------- answer ----------

class Grade(BaseModel):
    id: int
    correct: bool


class Grades(BaseModel):
    grades: list[Grade]


def grade_with_gemini(gemini, rows, batch=10):
    """A first opinion only. You check these by hand."""
    for row in rows:
        refused = row["can_answer"] == "no"
        if row["type"] == "Should refuse":
            row["gemini_grade"] = "right" if refused else "wrong"
        elif refused:
            row["gemini_grade"] = "wrong"
    todo = [r for r in rows if not r["gemini_grade"]]
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        listed = "\n\n".join(f"id: {r['id']}\nQuestion: {r['question']}\nExpected: {r['expected']}\nGiven: {r['answer']}"
                             for r in part)
        reply = gemini.write("Grade each given answer against the expected answer. It is correct if it states the same "
                             "key facts, even in other words. It is not correct if a key fact is missing, wrong or "
                             "contradicted. Anything after 'Extra:' in the expected answer is a bonus and not required. "
                             f"Return one grade for every id.\n\n{listed}", Grades)
        grades = {str(g.id): g.correct for g in reply.grades}
        for row in part:
            if row["id"] in grades:
                row["gemini_grade"] = "right" if grades[row["id"]] else "wrong"


def answer_all(library, method):
    rows = load(method)
    done = {r["id"] for r in rows}
    try:
        for q in QUESTIONS:
            if str(q["id"]) in done:
                continue
            result = ask_agent(library, q["question"]) if method == "agent" else ask(library, q["question"], method)
            rows.append({"id": str(q["id"]), "type": q["type"], "question": q["question"], "expected": q["expected"],
                         "answer": result["answer"], "can_answer": "yes" if result["can_answer"] else "no",
                         "sources_used": "; ".join(dict.fromkeys(p["source"] for p in result["used"])),
                         "found_evidence": found_evidence(q, result["found"]), "gemini_grade": "", "your_grade": ""})
            save(method, rows)
            print(f"  {len(rows)}/50  {q['question'][:70]}")
        grade_with_gemini(library.gemini, rows)
    except DailyLimit as limit:
        print(f"\n{limit} {len(rows)} of 50 are done and saved. Run the same command again to continue.")
    save(method, rows)


# ---------- report ----------

def grade(row):
    return (row["your_grade"].strip().lower() or row["gemini_grade"]) == "right"


def chance(only_a, only_b):
    """Exact McNemar test: how often luck alone would give a gap this big between two methods."""
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0


def report():
    results = {m: {r["id"]: r for r in rows} for m in MODES if len(rows := load(m)) == len(QUESTIONS)}
    if not results:
        return print("No finished runs yet. Start with: bash start.sh answer both")
    kinds = list(dict.fromkeys(q["type"] for q in QUESTIONS))
    lines = ["| Search | Correct | " + " | ".join(kinds) + " | Evidence found | Checked by hand |",
             "|---" * (len(kinds) + 4) + "|"]
    for method, rows in results.items():
        rows = list(rows.values())
        by_kind = [f"{sum(map(grade, part))}/{len(part)}" for k in kinds if (part := [r for r in rows if r["type"] == k])]
        evidence = [r["found_evidence"] for r in rows if r["found_evidence"]]
        lines.append(f"| {method} | {sum(map(grade, rows)) / len(rows):.0%} | " + " | ".join(by_kind) +
                     f" | {evidence.count('yes') / len(evidence):.0%} | {sum(bool(r['your_grade'].strip()) for r in rows)}/50 |")
    names = list(results)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            only_a = sum(grade(results[a][k]) and not grade(results[b][k]) for k in results[a])
            only_b = sum(grade(results[b][k]) and not grade(results[a][k]) for k in results[a])
            p = chance(only_a, only_b)
            verdict = "unlikely to be luck" if p < 0.05 else "could easily be luck"
            lines.append(f"\n{a} vs {b}: only {a} right on {only_a}, only {b} right on {only_b} (p = {p:.2f}, {verdict})")
    text = "\n".join(lines)
    (RESULTS / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text + "\n\nSaved in results/report.md")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "report":
        report()
    elif command == "search":
        compare_searches(Library(load_passages(), Gemini(patient=True)))
    elif command == "answer" and len(sys.argv) > 2 and sys.argv[2] in MODES:
        answer_all(Library(load_passages(), Gemini(patient=True)), sys.argv[2])
        report()
    else:
        print(__doc__)
