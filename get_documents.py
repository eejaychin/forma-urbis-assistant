"""Step 1: download the nine documents and turn them into plain text.

    python get_documents.py

Documents we may not repost are saved in ~/forma-urbis-data, outside this
project, so they never end up on GitHub. Openly licensed ones are saved in
open_documents/, with credit.
"""
import json
import re
import sys
from io import BytesIO
from pathlib import Path

import requests
from bs4 import BeautifulSoup, NavigableString
from pypdf import PdfReader

PROJECT = Path(__file__).parent
DATA = Path.home() / "forma-urbis-data"
SOURCES = json.loads((PROJECT / "sources.json").read_text(encoding="utf-8"))
HEADINGS = ["h1", "h2", "h3", "h4"]
BLOCKS = HEADINGS + ["p", "div", "li", "tr", "td", "br", "table", "section", "figure", "dd", "dt", "hr"]
JUNK = "script, style, nav, noscript, sup.reference, .mw-editsection, .navbox, .hatnote, .metadata, .noprint"


def tidy(text):
    """Use plain dashes and quotes, and single spaces."""
    for old, new in {"‐": "-", "‑": "-", "–": "-", "—": " - ", "’": "'", "ʹ": "'", "“": '"', "”": '"'}.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip()


def squash(text):
    """Keep only letters and digits, so spacing and punctuation don't matter when comparing."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def read_html(html, source):
    """Split a web page into sections, one per heading: [{"where": heading, "text": ...}]."""
    soup = BeautifulSoup(html, "html.parser")
    body = next(found for css in source["container"] if (found := soup.select_one(css)))
    for tag in body.select(JUNK):
        tag.decompose()
    for tag in body.find_all(BLOCKS):   # so words in neighboring blocks don't run together
        tag.insert_before("\n")
        tag.append("\n")

    bold = {squash(h) for h in source.get("bold_headings", [])}
    start, stops = squash(source.get("start_at", "")), [squash(s) for s in source.get("stop_at", [])]
    sections, started, last_heading = [{"where": "Introduction", "text": ""}], not start, None

    for piece in body.find_all(string=True):
        if type(piece) is not NavigableString:   # skip comments
            continue
        heading = piece.find_parent(HEADINGS)
        if not heading and bold:
            b = piece.find_parent(["b", "strong"])
            heading = b if b and squash(b.get_text()) in bold else None
        if heading is not None:
            if heading is last_heading:
                continue
            last_heading, title = heading, tidy(heading.get_text(" "))
            if any(squash(title).startswith(s) for s in stops):
                if started:
                    break
                continue
            started = started or squash(title).startswith(start)
            sections.append({"where": title, "text": ""})
        elif started:
            sections[-1]["text"] += piece
    return [{"where": s["where"], "text": t} for s in sections if len(t := tidy(s["text"])) > 40]


def read_pdf(data, source):
    first, last = source["pages"]
    pages = PdfReader(BytesIO(data)).pages
    texts = [(n, tidy(pages[n - 1].extract_text() or "")) for n in range(first, min(last, len(pages)) + 1)]
    return [{"where": f"Page {n}", "text": t} for n, t in texts if len(t) > 40]


def text_file(source):
    folder = PROJECT / "open_documents" if source["share"] else DATA / "text"
    return folder / f"{source['id']}.json"


def saved_copy(source):
    return DATA / "saved" / f"{source['id']}.{source['kind']}"


def get_document(source):
    """Use the copy you saved by hand if there is one, otherwise download it."""
    if saved_copy(source).exists():
        data = saved_copy(source).read_bytes()
    else:
        reply = requests.get(source["url"], timeout=60, headers={"User-Agent": "forma-urbis-assistant (student project)"})
        reply.raise_for_status()
        data = reply.content
    sections = read_pdf(data, source) if source["kind"] == "pdf" else read_html(data, source)
    if not sections:
        raise ValueError("the page opened, but no text was found in it")
    file = text_file(source)
    file.parent.mkdir(parents=True, exist_ok=True)
    keep = {k: source[k] for k in ("id", "title", "credit", "url", "license")}
    file.write_text(json.dumps({**keep, "sections": sections}, indent=1, ensure_ascii=False), encoding="utf-8")
    return sections


def missing_evidence(source, sections):
    """Which test questions rely on a phrase that isn't in the text we got?"""
    text = squash(" ".join(s["text"] for s in sections))
    questions = json.loads((PROJECT / "questions.json").read_text(encoding="utf-8"))
    return [q["id"] for q in questions for fact in q["evidence"] for place in fact
            if place["source"] == source["id"] and squash(place["text"]) not in text]


def get_all(refresh=False):
    """Get every document that isn't here yet. Returns {source id: problem}."""
    problems = {}
    for source in SOURCES:
        if text_file(source).exists() and not refresh:
            continue
        try:
            get_document(source)
        except Exception as error:
            problems[source["id"]] = str(error)[:150]
    return problems


if __name__ == "__main__":
    problems = get_all(refresh="--refresh" in sys.argv)
    for source in SOURCES:
        if source["id"] in problems:
            saved_copy(source).parent.mkdir(parents=True, exist_ok=True)
            print(f"MISSING  {source['name']}: {problems[source['id']]}\n"
                  f"         Open {source['url']}\n"
                  f"         and save it by hand as {saved_copy(source)}\n"
                  f"         (for a web page, choose 'Webpage, HTML Only'). Then run this again.")
            continue
        sections = json.loads(text_file(source).read_text(encoding="utf-8"))["sections"]
        words = sum(len(s["text"].split()) for s in sections)
        gone = missing_evidence(source, sections)
        note = f"  CHECK: couldn't find the text behind question {gone}" if gone else ""
        print(f"OK       {source['name']}: {words:,} words in {len(sections)} parts{note}")
    print(f"\n{len(SOURCES) - len(problems)} of {len(SOURCES)} documents ready.")
