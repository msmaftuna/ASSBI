"""Offline FAQ chatbot: TF-IDF retrieval over the ASSBI knowledge base.

Deterministic, needs no API key or network, and demonstrates the "AI chatbot
assistance" capability from Task 1. Each "## question" block in knowledge.md is
one retrievable entry; a user query is matched by TF-IDF cosine similarity.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

KB_PATH = Path(__file__).resolve().parent / "knowledge.md"


@dataclass
class Entry:
    question: str
    answer: str

    @property
    def text(self) -> str:
        # Weight the question heading higher than the body so an entry whose
        # answer merely *mentions* a term (e.g. a table list) doesn't outrank
        # the entry the term actually names.
        return f"{self.question} {self.question} {self.question} {self.answer}"


def load_entries(path: Path = KB_PATH) -> List[Entry]:
    text = path.read_text(encoding="utf-8")
    # Drop the top-level title and HTML comments.
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    entries: List[Entry] = []
    for block in re.split(r"^##\s+", text, flags=re.MULTILINE)[1:]:
        lines = block.strip().splitlines()
        if not lines:
            continue
        question = lines[0].strip()
        answer = " ".join(l.strip() for l in lines[1:]).strip()
        if answer:
            entries.append(Entry(question, answer))
    return entries


class FaqBot:
    def __init__(self, path: Path = KB_PATH):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.entries = load_entries(path)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([e.text for e in self.entries])

    def answer(self, query: str, threshold: float = 0.08) -> Tuple[str, float]:
        from sklearn.metrics.pairwise import cosine_similarity

        if not query.strip():
            return ("Please ask a question about the ASSBI system.", 0.0)
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix)[0]
        best = int(sims.argmax())
        score = float(sims[best])
        if score < threshold:
            topics = " | ".join(e.question for e in self.entries[:6])
            return (f"I'm not sure. Try asking about, e.g.: {topics}", score)
        return (self.entries[best].answer, score)


def repl() -> None:
    print("ASSBI FAQ chatbot — ask about the system. Type 'exit' to quit.\n")
    bot = FaqBot()
    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit", "q"}:
            break
        ans, score = bot.answer(q)
        print(f"bot > {ans}\n      (match score {score:.2f})\n")


if __name__ == "__main__":
    repl()
