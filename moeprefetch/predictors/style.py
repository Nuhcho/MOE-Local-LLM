"""Cheap writing-style features of a user message, for SemanticPredictor.

No model is involved: just counting. They answer two questions:
  * How different is this message from the user's previous one?  (text_drift)
  * Before any routing is seen, how likely is this user to switch topics?  (style_prior)

The weights are starting guesses, not fitted values. bench/conversations.py reports the
text drift next to the routing drift for every turn, so they can be checked and tuned.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Very common words carry style, not topic; they are left out of the word-overlap measure.
STOPWORDS = frozenset("""
a an the and or but if then so of to in on at by for with from as is are was were be been
it its this that these those i you he she we they me my your our their do does did can could
would should will just about what which who how why when where there here not no yes also
""".split())
CODE_LINE = re.compile(r"[{};]|^\s*(def|class|import|return|for|while|if)\b|==|=>|\(\)")
WORD = re.compile(r"\w+", re.UNICODE)


# How a message is written. Every value is between 0 and 1.
@dataclass
class Style:
    length: float  # log-scaled word count: 0 = empty, 1 = 200+ words
    code: float  # share of lines that look like code (or sit inside ``` fences)
    question: float  # questions per sentence, capped at 1
    non_ascii: float  # share of letters outside ASCII (other languages and scripts)
    words: frozenset  # content words (lower-case, no stopwords, 3+ letters) for overlap

    def vector(self) -> tuple[float, float, float, float]:
        return self.length, self.code, self.question, self.non_ascii


# Measure how a message is written
def style_of(text: str) -> Style:
    words = WORD.findall(text.lower())
    lines = [line for line in text.splitlines() if line.strip()] or [""]

    # Lines that look like code, or are inside ``` fences
    fenced, code_lines = False, 0
    for line in lines:
        if line.strip().startswith("```"):
            fenced = not fenced
            code_lines += 1
        elif fenced or CODE_LINE.search(line):
            code_lines += 1

    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    letters = [letter for letter in text if letter.isalpha()]
    return Style(
        length=min(1.0, math.log1p(len(words)) / math.log(201)),
        code=code_lines / len(lines),
        question=min(1.0, text.count("?") / sentences),
        non_ascii=sum(not letter.isascii() for letter in letters) / len(letters) if letters else 0.0,
        words=frozenset(word for word in words if len(word) >= 3 and word not in STOPWORDS),
    )


# How different two messages are, by their words and by how they are written: 0 = the same
def text_drift(prev: Style, current: Style, w_words: float = 0.7) -> float:
    words_before, words_now = prev.words, current.words
    word_change = (1.0 - len(words_before & words_now) / len(words_before | words_now)
                   if words_before and words_now else 0.5)
    style_change = sum(abs(before - now) for before, now in zip(prev.vector(), current.vector())) / 4
    return w_words * word_change + (1 - w_words) * style_change


# First guess of a new user's drift: code usually means one task, many questions mean exploring
def style_prior(style: Style, base: float = 0.5) -> float:
    return min(0.8, max(0.2, base + 0.2 * style.question - 0.2 * style.code))
