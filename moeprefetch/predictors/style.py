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


@dataclass
class Style:
    """Writing-style summary of one message. Every field is scaled to [0, 1]."""

    length: float  # log-scaled word count: 0 = empty, 1 = 200+ words
    code: float  # share of lines that look like code (or sit inside ``` fences)
    question: float  # questions per sentence, capped at 1
    non_ascii: float  # share of letters outside ASCII (other languages and scripts)
    words: frozenset  # content words (lower-case, no stopwords, 3+ letters) for overlap

    def vector(self) -> tuple[float, float, float, float]:
        return self.length, self.code, self.question, self.non_ascii


# Function: style_of
# Params:
#     text (str): one user message.
# Returns:
#     Style: its length, code share, question rate, non-ASCII share and content words.
# Description:
#     length    = min(1, ln(1 + words) / ln(201))
#     code      = code-like lines / lines   (lines inside ``` fences count as code)
#     question  = min(1, "?" count / sentences)
#     non_ascii = non-ASCII letters / letters
# Usage:
#     s = style_of("How do I sort a list in Python?")
def style_of(text: str) -> Style:
    words = WORD.findall(text.lower())
    lines = [l for l in text.splitlines() if l.strip()] or [""]
    fenced, code_lines = False, 0
    for line in lines:
        if line.strip().startswith("```"):
            fenced = not fenced
            code_lines += 1
        elif fenced or CODE_LINE.search(line):
            code_lines += 1
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    letters = [c for c in text if c.isalpha()]
    return Style(
        length=min(1.0, math.log1p(len(words)) / math.log(201)),
        code=code_lines / len(lines),
        question=min(1.0, text.count("?") / sentences),
        non_ascii=sum(not c.isascii() for c in letters) / len(letters) if letters else 0.0,
        words=frozenset(w for w in words if len(w) >= 3 and w not in STOPWORDS),
    )


# Function: text_drift
# Params:
#     prev (Style): the user's previous message.
#     cur (Style): the new message.
#     w_words (float): weight of word overlap; the rest goes to the style difference.
# Returns:
#     float in [0, 1]: 0 = same words and style, 1 = nothing in common.
# Description:
#     word_drift  = 1 - |A ∩ B| / |A ∪ B|          (Jaccard distance of content words;
#                                                   0.5 if either message has none)
#     style_drift = mean_i |prev_i - cur_i|        over (length, code, question, non_ascii)
#     drift       = w_words * word_drift + (1 - w_words) * style_drift
# Usage:
#     d = text_drift(style_of(old), style_of(new))
def text_drift(prev: Style, cur: Style, w_words: float = 0.7) -> float:
    a, b = prev.words, cur.words
    word = 1.0 - len(a & b) / len(a | b) if a and b else 0.5
    style = sum(abs(x - y) for x, y in zip(prev.vector(), cur.vector())) / 4
    return w_words * word + (1 - w_words) * style


# Function: style_prior
# Params:
#     s (Style): the user's first message.
#     base (float): the prior with no signal either way.
# Returns:
#     float in [0.2, 0.8]: a first guess of the user's topic drift.
# Description:
#     A first message full of code is usually one focused task (lower drift); one made of
#     several short questions is more exploratory (higher drift).
#         prior = clamp(base + 0.2 * question - 0.2 * code, 0.2, 0.8)
# Usage:
#     drift = style_prior(style_of(first_message))
def style_prior(s: Style, base: float = 0.5) -> float:
    return min(0.8, max(0.2, base + 0.2 * s.question - 0.2 * s.code))


# Function: char_ngrams
# Params:
#     text (str): a message.
#     n (int): n-gram length.
# Returns:
#     dict[str, int]: counts of lower-case character n-grams (whitespace squeezed, padded).
# Description:
#     Works on very short messages, typos and other languages, where word overlap fails.
# Usage:
#     char_ngrams("Sort a list")  -> {" so": 1, "sor": 1, ...}
def char_ngrams(text: str, n: int = 3) -> dict:
    t = " " + re.sub(r"\s+", " ", text.lower()).strip() + " "
    out: dict = {}
    for i in range(len(t) - n + 1):
        g = t[i : i + n]
        out[g] = out.get(g, 0) + 1
    return out


# Function: char_drift
# Params:
#     prev (str), cur (str): two messages.
# Returns:
#     float in [0, 1]: 1 - cosine similarity of their character 3-gram counts.
# Usage:
#     char_drift("sort a list", "sort it in reverse")
def char_drift(prev: str, cur: str) -> float:
    a, b = char_ngrams(prev), char_ngrams(cur)
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return 1.0 - dot / (na * nb) if na and nb else 1.0


# Irregular forms the suffix rules below can't reach.
IRREGULAR = {"children": "child", "people": "person", "men": "man", "women": "woman", "mice": "mouse",
             "feet": "foot", "teeth": "tooth", "geese": "goose", "went": "go", "gone": "go",
             "ran": "run", "made": "make", "bought": "buy", "taught": "teach", "thought": "think",
             "wrote": "write", "written": "write", "ate": "eat", "eaten": "eat", "won": "win"}
_DOUBLE = re.compile(r"([b-df-hj-np-tv-z])\1$")


# Function: stem
# Params:
#     word (str): one lower-case word.
# Returns:
#     str: its stem: inflections removed so different forms of a word match.
# Description:
#     A small rule-based stemmer (no dependency; English rules, other languages only lose a
#     plural -s). Irregular forms first, then -ies/-ied -> y, plural -es/-s, -ing, -ed, -ly,
#     a doubled final consonant (running -> run), and finally a silent -e, so that
#     make / makes / making / made all give "mak", and berry / berries give "berry".
#     Stems aren't always real words; they only have to agree with each other.
# Usage:
#     stem("making") == stem("makes") == "mak"
def stem(word: str) -> str:
    w = IRREGULAR.get(word, word)
    if len(w) <= 3:
        return w
    if w.endswith(("ies", "ied")) and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith(("ches", "shes", "xes", "zes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for suf, keep in (("ing", 3), ("ed", 3), ("ly", 4)):
        if w.endswith(suf) and len(w) - len(suf) >= keep:
            w = w[: -len(suf)]
            if suf != "ly" and _DOUBLE.search(w) and not w.endswith(("ll", "ss", "zz")):
                w = w[:-1]
            break
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


# Function: content_terms
# Params:
#     text (str): a message.
# Returns:
#     list[(str, int, int)]: (stem, char start, char end) of every content word: 3+ letters,
#         not a stopword, not a number; in order, repeats kept.
# Usage:
#     content_terms("How do I cook rice?")  -> [("cook", 9, 13), ("ric", 14, 18)]
def content_terms(text: str) -> list:
    out = []
    for m in WORD.finditer(text):
        w = m.group().lower()
        if len(w) >= 3 and w not in STOPWORDS and not w.isdigit():
            out.append((stem(w), m.start(), m.end()))
    return out
