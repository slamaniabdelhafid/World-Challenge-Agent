"""Local Python tools for agent_c v3 (config.yaml: local_tools).

Only operations with one clear meaning are here. They run locally and do not use the server
tool budget. They never contain facts: people, works and dates always come from the server tools.
Operations whose meaning is not clear (syllables, vowels, consonants, palindromes, sorting,
repeated letters, ...) are deliberately left to the server tools.

Every function returns a plain value or a short dict. Bad input gives an "error: ..." text
that tells the model what to do instead, never an exception.
"""

import ast
import operator
import re
from datetime import date
from typing import Literal

from langchain_core.tools import StructuredTool

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
MONTHS.update({name[:3]: num for name, num in list(MONTHS.items())})
MONTHS["sept"] = 9


def _strip_spaces(text: str, ignore_spaces: bool) -> str:
    return re.sub(r"\s+", "", text) if ignore_spaces else text


# ---------------------------------------------------------------- names

def local_name_parts(full_name: str) -> dict | str:
    """Split a plain two-word name ("First Last") into first and last name."""
    parts = full_name.split()
    if len(parts) != 2 or not all(re.fullmatch(r"[^\W\d_]+", p) for p in parts):
        return ("error: only plain two-word names are handled here. "
                "Use the server's name tool for this name.")
    return {"first_name": parts[0], "last_name": parts[1]}


# ---------------------------------------------------------------- letters and strings

def local_pick_chars(text: str, position: Literal["first", "last"], count: int = 1,
                     ignore_spaces: bool = False) -> str:
    """First or last `count` characters of the text, exactly as written (case kept)."""
    s = _strip_spaces(text, ignore_spaces)
    if count < 1:
        return "error: count must be 1 or more"
    return s[:count] if position == "first" else s[-count:]


def local_length(texts: list[str], ignore_spaces: bool = False) -> dict:
    """Number of characters of each text and their total."""
    lengths = [len(_strip_spaces(t, ignore_spaces)) for t in texts]
    return {"lengths": lengths, "total": sum(lengths)}


def local_count_chars(text: str, characters: list[str], case_sensitive: bool = False) -> dict:
    """How often each given character occurs in the text."""
    s = text if case_sensitive else text.lower()
    counts = {}
    for c in characters:
        counts[c] = s.count(c if case_sensitive else c.lower())
    return {"counts": counts, "total": sum(counts.values())}


def local_unique_letters(text: str, case_sensitive: bool = False) -> dict:
    """Number of different letters in the text (spaces, digits and punctuation not counted)."""
    letters = [c for c in text if c.isalpha()]
    if not case_sensitive:
        letters = [c.lower() for c in letters]
    unique = sorted(set(letters))
    return {"unique_count": len(unique), "letters": "".join(unique)}


def local_two_letter_combinations(text: str, case_sensitive: bool = False,
                                  ignore_spaces: bool = True) -> dict:
    """Distinct two-letter combinations that keep the original order: every pair of a letter
    and any LATER letter (positions i < j, not only neighbours). "abc" -> ab, ac, bc."""
    s = _strip_spaces(text, ignore_spaces)
    if not case_sensitive:
        s = s.lower()
    pairs = sorted({s[i] + s[j] for i in range(len(s)) for j in range(i + 1, len(s))})
    return {"count": len(pairs), "combinations": pairs}


def local_reverse(text: str) -> str:
    """The text written backwards (case kept)."""
    return text[::-1]


def local_join(parts: list[str], separator: str = "",
               case: Literal["original", "lower", "upper"] = "original") -> str:
    """Join strings in the given order, then optionally change the case."""
    s = separator.join(parts)
    return s.lower() if case == "lower" else s.upper() if case == "upper" else s


def local_char_code(characters: str, output: Literal["ascii", "binary8"] = "ascii") -> list | int | str:
    """ASCII code (decimal) or 8-bit binary string of each character, case as given."""
    if not characters:
        return "error: give at least one character"
    codes = [ord(c) for c in characters]
    values = codes if output == "ascii" else [format(c, "08b") for c in codes]
    return values[0] if len(values) == 1 else values


# ---------------------------------------------------------------- numbers and dates

def _date_numbers(value: str) -> list[str] | None:
    """Day, month and year as digit strings if `value` is a date with the month as a word."""
    words = re.findall(r"[A-Za-z]+", value)
    months = [MONTHS[w.lower()] for w in words if w.lower() in MONTHS]
    if not months:
        return None
    return re.findall(r"\d+", value) + [str(months[0])]


def local_digits(value: str, op: Literal["sum", "product"] = "sum") -> dict | str:
    """Sum or product of all digits in a number or date. A month written as a word counts
    as its number (July = 7), so "14 July 1302" gives the same as "14-07-1302"."""
    numbers = _date_numbers(value)
    digits_text = "".join(numbers) if numbers is not None else value
    digits = [int(d) for d in re.findall(r"\d", digits_text)]
    if not digits:
        return "error: no digits found"
    result = sum(digits) if op == "sum" else _product(digits)
    return {"digits": digits, op: result}


def _product(digits):
    p = 1
    for d in digits:
        p *= d
    return p


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 64:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers, + - * / // % ** and parentheses are allowed")


def local_math(expression: str) -> int | float | str:
    """Arithmetic on numbers you already have, e.g. "1946 + 1", "8 * 6491", "(12 - 7) * 2"."""
    try:
        result = _eval(ast.parse(expression, mode="eval").body)
    except Exception as error:  # noqa: BLE001
        return f"error: {error}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return result


def local_prime_factors(number: int) -> dict | str:
    """Prime factorization of a whole number >= 2."""
    if number < 2 or number > 10**12:
        return "error: give a whole number from 2 to 10^12"
    n, factors, p = number, [], 2
    while p * p <= n:
        while n % p == 0:
            factors.append(p)
            n //= p
        p += 1
    if n > 1:
        factors.append(n)
    distinct = sorted(set(factors))
    return {"factors_with_repeats": factors, "distinct_factors": distinct,
            "sum_of_distinct_factors": sum(distinct)}


def local_weekday(date_iso: str) -> str:
    """English weekday of a date given as YYYY-MM-DD (Gregorian calendar)."""
    try:
        y, m, d = (int(x) for x in date_iso.strip().split("-"))
        return date(y, m, d).strftime("%A")
    except Exception:  # noqa: BLE001
        return "error: give the date as YYYY-MM-DD with digits, for example 1592-11-21"


FUNCTIONS = [
    local_name_parts, local_pick_chars, local_length, local_count_chars, local_unique_letters,
    local_two_letter_combinations, local_reverse, local_join, local_char_code,
    local_digits, local_math, local_prime_factors, local_weekday,
]


def make_local_tools():
    """LangChain tools. Descriptions come from the docstrings and say they are free."""
    return [
        StructuredTool.from_function(
            func=f, name=f.__name__,
            description=f"{f.__doc__.strip()} [local: free, does not use the server tool budget]",
        )
        for f in FUNCTIONS
    ]
