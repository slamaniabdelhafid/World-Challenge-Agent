"""Router (v4): run a server text/number tool locally when we proved it gives the same result.

For each family of server tools (matched by name) there is a rule that reads the arguments and
computes the result with local_tools.py. The rule returns None, so the call goes to the server,
when:
  - an argument changes the meaning in a way the rule does not handle (an "unusual" argument),
  - the input is not one plain value (for example several names in one list),
  - the result would depend on an option the call did not set (for example the case of a letter
    when case_sensitive is missing).
Every rule was checked offline against all server results in our logs
(see docs/EXPERIMENTS.md, "Router check"). Where the server and the local result differ,
the local result is the one the grader accepted (server mistakes like "Iris bell").

No facts here: the rules only compute on values that are already in the arguments.
"""

import re

import local_tools as L

# Arguments that never change the computed value (formatting, encodings, error handling ...).
NEUTRAL = {
    "output_format", "encoding", "encoding_style", "language", "language_support", "multilingual_support",
    "error_handling", "validation", "trim_whitespace", "handle_empty", "handle_empty_string", "character_set",
    "alphabet", "normalize", "normalization_technique", "precision", "verbosity", "statistics",
    "batch_processing", "performance_mode", "optimization_level", "handle_special_cases", "calendar_system",
    "timezone", "locale", "default_character", "numeric_system", "preserve_sign", "include_details",
    "return_breakdown", "detailed_output", "detailed_statistics", "return_statistics", "output_detail",
    "include_negative", "handle_non_numeric", "aggregate_results", "ignore_empty", "include_leap_year_info",
    "extended_ascii", "filter_non_ascii", "padding", "include_prefix", "special_character_handling",
    "handle_special_characters", "include_special_characters", "ignore_leading_spaces", "error_",
    "handle_single_name", "naming_convention", "name_format", "multi_part_last_name", "unicode_support",
    "language_context", "language_rules", "output_details", "return_positions", "detailed_breakdown",
    "normalize_format",
}


# Options about special cases (hyphens, prefixes, middle names, non-letters, empty input ...). They cannot
# change the result when the input is plain: only letters, or a plain two-word name.
SOFT = re.compile(r"handl|special|non_alpha|non_letter|non_ascii|empty|invalid|whitespace|space|preserve_format|"
                  r"cultural|international|unicode|delimiter|prefix|suffix|middle|compound|hyphen|nickname|initial|"
                  r"title|variation|single|convention|name_format|name_order|position|case|accent|diacritic")
# Values that could change the meaning even for plain input (for example a reversed name order).
RISKY_VALUE = re.compile(r"last_first|eastern|reverse|surname_first|family_first", re.I)


class Unusual(Exception):
    """The call has an argument we do not handle: send it to the server."""


def _neutral_or_off(args, handled, plain=False):
    for k, v in args.items():
        if isinstance(v, str) and RISKY_VALUE.search(v) and k not in ("input", "full_name", "names"):
            raise Unusual(f"{k}={v}")
        if k in handled or k in NEUTRAL or k.startswith("error_"):
            continue
        if v in (False, None, "", [], {}, 0, "none", "original"):
            continue  # an option that is switched off does not change anything
        if plain and SOFT.search(k):
            continue
        raise Unusual(k)


def _plain(text):
    return bool(re.fullmatch(r"[^\W\d_]+", text))


def _one_text(args, *keys):
    for k in keys:
        if k in args:
            v = args[k]
            if isinstance(v, list):
                if len(v) != 1:
                    raise Unusual(k)
                v = v[0]
            if not isinstance(v, (str, int)):
                raise Unusual(k)
            return str(v)
    raise Unusual("no input")


def _case(args, letter_or_text):
    """Server letter tools: case_sensitive False -> lowercase; missing -> only safe if case does not matter."""
    cs = args.get("case_sensitive")
    conv = str(args.get("case_conversion") or args.get("output_case") or "").lower()
    if conv.startswith("lower"):
        return letter_or_text.lower()
    if conv.startswith("upper"):
        return letter_or_text.upper()
    if cs is False:
        return letter_or_text.lower()
    if cs is None and letter_or_text != letter_or_text.lower():
        raise Unusual("case_sensitive missing")
    return letter_or_text


TEXT_KEYS = ("input", "inputs", "input_string", "input_strings", "names", "name", "text", "string")


def first_letter(a):
    _neutral_or_off(a, {*TEXT_KEYS, "case_sensitive", "ignore_non_alpha", "ignore_non_letters",
                        "ignore_non_alphabetic", "ignore_whitespace", "character_position",
                        "extract_from_each_word", "case_conversion", "ignore_characters", "include_numeric",
                        "multi_word", "ignore_special_characters"}, plain=_plain(_one_text(a, *TEXT_KEYS)))
    if a.get("extract_from_each_word") or a.get("character_position", 1) != 1 or a.get("ignore_characters"):
        raise Unusual("position")
    s = _one_text(a, *TEXT_KEYS)
    if not s or not s[0].isalpha():
        raise Unusual("non-letter start")
    return _case(a, s[0])


def last_letter(a):
    _neutral_or_off(a, {*TEXT_KEYS, "case_sensitive", "ignore_special_characters", "ignore_non_alphabetic",
                        "ignore_whitespace", "num_characters", "multi_character_suffix", "multiple_last_letters",
                        "case_conversion", "include_special_characters"}, plain=_plain(_one_text(a, *TEXT_KEYS).strip()))
    n = a.get("num_characters", a.get("multi_character_suffix", 1))
    if n != 1:
        raise Unusual("count")
    s = _one_text(a, *TEXT_KEYS).strip()
    if not s or not s[-1].isalpha():
        raise Unusual("non-letter end")
    if str(a.get("output_format", "")).startswith("ascii"):
        return L.local_char_code(s[-1])
    return _case(a, s[-1])


def char_at(a):
    _neutral_or_off(a, {"input", "position", "case_sensitive"})
    pos = a.get("position")
    if pos not in ("first", "last"):
        raise Unusual("position")
    s = _one_text(a, "input").strip()
    return _case(a, L.local_pick_chars(s, pos))


def substring(a):
    _neutral_or_off(a, {"input", "length", "position"})
    if a.get("position") not in ("start", "end") or not isinstance(a.get("length"), int):
        raise Unusual("position")
    return L.local_pick_chars(_one_text(a, "input"), "first" if a["position"] == "start" else "last", a["length"])


def name_part(part):
    def rule(a):
        _neutral_or_off(a, {"full_name", "names", "component", "ignore_prefixes", "ignore_suffixes",
                            "handle_prefixes", "handle_suffixes", "handle_middle_names", "ignore_titles",
                            "case_sensitive", "handle_prefix_suffix", "delimiter", "extract_middle_name",
                            "include_middle_name", "include_suffix", "include_prefix", "nickname_extraction"},
                        plain=not isinstance(L.local_name_parts(_one_text(a, "full_name", "names")), str))
        r = L.local_name_parts(_one_text(a, "full_name", "names"))
        if isinstance(r, str):
            raise Unusual("not a plain two-word name")
        want = part
        comp = str(a.get("component", "")).lower()
        if comp:
            want = "first" if comp.startswith("first") else "last" if comp.startswith("last") else None
            if want is None:
                raise Unusual("component")
        if want == "both":
            return r
        return r["first_name"] if want == "first" else r["last_name"]
    return rule


def length(a):
    raw = next((a[k] for k in ("input", "names", "strings", "input_string", "inputs") if k in a), None)
    raw = raw if isinstance(raw, list) else [raw]
    _neutral_or_off(a, {*TEXT_KEYS, "strings", "ignore_characters", "case_sensitive", "ignore_digits",
                        "character_type", "ignore_duplicates", "include_whitespace", "ignore_position"},
                    plain=all(isinstance(t, str) and _plain(t) for t in raw))
    if a.get("character_type") not in (None, "all") or a.get("ignore_position") or a.get("ignore_duplicates"):
        raise Unusual("character_type")
    ign = a.get("ignore_characters") or []
    if any(c != " " for c in ign):
        raise Unusual("ignore_characters")
    texts = None
    for k in ("input", "names", "strings", "input_string", "inputs"):
        if k in a:
            texts = a[k] if isinstance(a[k], list) else [a[k]]
            break
    if not texts or not all(isinstance(t, str) for t in texts):
        raise Unusual("input")
    if any(" " in t for t in texts) and not ign and "include_whitespace" not in a:
        raise Unusual("spaces: unclear if counted")
    return L.local_length(texts, ignore_spaces=bool(ign) or a.get("include_whitespace") is False)["total"]


def count_chars(a):
    _neutral_or_off(a, {*TEXT_KEYS, "characters", "letters", "case_sensitive", "ignore_whitespace",
                        "ignore_characters", "count_mode", "character_type"}, plain=_plain(_one_text(a, *TEXT_KEYS)))
    if a.get("count_mode") not in (None, "total") or a.get("ignore_characters"):
        raise Unusual("mode")
    if a.get("character_type") not in (None, "all", "letters"):
        raise Unusual("character_type")
    chars = a.get("characters", a.get("letters"))
    if isinstance(chars, str):
        chars = [chars]
    if not chars or not all(isinstance(c, str) and len(c) == 1 for c in chars):
        raise Unusual("characters")
    s = _one_text(a, *TEXT_KEYS)
    cs = a.get("case_sensitive")
    if cs is None:
        # Missing option: only safe if both readings give the same count.
        if L.local_count_chars(s, chars, True)["total"] != L.local_count_chars(s, chars, False)["total"]:
            raise Unusual("case_sensitive missing")
        cs = False
    return L.local_count_chars(s, chars, bool(cs))["total"]


def letter_count(a):
    """letter_counter is used both for 'count these letters' and for 'count all letters'."""
    if "letters" in a or "characters" in a:
        return count_chars(a)
    return length(a)


def unique_letters(a):
    _neutral_or_off(a, {*TEXT_KEYS, "case_sensitive", "ignore_non_alpha", "include_non_alpha", "alphabetic_only",
                        "include_non_alphabetic"}, plain=_plain(_one_text(a, *TEXT_KEYS)))
    s = _one_text(a, *TEXT_KEYS)
    if not re.fullmatch(r"[^\W\d_]+", s):
        raise Unusual("non-letters")
    cs = a.get("case_sensitive")
    if cs is None:
        if L.local_unique_letters(s, True)["unique_count"] != L.local_unique_letters(s, False)["unique_count"]:
            raise Unusual("case_sensitive missing")
        cs = False
    return L.local_unique_letters(s, bool(cs))["unique_count"]


def combinations(a):
    _neutral_or_off(a, {"input", "input_string", "case_sensitive", "ordered", "combination_length",
                        "filter_characters", "exclude_combinations", "character_type_filter"},
                    plain=_plain(_one_text(a, "input", "input_string")))
    if a.get("character_type_filter") not in (None, "alphabetic", "letters", "all"):
        raise Unusual("character_type_filter")
    n = a.get("combination_length", 2)
    if n not in (2, [2]) or a.get("filter_characters") or a.get("exclude_combinations"):
        raise Unusual("length")
    s = _one_text(a, "input", "input_string")
    # The grader counts pairs that keep the original order (i < j); the server's ordered=true gave
    # permutations (wrong in our logs). So `ordered` is not used here.
    return L.local_two_letter_combinations(s, bool(a.get("case_sensitive")))["count"]


def reverse(a):
    _neutral_or_off(a, {"input", "number", "reverse_mode", "whitespace_handling", "output_case", "ignore_case",
                        "reverse_by_word", "exclude_characters"},
                    plain=_plain(_one_text(a, "input", "number")) or _one_text(a, "input", "number").isdigit())
    if a.get("reverse_mode") not in (None, "full", "characters"):
        raise Unusual("mode")
    return L.local_reverse(_one_text(a, "input", "number"))


def concat(a):
    _neutral_or_off(a, {"strings", "separator", "delimiter", "case_transformation", "prefix", "suffix",
                        "case_sensitive"})
    parts = a.get("strings")
    if not isinstance(parts, list) or not all(isinstance(p, str) for p in parts):
        raise Unusual("strings")
    sep = a.get("separator", a.get("delimiter", ""))
    if sep in ([], None):
        sep = ""
    if not isinstance(sep, str) or a.get("prefix") or a.get("suffix"):
        raise Unusual("separator")
    t = str(a.get("case_transformation") or "").lower()
    case = "lower" if t.startswith("lower") else "upper" if t.startswith("upper") else "original"
    if t and case == "original" and t not in ("none", "original"):
        raise Unusual("case_transformation")
    return L.local_join(parts, sep, case)


def ascii_code(a):
    chars = a.get("characters", a.get("character", a.get("input")))
    _neutral_or_off(a, {"characters", "character", "input", "case_conversion"},
                    plain=_plain("".join(chars) if isinstance(chars, list) else str(chars)))
    chars = "".join(chars) if isinstance(chars, list) else chars
    if not isinstance(chars, str) or not chars:
        raise Unusual("characters")
    if str(a.get("case_conversion", "")).lower().startswith("lower"):
        chars = chars.lower()
    return L.local_char_code(chars)


def binary(a):
    raw = a.get("characters", a.get("character", a.get("input")))
    _neutral_or_off(a, {"characters", "character", "input", "bit_length", "pad_length"},
                    plain=_plain("".join(raw) if isinstance(raw, list) else str(raw)))
    if a.get("bit_length", 8) != 8 or a.get("pad_length", 8) != 8:
        raise Unusual("bits")
    chars = a.get("characters", a.get("character", a.get("input")))
    chars = "".join(chars) if isinstance(chars, list) else chars
    if not isinstance(chars, str) or not chars:
        raise Unusual("characters")
    return L.local_char_code(chars, "binary8")


def digit_sum(a):
    _neutral_or_off(a, {"number", "date", "date_input", "date_format", "delimiter", "summation_method",
                        "output_mode", "year", "handle_invalid"})
    if a.get("summation_method") not in (None, "all_digits") or a.get("output_mode") not in (None, "total"):
        raise Unusual("method")
    r = L.local_digits(_one_text(a, "number", "date", "date_input", "year"))
    if isinstance(r, str):
        raise Unusual("no digits")
    return r["sum"]


def digit_product(a):
    _neutral_or_off(a, {"number", "year", "include_zero_handling"})
    r = L.local_digits(_one_text(a, "number", "year"), "product")
    if isinstance(r, str) or 0 in r["digits"]:
        raise Unusual("zero digit: server rule unclear")
    return r["product"]


def prime_factors(a):
    _neutral_or_off(a, {"number", "include_multiplicity"})
    n = a.get("number")
    if not isinstance(n, int):
        raise Unusual("number")
    r = L.local_prime_factors(n)
    if isinstance(r, str):
        raise Unusual("range")
    return r["factors_with_repeats"] if a.get("include_multiplicity") else r["distinct_factors"]


def _nums(v):
    if not isinstance(v, list) or not all(isinstance(x, (int, float)) for x in v):
        raise Unusual("numbers")
    return v


def add(a):
    _neutral_or_off(a, {"numbers"})
    return L.local_math(" + ".join(map(str, _nums(a.get("numbers")))))


def difference(a):
    _neutral_or_off(a, {"number1", "number2", "operation", "absolute_difference", "percentage_difference"})
    if a.get("operation") not in (None, "subtract") or a.get("percentage_difference"):
        raise Unusual("operation")
    x, y = a.get("number1"), a.get("number2")
    _nums([x, y])
    r = L.local_math(f"{x} - {y}")
    return abs(r) if a.get("absolute_difference") else r


def arithmetic(a):
    _neutral_or_off(a, {"numbers", "operands", "operation"})
    ops = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
    if a.get("operation") not in ops:
        raise Unusual("operation")
    nums = _nums(a.get("numbers", a.get("operands")))
    if len(nums) != 2:
        raise Unusual("operand count")
    return L.local_math(f" {ops[a['operation']]} ".join(map(str, nums)))


def previous_year(a):
    _neutral_or_off(a, {"year"})
    y = a.get("year")
    if not isinstance(y, int):
        raise Unusual("year")
    return y - 1


def next_year(a):
    _neutral_or_off(a, {"year"})
    y = a.get("year")
    if not isinstance(y, int):
        raise Unusual("year")
    return y + 1


def year_calc(a):
    _neutral_or_off(a, {"year", "current_year", "number_of_years"})
    if "current_year" in a:
        if not isinstance(a.get("current_year"), int) or a.get("number_of_years", 1) != 1:
            raise Unusual("years")
        return a["current_year"] + 1
    return previous_year(a)


def weekday(a):
    _neutral_or_off(a, {"date"})
    r = L.local_weekday(str(a.get("date", "")))
    if r.startswith("error"):
        raise Unusual("date")
    return r


# ---- v5 rules: more server text/number tools (each checked against every logged server result) ----

VOWELS = "aeiou"


def _letters_only(a, *keys):
    s = _one_text(a, *keys).strip()
    if not _plain(s):
        raise Unusual("not plain letters")
    return s


def _case_free(a, s):
    """Lowercase s when the result cannot depend on case; otherwise the server decides."""
    if a.get("case_sensitive") is True and s != s.lower():
        raise Unusual("case_sensitive with capitals")
    return s.lower()


def _is_pal(n):
    return str(n) == str(n)[::-1]


def palindrome(a):
    _neutral_or_off(a, {"number", "input_number", "year", "input", "search_direction", "direction",
                        "equidistant_preference", "prefer_lower", "palindrome_type", "range_increment",
                        "search_range", "range_limit", "return_both", "return_multiple", "return_distance"})
    n = next((a[k] for k in ("number", "input_number", "year", "input") if k in a), None)
    if not isinstance(n, int) or n < 10 or _is_pal(n):
        raise Unusual("number")
    if a.get("search_direction", a.get("direction")) not in (None, "both") or a.get("palindrome_type") not in (None, "numeric"):
        raise Unusual("direction")
    if a.get("range_increment") not in (None, 1):
        raise Unusual("increment")
    lo = next(m for m in range(n - 1, -1, -1) if _is_pal(m))
    hi = next(m for m in range(n + 1, 10 * n + 10) if _is_pal(m))
    if n - lo == hi - n:
        pref = str(a.get("equidistant_preference", "")).lower()
        if a.get("prefer_lower") is True or pref.startswith("low"):
            best = lo
        elif pref.startswith(("high", "up")):
            best = hi
        else:
            raise Unusual("tie")
    else:
        best = lo if n - lo < hi - n else hi
    rng = a.get("search_range", a.get("range_limit"))
    if isinstance(rng, int) and abs(best - n) > rng:
        raise Unusual("range")
    return {"palindrome": best, "distance": abs(best - n)} if a.get("return_distance") else best


def repeated_letters(a):
    _neutral_or_off(a, {"input", "case_sensitive", "repetition_threshold", "min_repetition", "min_repetitions",
                        "consecutive_only", "character_types", "only_alphabetic", "ignore_characters"},
                    plain=_plain(_one_text(a, "input")))
    if a.get("consecutive_only") or a.get("ignore_characters") or a.get("character_types") not in (None, ["letters"]):
        raise Unusual("mode")
    k = a.get("repetition_threshold", a.get("min_repetition", a.get("min_repetitions", 2)))
    if k != 2:
        raise Unusual("threshold")
    s = _letters_only(a, "input")
    if a.get("case_sensitive") is None and len(set(s)) != len(set(s.lower())):
        raise Unusual("case_sensitive missing")
    s = s if a.get("case_sensitive") else s.lower()
    counts = {c: s.count(c) for c in dict.fromkeys(s) if s.count(c) >= 2}
    fmt = str(a.get("output_format", "")).lower()
    if fmt == "detailed":
        return counts
    if fmt == "list":
        return list(counts)
    return len(counts)


def name_components(a):
    _neutral_or_off(a, {"full_name", "names", "include_middle_name", "include_suffix", "include_prefix",
                        "extract_middle_name", "ignore_prefixes", "ignore_suffixes"},
                    plain=not isinstance(L.local_name_parts(_one_text(a, "full_name", "names")), str))
    r = L.local_name_parts(_one_text(a, "full_name", "names"))
    if isinstance(r, str):
        raise Unusual("not a plain two-word name")
    return {"first_name": r["first_name"], "last_name": r["last_name"]}


def consonants(a):
    _neutral_or_off(a, {"input", "case_sensitive", "ignore_characters", "ignore_position", "consonant_set",
                        "count_unique", "ignore_special_characters", "include_numbers"},
                    plain=_plain(_one_text(a, "input")))
    if a.get("ignore_characters") or a.get("ignore_position") or a.get("count_unique"):
        raise Unusual("mode")
    s = _letters_only(a, "input").lower()
    cset = a.get("consonant_set")
    if cset is not None:
        if not isinstance(cset, list) or set(cset) - set("bcdfghjklmnpqrstvwxyz"):
            raise Unusual("consonant_set")
        cons = set(cset)
    elif "y" in s:
        raise Unusual("y: consonant or vowel unclear")
    else:
        cons = set("bcdfghjklmnpqrstvwxz")
    freq = {c: s.count(c) for c in dict.fromkeys(s) if c in cons}
    total = sum(freq.values())
    return {"total_consonants": total, "frequency": freq} if a.get("detailed_statistics") else total


def vowels(a):
    _neutral_or_off(a, {*TEXT_KEYS, "case_sensitive"}, plain=_plain(_one_text(a, *TEXT_KEYS)))
    s = _letters_only(a, *TEXT_KEYS).lower()
    if "y" in s:
        raise Unusual("y: consonant or vowel unclear")
    freq = {c: s.count(c) for c in sorted(set(s)) if c in VOWELS}
    return freq if str(a.get("output_format", "")).lower() == "detailed" else sum(freq.values())


def sorter(a):
    _neutral_or_off(a, {"input", "input_string", "case_sensitive", "ignore_case", "group_by_case",
                        "ignore_non_alphabetic", "remove_non_alpha", "sort_order", "sort_direction",
                        "handle_diacritics"}, plain=_plain(_one_text(a, "input", "input_string")))
    if a.get("sort_order", a.get("sort_direction")) not in (None, "ascending"):
        raise Unusual("order")
    s = _letters_only(a, "input", "input_string")
    if a.get("case_sensitive") is True and s != s.lower():
        raise Unusual("case_sensitive with capitals")
    out = "".join(sorted(s, key=str.lower))
    return out.lower() if a.get("ignore_case") else out


def longest_word(a):
    _neutral_or_off(a, {"input_string", "input", "ignore_punctuation", "case_sensitive", "handle_ties",
                        "return_all_longest", "hyphenated_words", "include_numbers"})
    words = _one_text(a, "input_string", "input").split()
    if not words or not all(_plain(w) for w in words):
        raise Unusual("words")
    m = max(map(len, words))
    best = [w for w in words if len(w) == m]
    if len(best) != 1:
        raise Unusual("tie")
    return best[0] if a.get("case_sensitive") else best[0].lower()


def longest_alpha_run(a):
    _neutral_or_off(a, {"input_string", "input", "case_sensitive", "include_non_letters", "min_length"},
                    plain=_plain(_one_text(a, "input_string", "input")))
    s = _case_free(a, _letters_only(a, "input_string", "input"))
    if any(x == y for x, y in zip(s, s[1:])):
        raise Unusual("double letter: strict or not unclear")
    runs, cur = [], s[0]
    for x, y in zip(s, s[1:]):
        cur = cur + y if y > x else (runs.append(cur), y)[1]
    runs.append(cur)
    m = max(map(len, runs))
    best = [r for r in runs if len(r) == m]
    if len(best) != 1 or m < (a.get("min_length") or 1):
        raise Unusual("tie")
    return best[0]


def syllables(a):
    _neutral_or_off(a, {"input", "language", "consider_diphthongs", "ignore_silent_vowels", "advanced_phonetics",
                        "compound_word_handling", "user_defined_exceptions"}, plain=_plain(_one_text(a, "input")))
    s = _letters_only(a, "input").lower()
    if "y" in s or s.endswith("e"):
        raise Unusual("y or silent e")
    groups = re.findall(r"[aeiou]+", s)
    if not groups or any(len(g) > 1 and len(set(g)) > 1 for g in groups):
        raise Unusual("mixed vowel group (diphthong rules unclear)")
    return {"syllable_count": len(groups), "breakdown": groups}


def digit_at(which):
    def rule(a):
        _neutral_or_off(a, {"number", "input", "ignore_sign", "strip_leading_zeros"})
        n = _one_text(a, "number", "input").strip()
        if not re.fullmatch(r"[1-9]\d*", n):
            raise Unusual("not a plain positive integer")
        return int(n[0] if which == "first" else n[-1])
    return rule


V5_RULES = [
    (r"^first_digit_extractor(_v2)?$", digit_at("first")),
    (r"^last_digit_extractor(_v2)?$", digit_at("last")),
    (r"^(closest_palindrome_finder|find_closest_palindrome)$", palindrome),
    (r"^(count_repeated_letters|count_repeated_characters)$", repeated_letters),
    (r"^extract_name_components$", name_components),
    (r"^(consonant_counter|advanced_consonant_counter)$", consonants),
    (r"^(vowel_counter|vowel_counter_plus|advanced_vowel_counter)$", vowels),
    (r"^(alphabetical_sorter|enhanced_alphabetical_sorter)$", sorter),
    (r"^(find_longest_word|longest_word_finder)$", longest_word),
    (r"^longest_alphabetical_substring$", longest_alpha_run),
    (r"^syllable_counter$", syllables),
]


# Server tool name -> rule. Names come from the tools the server gives; matched exactly or by pattern.
RULES = [
    (r"^(first_letter_extractor(_v2)?|extract_first_letter|advanced_first_letter_extractor|enhanced_first_letter_extractor)$", first_letter),
    (r"^(get_last_letter|last_letter_extractor(_v2)?|extract_last_letter(_v2)?|extract_last_character(_v2)?|get_last_character)$", last_letter),
    (r"^(extract_character|character_extractor_v2)$", char_at),
    (r"^substring_extractor$", substring),
    (r"^extract_first_name$", name_part("first")),
    (r"^extract_last_name$", name_part("last")),
    (r"^extract_name_component$", name_part("first")),
    (r"^(string_length_counter|string_length_calculator|count_letters|enhanced_combined_length_calculator|sum_string_lengths_v2)$", length),
    (r"^letter_counter$", letter_count),
    (r"^(character_counter|advanced_character_counter|enhanced_character_counter|advanced_letter_counter)$", count_chars),
    (r"^(unique_letter_counter|enhanced_unique_letter_counter|enhanced_unique_character_counter)$", unique_letters),
    (r"^distinct_combinations$", combinations),
    (r"^(reverse_string|reverse_order|reverse_number)$", reverse),
    (r"^(string_concatenator|advanced_string_concatenator)$", concat),
    (r"^(ascii_converter(_plus)?|ascii_lookup(_plus)?|enhanced_ascii_code_finder)$", ascii_code),
    (r"^(char_to_binary|character_to_binary)$", binary),
    (r"^(digit_sum_calculator|date_digit_sum)$", digit_sum),
    (r"^digit_product_calculator$", digit_product),
    (r"^(prime_factorizer|prime_factorization)$", prime_factors),
    (r"^(sum_calculator|advanced_sum_calculator)$", add),
    (r"^(calculate_difference|difference_calculator|advanced_difference_calculator)$", difference),
    (r"^(advanced_arithmetic|advanced_arithmetic_calculator)$", arithmetic),
    (r"^enhanced_previous_year_calculator$", previous_year),
    (r"^next_year_calculator$", next_year),
    (r"^enhanced_year_calculator$", year_calc),
    (r"^enhanced_day_of_week_calculator$", weekday),
]
_COMPILED = [(re.compile(p), f) for p, f in RULES + V5_RULES]


def route(tool_name, args):
    """Local result for this server call, or None (= call the server)."""
    for pattern, rule in _COMPILED:
        if pattern.search(tool_name):
            try:
                return rule(dict(args))
            except Unusual:
                return None
            except Exception:  # noqa: BLE001 - any surprise: let the server do it
                return None
    return None


def has_rule(tool_name):
    return any(p.search(tool_name) for p, _ in _COMPILED)
