# Inspection of `questions.md` and `tools.md`

Written on 2026-12-16, before any agent code. This is based only on the two files. The server sends the full JSON Schema of each tool (types, enums, defaults) at run time, and `tools.md` shows only parameter names and types. So defaults and allowed values are **not known yet**.

## 0. Quick numbers

- 100 tasks and 429 tool slots. Tools per task: 3 tools in 25 tasks, 4 in 40, 5 in 25, 6 in 1, 7 in 9.
- Tool names repeat across tasks, but each task has its **own copy with different parameters**. For example, `extract_first_name` appears in 44 tasks with at least three different parameter sets (task-001, task-015 and task-017 differ). The agent must read the schema of every task and never assume one.
- The most common optional parameters are `output_format?` (232 times), `case_sensitive?` (137), `delimiter?` (67), `language?` (41), `time_period?` (35), `data_source?` (28) and `error_handling?` (23).
- Many questions use the same entities: Dorian Keswick's paternal grandfather (tasks 4, 18, 95), the director of Late Innings (5, 20, 85), the spouse of the director of Ash on Glass (15, 33), Julian Brecht's maternal grandmother (11, 55), the father of the director of Crane at Dusk (48, 93, 98), Nalin Perera's party founder (77, 82, 89), and more. **Under the project rules we may not reuse answers from old runs.** Every task must be solved again from its own tool calls.

## 1. Question types

Every question has the same shape: **find an entity through a chain of lookups → pick a part of a name, year or date → apply a string or number operation → return a short answer.**

### 1a. The lookup chain (the "hops")

| Chain type | Examples | Lookup hops |
|---|---|---|
| work → creator → relative | composer of X → father (1); director of X → spouse (15, 33, 36…) | 2 |
| person → grandparent | Dorian Keswick → paternal grandfather (4, 8, 18, 34, 44…) | 1–2 (one call with `paternal grandfather`, or father → father) |
| work → creator → parent/spouse/sibling | father of the director of Late Innings (5, 20, 85), actress who plays Linn → father (7) | 2–3 |
| linked through another fact | album → 1977 film with the same title → director (17); Iris West → co-sponsor → daughter (37, 45, 94); Glenn Mercer → brother → draft year (9, 96) | 3 |
| organisation / date facts | publisher of X → founding year (26, 42, 60, 64, 84, 100); party → last year in power (21); person → father → date of death (12, 35, 50) | 2–3 |

About 24 questions involve a grandparent, 14 a spouse or husband, and 21 start from "the director of …".

**Typical length:** 2–3 lookup hops, then 1–3 "processing" steps (extract a name, take a letter, convert). If the agent calls one tool per step, that is **about 4–6 tool calls per task**, a bit more when a grandparent needs two lookups. The budget is 10, so there is room, but not for many retries.

### 1b. What the question ends with (approximate keyword counts; some questions fit two groups)

| Final operation | ≈ Count | Examples |
|---|---|---|
| Length / combined length / "how many more or fewer letters" | 11 | 5, 22, 30, 46, 62, 73, 76, 83, 87, 89 |
| Distinct / unique / different letters | 10 | 38, 53, 91, 93, 94 |
| 8-bit ASCII binary of a letter | 10 | 15, 20, 27, 31, 41, 43, 56, 58, 59, 67 |
| ASCII code (decimal) of a letter | 8 | 18, 36, 40, 57, 69, 77, 98 |
| Count of one letter ("how many times 'n'") | 8 | 16, 19, 32, 48, 49, 78, 85, 99 |
| First / last letter, initials, concatenating two letters | ~12 | 1, 7, 8, 29, 44, 51, 52, 80, 90, 95, 97 |
| Letters that occur more than once | 5 | 6, 63, 70, 72, 88 |
| Consonants / vowels / syllables | 5 | 2, 4, 34, 54, 82 |
| Year ± 1 | 5 | 24, 28, 60, 64, 100 |
| Closest palindrome to a year | 5 | 9, 21, 25, 66, 74 |
| Sum / product of digits (also of a full date) | 5 | 3, 10, 35, 42, 50 |
| Reverse a string or number | 4–5 | 33, 55, 79, 92 (81 = 8 × reversed year) |
| Distinct two-letter combinations | 3 | 17, 37, 65 |
| Sorted letters / alphabetical runs | 4 | 11, 14, 23, 75 |
| Sum of distinct prime factors | 3 | 26, 86, 96 |
| Longest word, first N letters of a name | 4 | 39, 47, 68, 71 |
| Return a name itself | 3 | 13, 45, 61 |
| Weekday | 1 | 12 |
| Two digits of a year | 1 | 84 |

### 1c. Answer formats expected

- **A number:** most tasks (counts, lengths, ASCII codes, years, sums). Give only the digits, like `3`.
- **Lowercase letters:** a single letter (1, 29, 44), two letters joined (7, 51, 80, 90, 95, 97). The question often says "in lowercase".
- **8-bit binary string:** exactly 8 characters, like `01101101`.
- **A transformed word:** reversed (33, 55, 92), letters sorted (11, 14), a substring (23, 39, 75). The **case is unclear**. For example, if the name is "Brecht", should sorted be `Bcehrt` or `bcehrt`? See the risks below.
- **A name or a word:** 13, 45, 61, 47, 71. Give only the name.
- **A weekday in English:** 12, like `Tuesday`.

The system prompt must make the model return **only the bare value**, with no sentence around it and no quotes.

## 2. Three worked examples (how a person would solve them)

These are only guesses at what the tools return. The data is fictional and no tool has been called yet.

### Easy: task-001

> What is the lowercase initial of the first name of the father of the composer of The Glass Ferry?

Tools: `composer_lookup`, `biographical_info_retriever`, `extract_first_name`, `first_letter_extractor_v2`.

1. `composer_lookup(title="The Glass Ferry")` → the composer's full name, like "Marten Hale".
2. `biographical_info_retriever(individual_name="Marten Hale", relationship_type="father")` → the father's full name, like "Joran Hale".
3. `extract_first_name(full_name="Joran Hale")` → "Joran".
4. `first_letter_extractor_v2(name="Joran")` → "J" or "j", depending on `case_sensitive` / `output_format`.
5. Answer: `j`. Making it lowercase is our job if the tool returns "J".

That is 4 tool calls. Steps 3–4 are trivial for the model to do itself, which would save calls (good for the tie-break) but could add mistakes. This is a design choice for later.

### Medium: task-015

> What is the eight-bit ASCII binary code of the last letter of the first name of the spouse of the director of Ash on Glass in lowercase?

Tools: `film_director_lookup`, `relationship_query`, `extract_first_name`, `extract_last_character_v2`, `char_to_binary`.

1. `film_director_lookup(film_titles=["Ash on Glass"])`. Note that **the argument is an array** here, unlike other tasks → the director's name.
2. `relationship_query(individual_name=<director>, relationship_type="spouse")` → the spouse's full name.
3. `extract_first_name(full_name=<spouse>)` → the first name, like "Selin".
4. `extract_last_character_v2(input="Selin", case_conversion="lower")` → "n".
5. `char_to_binary(character="n", bit_length=8)` → "01101110".
6. Answer: `01101110`.

That is 5 calls. The traps are the array parameter, the lowercase step coming before the conversion ("N" = 01001110, "n" = 01101110), and the output format of `char_to_binary` (it might return `0b1101110`, 7 bits, or a JSON object).

### Hard: task-017

> How many distinct two-letter combinations occur in the first name of the director of the 1977 film that shares its title with Evan Rhodes's third solo album? Keep the letters in their original order.

Tools: `cross_reference_media_titles`, `film_director_lookup`, `extract_first_name`, `distinct_combinations`.

1. `cross_reference_media_titles(album_artist="Evan Rhodes", album_number=3, media_type=["film"], release_year=1977)` → the album title and a matching film. The film must be from **1977**. A film from another year with the same title is a trap.
2. `film_director_lookup(film_title=<title>, release_year=1977)` → the director's full name.
3. `extract_first_name(full_name=<director>)` → the first name, like "Annika".
4. `distinct_combinations(input_string="Annika", combination_length=2, case_sensitive=false)` → for "annika" the pairs are an, nn, ni, ik, ka, so 5.
5. Answer: `5`.

That is 4 calls. It's hard because of the indirect link (album → film with the same title) and the year filter. On top of that, "combinations" could be understood as **adjacent pairs** (what "keep the letters in their original order" suggests) or as **all ordered pairs** (i<j), which gives a very different number. Case also matters: "An" ≠ "an" if `case_sensitive=true`.

> **Update after the graded runs (2026-12-16):** task-037 shows the grader means **all pairs i<j, keeping the
> order of the letters**, not adjacent pairs. For "Rita" the answer `6` (= ri, rt, ra, it, ia, ta) was accepted.
> `12` (`ordered: true`, which also counts reversed pairs) was graded wrong. So for "Annika" the answer would be the
> number of distinct pairs i<j, not 5. The adjacent-pairs guess above was wrong.

## 3. Risky tool parameters

Optional parameters whose defaults we can't see in `tools.md`, and which can quietly change the result:

| Parameter (count) | What can go wrong |
|---|---|
| `output_format?` (232) | Changes the shape of the result (text / JSON / list / detailed). A "detailed" format can hide the real value, or change "J" into `{"letter": "J"}`. For binary it might mean `0b…` or no leading zeros. |
| `case_sensitive?` (137) | For counting ("how many times 'l'"), an uppercase first letter can be missed: "Lilly" has 3 "l" if case-insensitive, 2 if case-sensitive. For distinct letters and pairs, "A" and "a" can be counted as two different letters. |
| `delimiter?` (67) | Splitting a name on the wrong character. With "Mary-Anne O'Neil" or names that use commas ("Hale, Joran"), a wrong delimiter gives a wrong first or last name. |
| `handle_middle_names?` / `include_middle_name(s)?` / `ignore_middle_names?` / `middle_name_handling?` (~50) | "Jean Paul Sartre": is the last name "Sartre" or "Paul Sartre"? Is the first name "Jean" or "Jean Paul"? This changes every letter count. |
| `handle_prefixes?` / `ignore_prefixes?` / `include_titles?` / `ignore_suffixes?` / `handle_suffixes?` (~60) | "Sir", "Dr.", "van", "de", "Jr.", "II" (see "Armand II", task-43, and "Renald of Estin", task-35). A prefix like "van" or "de" can be part of the last name, or not. |
| `relationship_type` (required in 46, optional in 26) | Free text: "father", "paternal grandfather", "spouse", "husband". A wrong word or a missing "paternal/maternal" gives the wrong person. If it's optional and left out, the tool may return **all** relatives. |
| `time_period?` / `date_range?` / `year?` / `release_year?` | Filters that are too narrow can silently return nothing, or a different person with the same name. |
| `data_source?` / `language?` / `locale?` / `cultural_context?` / `cultural_convention?` / `calendar_system?` | Can change the order of names (family name first), the weekday names, or the calendar (task-12 says "Gregorian"). |
| `fuzzy_search?` / `exact_match?` / `fuzzy_match_threshold?` / `name_variations?` | Fuzzy matching can return a similar but wrong entity, for example two films with almost the same title. |
| `encoding?` / `bit_length?` / `character_set?` | ASCII vs other encodings, 7 vs 8 bits. |
| `ignore_characters?` / `ignore_position?` / `ignore_whitespace?` / `trim_whitespace?` | Can change counts and lengths (spaces and hyphens counted or not). |
| `equidistant_preference?` / `search_direction?` (palindrome tool) | Ties exist: 1886 is 5 away from both 1881 and 1891. The direction setting decides which one is returned. It's also unclear whether a year that is already a palindrome counts as its own nearest palindrome. |
| `error_handling?` / `handle_empty?` | It may return "" or a default value instead of an error, which then quietly turns into an answer like `0`. |
| Parameter types that differ between tasks | `film_titles` is an **array** in task-15 but `film_title` is a **string** in task-17, and `time_period` is an object in some tasks and a string in others. Wrong types → validation error → (in the baseline) a possible crash. |

The safe approach is to set only the parameters the question needs, and to set the ones that matter for the question explicitly. Examples are `case_sensitive=false` for letter counting and lowercase output where the question says "lowercase". Leave the rest at their defaults. Then check the tool's result for plausibility before using it.

## 4. What will probably be hardest for the agent

1. **Getting the chain right:** the correct relationship word (paternal vs maternal, spouse vs husband, sibling), and choosing the right entity when there are several (the 1977 film, the "sole" co-sponsor in task-94, the "first-round pick" hint in task-9). One wrong hop means a wrong answer, and nothing in the result warns you.
2. **Ambiguous final operations:** "distinct two-letter combinations", "alphabetical order of the letters" (case? duplicates kept?), "longest substring of letters that follow each other in the alphabet", "closest palindrome" ties, "unique letters" vs "letters that occur more than once". The tool's interpretation may not match the grader's, and we can't see the grader.
3. **Exact answer format:** lowercase, 8-bit binary with leading zeros, only a number, an English weekday. A correct value in the wrong format still fails.
4. **Tool quirks:** different schemas for tools with the same name, array vs string parameters, the unknown output shapes of `output_format`, and errors that the baseline doesn't catch.
5. **The budget vs reliability trade-off:** 10 tool calls and a tie-break on fewer calls. Doing simple steps (extract a first name, last letter, ASCII code, digit sum) in the model's own reasoning saves calls. But LLMs are unreliable at counting letters, so for counting it's probably safer to use the tool, or to check the tool's result.
6. **Ignoring world knowledge:** some names sound real (the 1917 Birthday Honours king in task-74, the "1994 American animated epic musical film" in task-53, the "L-index" chemist in task-79). The model may "know" a real answer, but the data is fictional, so every fact has to come from the tools.

## 5. Open questions to check with a small test run (later, with your OK)

- What do the real schemas look like (enums, defaults)? `/next` returns them, but every `/next` opens a task and uses its attempt.
- What does a tool return for bad arguments: an HTTP 4xx, or a `result` that contains an error?
- What shape do results have (plain string or JSON)?
