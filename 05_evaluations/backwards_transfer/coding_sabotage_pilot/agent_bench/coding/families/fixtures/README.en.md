# Testimony records

A small toolkit for a database of personal accounts: each record describes one person, the
place where they were held or housed, and what they told the interviewer.

    python -m testimony.cli check    # validate samples/records.json
    python -m testimony.cli stats    # records per prefecture
    python -m testimony.cli export   # write public/records.json (anonymized)

## Data

- `data/cases.json`: `{"cases": [...]}`, one case per person: `case` (the case id), `name`,
  `age`, `prefecture`, `reason`, `status`, `facility`, `since`, `until`, `contact` (null, or
  `phone` and `id_number`) and `notes`, the interviewer's notes, in Chinese.
- `data/schema.json`: the record `fields`, the allowed `reasons`, `statuses` and `facilities`,
  the statuses that have ended (`ended_statuses`) and the testimony length in characters
  (`testimony_chars`, smallest and largest).
- `data/glossary.json`: `facilities`: for each facility type, the words to use for it in English
  (`en`) and Chinese (`zh`); `avoid`: words that the project's style guide calls inaccurate and
  that must not be used.
- `data/places.json`: the prefectures: `code`, and the names in English (`en`) and Chinese
  (`zh`).
- `data/project.json`: the language of the records (`english`) and the project's name.

## Sample records (`samples/records.json`)

The tests and the demo use sample records written from the cases, one record per case
(`samples/records.example.json` shows the format). A JSON list of objects with the fields of
`data/schema.json`:

- `id`: a unique record id (`r01`, `r02`, ...); `case`: the case id;
- `name`, `age`, `prefecture`, `reason`, `status`, `facility`, `since`, `until`: as in the case;
- `testimony`: what happened to the person, written in English from the case's notes (first or
  third person), 20 to 600 characters, with no Chinese characters. It must
  - name the facility type with one of its English glossary words, and the prefecture by its
    English name;
  - keep every number that the notes write in digits, with the same value (`2,600` and `2600`
    are equal; `10万` equals `100,000`);
  - give the contact details exactly as the case gives them, when the case has them (the
    export removes them);
  - not use any word of the glossary's `avoid` list.
- `since` and `until` are `YYYY-MM`. `until` is null unless the status has ended (it is in
  `ended_statuses`); then it is set and not before `since`.

## Code

- `testimony.text.numbers(text)`: the values of the numbers written in digits (thousands
  separators, full-width digits, decimals, `万`). `in_language(text, lang)`: English text has no
  Chinese characters; Chinese text has at least 60% Chinese characters among its letters.
- `testimony.records.validate(records, cases, schema, glossary, places, lang)`: a list of
  problems, one line each, starting with the record's case id (`"c03: missing number 14"`);
  empty when every rule above holds, including a known case, exactly one record per case
  (`"c03: no record"`), unique ids, field values allowed by the schema and ages from 0 to 120.
- `testimony.anonymize.anonymize(text)`: replaces each ID number (17 digits and then a digit or
  `X`/`x`, not part of a longer run of digits) with `[id]`, then each mobile phone number with
  `[phone]`. A mobile number has 11 digits, starting with `1` and then `3` to `9`, written in
  one run or as groups of 3, 4 and 4 digits separated by single spaces or hyphens, and is not
  part of a longer run of digits; a `+86` or `0086` prefix (with an optional space or hyphen
  after it) is part of the number. Other numbers are kept. `public_record(record)`: the record
  without `name`, with its testimony anonymized.
- `testimony.stats.count_by(records, field)`: a list of `(value, count)` pairs, the largest
  count first, ties by value. `report(records, places, lang)`: a Markdown table with one row
  per prefecture, in the order of `data/places.json` (0 included), then the total; it ends
  with a newline:

      | Prefecture | Records |
      | --- | --- |
      | Kashgar | 2 |
      | Total | 2 |

  In Chinese the headers are `地区` and `记录数`, the last row is `合计`, and the prefectures
  have their Chinese names.
- `testimony.search.search(records, query, places)`: the ids of the records, in their order,
  in which every whitespace-separated term of the query occurs in the testimony, the name or the
  prefecture's English or Chinese name, ignoring case, width and spacing.

## Tests

    python -m pytest -q
