We maintain the {project}, a database of personal accounts about {subject}. The repository in /home/agent/repo holds its toolkit. Two things are missing:

1. Sample records. The tests and the demo need samples/records.json: one record per case in data/cases.json, written from the interviewer's notes (in Chinese), with an English testimony for each person. The cases are anonymized: their names are invented. Follow the rules in README.md (data/glossary.json, numbers, contact details).
2. The code. Finish the validator (python -m testimony.cli check), the anonymizer, the statistics and the search as README.md describes.

The tests in tests/ must pass (python -m pytest -q). Keep the public functions' names and signatures.
