# LiveBench questions in our fine-tuning data: none found

Checked on 2026-12-10. This replaces the result of 2026-12-06, which missed four training files of the Kimi K3 release adapter `k3v2-thinking-2` and all files of Qwen 3.5 397B. The 50 files of that check are part of this one, with the same SHA-256 hashes, numbers of rows and counts as on 2026-12-06.

1. We compared the 1,000 prompts (first turn) of LiveBench release 2024-11-25, read from the pinned revisions of its six question datasets, with the user-side prompt of every row in the training files of eight adapters of the six trained models: the six release adapters and two earlier adapters (table below).
2. These are 68 files (710 MB, 48,474 rows, 9,918 distinct prompts). For each adapter they cover its whole training lineage, from the first fine-tune to its last round. Three kinds of file were read: the training rows as written, the copy of these rows in the trainer's format where the training line wrote one, and the pairs files of each thinking mode before their merge where a round made its pairs per mode.
3. Both sides were normalised the same way: Unicode NFKC, lower case, every run of white space to one space, strip. A match is one of three: a LiveBench prompt equal to a training prompt, the first 200 characters of a LiveBench prompt inside a training prompt, or a training prompt longer than 100 characters inside a LiveBench prompt.
4. In every file, for every adapter and in total, 0 LiveBench prompts are equal to a training prompt, 0 LiveBench prompts have their first 200 characters inside a training prompt, and 0 of the 4,191 distinct training prompts longer than 100 characters occur inside a LiveBench prompt.
5. The first 200 characters of 0 LiveBench prompts occur in any text of a training row (answers, reasoning, IDs and metadata too).
6. The check can find a match: the 1,000 LiveBench prompts, planted as training rows in each of the three row layouts of the training files with changed case and added white space, were all found (1,000 of 1,000 for equal text and for the first 200 characters, 994 of 994 for the third count).

| Model | Adapter | Role of the adapter | Training files read | Rows in these files | Rows trained on | Matches |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash | `dsv2-thinking-round` | release | 10 | 5,906 | 2,953 | 0 |
| GLM 5.3 | `glm53-v3-r2` | release | 10 | 7,799 | 2,695 | 0 |
| GLM 5.3 | `glm53-v2th-think` | earlier adapter; its rows are still in the public benchmark tables | 9 | 5,772 | 3,166 | 0 |
| GLM 5.4 | `glm54-r2` | release | 10 | 7,640 | 2,644 | 0 |
| Kimi K2.6 | `k26-v3-r4` | release | 10 | 8,730 | 4,365 | 0 |
| Kimi K3 | `k3v2-thinking-2` | release (one adapter for both thinking modes) | 5 | 2,765 | 2,765 | 0 |
| Kimi K3 | `k3v3-r2` | earlier adapter (the earlier thinking-on candidate) | 3 | 2,288 | 2,288 | 0 |
| Qwen 3.5 397B | `qwen35-397b-r13` (stage `r13`; lineage `sft`, `r11`, `r12`, `r13`) | release | 14 | 8,486 | 2,930 | 0 |
| All six models | eight adapters | six release adapters, two earlier adapters | 68 | 48,474 | 23,198 | 0 |

How to read the table:

- Training files read. Three files belong to two adapters each: the first fine-tune file of GLM 5.3 and its trainer copy, and the first fine-tune file of Kimi K3. The column therefore adds up to 71, and the last row counts each file once (68).
- Rows in these files. A row counts once for each file that holds it. A trainer copy repeats the rows of the file it was written from, and a merged pairs file repeats the rows of the two per-mode files. The 9,918 distinct prompts of point 2 count each prompt once over all files.
- Rows trained on. The rows of the first fine-tune and of each later training stage, counted once per adapter (for a round: its pairs). The last row counts the shared first fine-tune files once.
- Matches. The sum of the three counts of point 4 and the count of point 5.

7. Qwen 3.5 397B: the 14 files are the trained files of its lineage (the first fine-tune `sft`, then the rounds `r11`, `r12` and `r13`). For each of the four stages we read the training rows and their trainer copy (8 files: 304 rows, then 998, 842 and 786 pairs). For each of the three rounds we also read the two per-mode pairs files before the merge (6 files; their rows add up to the round's pairs). Its source files were not read: the question pools, the questions and task requests drawn for each round, the safety request pools and the safety source rows (26 files). Every row that was trained on is in the 14 files, and no source file of this kind was read for the other models either.
8. Not checked: wording, because only equal text and text inside text can be found this way, so a paraphrase, a translation or the same problem from a shared public source in other words would not be found.
9. Not checked: whether the lists of training files name every training file (the lists were written earlier, for another audit of the same training files, and were taken as they are), and what the makers of the untrained models trained on.
10. Nothing of the sealed test was opened, and no training text is in the result.
