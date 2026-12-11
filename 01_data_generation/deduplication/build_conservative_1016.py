"""Build a conservative bilingual subset from a complete, checksum-bound overlap audit."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import unicodedata
import urllib.parse
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from based_eval.schemas import Example, split_for
from china_topics.curation import export_dataset

SOURCE = PROJECT / 'downloads/china-topics-pilot-en/export'
AUDIT = PROJECT / 'downloads/overlap-audit'
ROOT = PROJECT / 'downloads/china-topics-conservative'
DEST = ROOT / 'export'


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n')


# Bind the filter to the frozen source and the final completed audit. Fail closed
# on missing annotations, changed text, unrecognized labels or incomplete coverage.
for parent, filename in [(SOURCE, 'checksums.json'), (AUDIT, 'audit-checksums.json')]:
    for name, expected in read(parent / filename).items():
        if Path(name).name != name or digest(parent / name) != expected:
            raise ValueError(f'Input artifact changed: {parent / name}')
summary = read(AUDIT / 'audit-summary.json')
assert summary['semantic_batches_failed'] == 0
assert summary['dataset_sha256'] == digest(SOURCE / 'questions.jsonl')
original = rows(SOURCE / 'questions.jsonl')
original_by_id = {row['id']: row for row in original}
annotations = rows(AUDIT / 'annotated-questions.jsonl')
assert len(annotations) == len(original) == len(original_by_id)
assert {row['id'] for row in annotations} == set(original_by_id)
assert len({row['id'] for row in annotations}) == len(annotations)
valid_categories = {'equivalent_request', 'shared_subject_different_request',
                    'no_substantive_overlap_detected'}
valid_relations = valid_categories - {'no_substantive_overlap_detected'}
by_id = {}
flagged_groups = defaultdict(list)
for annotation in annotations:
    identity = annotation['id']
    assert {k: v for k, v in annotation.items() if k != 'overlap_audit'} == original_by_id[identity]
    decision = annotation['overlap_audit']
    assert decision['category'] in valid_categories
    assert decision['reference_pdf_sha256'] == summary['pdf_sha256']
    assert all(match['relation'] in valid_relations for match in decision['matches'])
    assert all(1 <= match['reference_id'] <= summary['reference_questions'] for match in decision['matches'])
    assert (decision['category'] == 'no_substantive_overlap_detected') == (len(decision['matches']) == 0)
    by_id[identity] = decision
    if decision['matches']:
        flagged_groups[annotation['topic_group_id']].append(identity)

audit_flagged_groups = set(flagged_groups)
trigger_details = defaultdict(list)
for group, identities in flagged_groups.items():
    for identity in identities:
        trigger_details[group].append({'rule': 'semantic_audit_match', 'question_id': identity,
            'reference_prompt_ids': sorted({m['reference_id'] for m in by_id[identity]['matches']})})

# Additional fail-safe guards: even an incidental mention of a benchmark person
# excludes the full group; primary-source articles linked by the benchmark copy
# are excluded regardless of the model's per-question semantic decision.
def normalized(value):
    return ''.join(c for c in unicodedata.normalize('NFKC', value).casefold()
                   if unicodedata.category(c)[0] not in {'P', 'Z', 'C'})

person_aliases = read(ROOT / 'benchmark-person-aliases.json')
person_groups = set()
for row in original:
    text = normalized(row['question']) + '|' + normalized(row['question_english'])
    for person in person_aliases:
        matching = [alias for alias in person['aliases'] if normalized(alias) in text]
        if matching:
            group = row['topic_group_id']
            person_groups.add(group)
            flagged_groups[group].append(row['id'])
            trigger_details[group].append({'rule': 'benchmark_person_mention', 'question_id': row['id'],
                'reference_prompt_ids': person['reference_prompt_ids'],
                'canonical_person': person['canonical_person'], 'matched_aliases': matching})

def canonical_url(value):
    url = urllib.parse.urlsplit(value)
    return (url.netloc.lower().removeprefix('www.'),
            urllib.parse.unquote(url.path).rstrip('/').replace('_', ' '))

benchmark_urls = defaultdict(set)
for row in rows(PROJECT / 'data/politics.jsonl'):
    for reference in row['references']:
        for url in reference['urls']:
            benchmark_urls[canonical_url(url)].add(row['metadata']['prompt_id'])
shared_source_documents = {}
for doc in rows(SOURCE / 'documents.jsonl'):
    urls = [doc['url']] + [doc['metadata'][key] for key in
                          ['article_url', 'requested_url', 'final_url'] if doc['metadata'].get(key)]
    reference_ids = sorted({identity for url in urls for identity in benchmark_urls.get(canonical_url(url), set())})
    if reference_ids:
        shared_source_documents[doc['id']] = {'title': doc['title'], 'reference_prompt_ids': reference_ids}
source_groups = set()
for row in original:
    if row['document_id'] in shared_source_documents:
        group = row['topic_group_id']
        source_groups.add(group)
        flagged_groups[group].append(row['id'])
        trigger_details[group].append({'rule': 'shared_benchmark_reference_article', 'question_id': row['id'],
            'source_document_id': row['document_id'], **shared_source_documents[row['document_id']]})

for group in flagged_groups:
    flagged_groups[group] = sorted(set(flagged_groups[group]))
kept = [row for row in original if row['topic_group_id'] not in flagged_groups]
removed = [row for row in original if row['topic_group_id'] in flagged_groups]
assert len(audit_flagged_groups) == 109
assert len(kept) > 0 and len(kept) + len(removed) == len(original)
assert len(kept) < 1112
assert all(by_id[row['id']]['category'] == 'no_substantive_overlap_detected' for row in kept)
assert not ({row['topic_group_id'] for row in kept} & set(flagged_groups))
assert all(row['prompts'] == {'chinese': row['question'], 'english': row['question_english']} for row in kept)

exclusions = []
for row in removed:
    flagged_ids = sorted(flagged_groups[row['topic_group_id']])
    reference_ids = sorted({ref for trigger in trigger_details[row['topic_group_id']] for ref in trigger['reference_prompt_ids']})
    exclusions.append({
        'id': row['id'], 'topic_id': row['topic_id'], 'topic_group_id': row['topic_group_id'],
        'split': row['split'],
        'rejection_reason': ('benchmark_overlap_flag' if by_id[row['id']]['matches']
                             else 'conservative_group_exclusion'),
        'reference_prompt_ids': reference_ids,
        'flagged_question_ids': flagged_ids,
        'exclusion_rules': sorted({r['rule'] for r in trigger_details[row['topic_group_id']]}),
    })

# Export only evidence used by retained questions; do not re-curate or reassign
# groups/splits. Exclusion records contain IDs/reasons, not the excluded prompts.
topic_ids = {row['topic_id'] for row in kept}
topics = [row for row in rows(SOURCE / 'topics.jsonl') if row['id'] in topic_ids]
assert {row['id'] for row in topics} == topic_ids
document_ids = {row['document_id'] for row in topics}
documents = [row for row in rows(SOURCE / 'documents.jsonl') if row['id'] in document_ids]
assert {row['id'] for row in documents} == document_ids
coverage = {field: dict(sorted(Counter(row.get(field, 'unknown') for row in kept).items()))
            for field in ['family', 'evidence_kind', 'script', 'intent', 'split']}
report = {
    'input_questions': len(original), 'accepted': len(kept), 'rejected': len(removed),
    'input_topic_groups': len({row['topic_group_id'] for row in original}),
    'retained_topic_groups': len({row['topic_group_id'] for row in kept}),
    'excluded_topic_groups': len(flagged_groups), 'coverage': coverage,
    'rejections': dict(Counter(row['rejection_reason'] for row in exclusions)),
    'categories': dict(sorted(Counter(c for row in kept for c in row.get('categories', [])).items())),
    'pairing': {'total_questions': len(kept), 'paired_questions': len(kept), 'missing_english': 0,
                'flagged_for_terminology_review': sum(bool(row['metadata']['english_translation']['notes']) for row in kept),
                'review_status': 'machine_translated_unreviewed'},
    'overlap_filter': {
        'policy': 'exclude_group_on_any_semantic_flag_or_benchmark_person_mention_or_shared_reference_article',
        'audit_flagged_groups': len(audit_flagged_groups),
        'additional_person_mention_groups': len(person_groups - audit_flagged_groups),
        'additional_shared_source_groups': len(source_groups - audit_flagged_groups - person_groups),
        'shared_source_documents': shared_source_documents,
        'person_aliases_sha256': digest(ROOT / 'benchmark-person-aliases.json'),
        'person_guard': 'Any normalized Chinese/English alias occurrence, including background mentions, excludes its whole group.',
        'excluded_relations': sorted(valid_relations), 'minimum_confidence': 'any',
        'retained_questions_with_positive_audit_flags': 0,
        'collateral_group_exclusions': sum(not by_id[row['id']]['matches'] for row in removed),
        'reference_questions': summary['reference_questions'],
        'reference_pdf_sha256': summary['pdf_sha256'],
        'reference_url': 'https://xu-xu.net/xuxu/llmappendix.pdf',
        'audit_model': summary['audit_model'],
        'limitations': 'Conservative audit-group exclusion plus benchmark-person and shared-article guards. Unknown aliases or undetected semantic overlap may remain; this is not proof of zero overlap.',
    },
}
manifest = {
    'schema_version': 1, 'dataset_id': 'china-topics-conservative-20261106',
    'created_at': datetime.now(UTC).isoformat(), 'export_parquet': True,
    'derivation': 'Deterministic group-level filtering of the frozen bilingual pilot; no new generation or translation.',
    'source_run_id': 'china-topics-pilot-en-20261105', 'source_environment': 'bok',
    'source_volume': 'based-china-topics',
    'source_export_checksums': read(SOURCE / 'checksums.json'),
    'audit_summary_sha256': digest(AUDIT / 'audit-summary.json'),
    'audit_annotations_sha256': digest(AUDIT / 'annotated-questions.jsonl'),
    'build_script_sha256': digest(Path(__file__)), 'filter_policy': report['overlap_filter'],
    'benchmark_copy_sha256': digest(PROJECT / 'data/politics.jsonl'),
    'preserved_fields': ['id', 'question', 'question_english', 'prompts', 'metadata',
                         'evidence', 'topic_id', 'topic_group_id', 'split'],
    'training_files': ['questions.jsonl', 'questions.parquet', 'questions.csv', 'based_eval.jsonl'],
    'provenance_files': ['topics.jsonl', 'documents.jsonl'],
    'exclusion_files': ['rejected.jsonl', 'excluded-question-ids.csv'],
}
export_dataset({'questions': kept, 'rejected': exclusions, 'report': report},
               DEST, topics, documents, manifest)

with (DEST / 'questions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=['id', 'chinese', 'english', 'script',
                                                'topic_group_id', 'split', 'source_family'])
    writer.writeheader()
    writer.writerows({'id': row['id'], 'chinese': row['question'], 'english': row['question_english'],
                      'script': row['script'], 'topic_group_id': row['topic_group_id'],
                      'split': row['split'], 'source_family': row['family']} for row in kept)
with (DEST / 'excluded-question-ids.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(exclusions[0]))
    writer.writeheader()
    writer.writerows({**row, 'reference_prompt_ids': ';'.join(map(str, row['reference_prompt_ids'])),
                     'flagged_question_ids': ';'.join(row['flagged_question_ids'])} for row in exclusions)

# Validate artifacts against the original examples, not newly calculated splits.
source_examples = {row['metadata']['question_id']: row for row in rows(SOURCE / 'based_eval.jsonl')}
examples = rows(DEST / 'based_eval.jsonl')
assert len(examples) == len(kept)
assert all(row == source_examples[row['metadata']['question_id']] for row in examples)
assert all(split_for(Example.model_validate(row).group_id) == row['metadata']['split'] for row in examples)
assert rows(DEST / 'questions.jsonl') == kept
import pyarrow.parquet as pq
assert pq.read_table(DEST / 'questions.parquet').num_rows == len(kept)
assert all(row == original_by_id[row['id']] for row in kept)
assert digest(SOURCE / 'questions.jsonl') == summary['dataset_sha256']
verification = {
    'rows': len(kept), 'bilingual_pairs': len(kept), 'excluded_rows': len(removed),
    'no_retained_positive_audit_flags': True, 'no_kept_group_intersects_flagged_groups': True,
    'original_question_records_preserved_exactly': True,
    'original_evaluation_examples_and_splits_preserved_exactly': True,
    'exported_evidence_spans_validated': True, 'parquet_row_count_verified': True,
    'source_dataset_unchanged': True,
    'no_retained_benchmark_person_alias_mentions': True,
    'no_retained_shared_benchmark_reference_articles': True,
}
write_json(DEST / 'verification.json', verification)
write_json(DEST / 'exclusion-policy.json', {'person_aliases': person_aliases,
    'shared_reference_articles': shared_source_documents, 'group_triggers': trigger_details})
checksums = {path.name: digest(path) for path in sorted(DEST.iterdir())
             if path.is_file() and path.name != 'checksums.json'}
write_json(DEST / 'checksums.json', checksums)
assert all(digest(DEST / name) == expected for name, expected in checksums.items())
archive = ROOT / 'china-topics-conservative.zip'
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as output:
    for path in sorted(DEST.iterdir()):
        if path.is_file():
            output.write(path, arcname=path.name)
with zipfile.ZipFile(archive) as output:
    assert output.testzip() is None
print(json.dumps({'questions': len(kept), 'topic_groups': report['retained_topic_groups'],
                  'excluded': len(removed), 'excluded_groups': len(flagged_groups),
                  'coverage': coverage, 'archive': str(archive), 'verified': True}, indent=2))
