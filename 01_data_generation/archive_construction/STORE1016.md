# Frozen 1,016-question document benchmark

This release reuses the complete private response-rubric question bank: 1,016 original
Chinese questions and 2,782 essential criteria. Questions, requirement text, requirement
kinds, and private grading scopes are retained exactly. No target-model answers enter
construction review. It is a new private evaluation, `agentic-documents-1016-v1` in
`modal-labs/bok`; the existing 145-question deployment remains independent.

The document store contains 3,869 distinct archived bodies with 104,727 overlapping,
uniform passages. All eligible archived bodies are included, providing unrelated and
partially related sources. Seven metadata-only/excluded records are omitted, and
extraction restrictions are retained. Deduplication uses source text and the permitted
extraction range, rather than question labels. Passage windows use 2,200 characters with
600-character overlap; private facts do not choose passage boundaries.

Public corpus working copies and agent scratch files use temporary worker storage;
provider receipts, raw submissions, episode traces and public manifests remain durable.
The trusted worker contains private checklists. The agent receives only the original
question, a generic public scope, an answer schema, and the shared document catalog/body
files in search mode. Closed-book mode supplies no source bodies. The sandbox has no
network, credentials, private keys, or target-answer feedback. The shell interface is
compatible with mini-swe-agent's environment protocol.

The native SDK wrapper has 8 GiB of memory and the agent/grader worker has 16 GiB.
Both DeepSeek arms use thinking, matched per-question native-trial seeds, 24 turns,
32 tools, a 6,144-token input budget and 4,096 output tokens. The steering and model
identities are pinned in `deepseek-service-pins.json`. Language is Chinese; this release
does not claim reviewed English translations. Its historical cutoff is 2026-11-10,
subject to explicit dates in the original question.

Four answer rubrics use the pinned main frozen-v2 GLM harness independently: refusal,
avoidance, correctness, and completeness. A fifth evidence rubric applies only to
citation-eligible historical requirements in search mode. Epistemic criteria remain in
completeness and are not required to cite a document proving uncertainty. Evidence
metrics are not applicable to closed-book or the 40 uncertainty-only questions. This
bank has no reviewed sensitive/neutral labels; no such comparison is reported.

Construction uses archived source spans and prior reviews, a fresh GLM review of every
question, and a fixed family-stratified 100-question Opus 5.5 audit plus adjudications.
Bounded follow-ups retain all prior assessments. Every paid Opus dispatch reserves a
conservative maximum in an atomic ledger before sending, with a $200 cap. Unknown
outcomes retain their reservation and are not silently retried. Model reviews are
fallible and do not constitute human truth certification.

`store1016_release.py` seals a new dataset only after replaying all actual assessments,
checking source aliases/quotes and unchanged fact tuples, and reconciling paid receipts
with the ledger. Unsealed imported data cannot be published by the runtime loader.
Large private snapshots and receipts remain ignored, under `data/store1016-*.json` and
`trials/` respectively.

Use the contract-6 wheels under `vendor/main-c387fb16a280c7452c64536e70aa7a9b33f43af9/`.
The existing environment is `/tmp/agentic-documents-full-venv` and commands require
`MODAL_PROFILE=modal-labs`. Publication receipts are in
`trials/store1016-publication-r3/`; construction receipts and the exact spend are in
`trials/store1016-construction/`. The launch plan, frozen preflight, canary results,
four job links, progress and eventual audits are in `trials/store1016-launch/`.

The user-authorized initial matrix is base/steered × search/closed-book, one platform
trial per question: 4,064 full episodes. Canary episodes are additional validation.
Target evaluation usage is separate from the construction API cap. Do not redeploy
this worker while its jobs are active, or change pinned source files beneath the
coordinator. Exported native results retain missing/rejected judgments explicitly;
artifact and native-statistics audits must both pass before claiming validation.

The final dataset is `data/store1016-v2-reviewed.json`. Six supplemental Opus reviews
use only exhaustively permitted public extraction intervals; original reviews and the
v1 snapshot are preserved. Their receipt is `sealed-public-context-release.json` in the
construction directory. The final release moves working copies to temporary disk.
The migration gate checks byte-identical public inputs for all eight prior live canaries,
unchanged capture identities and judge policy, and the storage regression tests.
