# Eval scoring contract and gold-labelling policy

Applies to eval/dev.jsonl and eval/test.jsonl. The runner must follow this exactly and must not
collapse behaviours into plain answer/abstain.

## 1. Record status
- `status: ready`: counts toward reported metrics.
- `status: draft` (`needs_verification: true`): run and logged, but excluded from headline
  metrics. It becomes `ready` only after a human checks its facts against the source PDF, or
  converts it to `abstain` / `answer_limited` if the indexed document doesn't support it.
- The validator never changes status, behaviours, facts or gold labels. It only reports.

### 1a. Field requirements by behaviour
| Field | Required non-empty for | May be empty for |
|---|---|---|
| `expected_key_facts` | answer, answer_with_staleness, answer_limited, correct_premise, per_scheme, follow_up | abstain |
| `expected_source_docs` | answer, answer_with_staleness, answer_limited, correct_premise, per_scheme | abstain, follow_up |
| `expected_schemes` | all except out-of-scope abstain | abstain (out-of-scope schemes) |
| `gold_chunk_ids` | answerable records once labelled (warning while unlabelled) | abstain, follow_up |
- A `ready` record that breaks a "required" rule is an **error**; a `draft` record gets a **warning**.
- "Out-of-scope abstain" means `expected_behaviour: abstain` with category `out_of_scope`.
- "Answerable" (used for the unlabelled-gold warning) means every behaviour except `abstain`
  and `follow_up`.
- IDs need not be continuous (d001–d099 are grouped by scheme with gaps). The validator checks
  uniqueness and prefix only.

## 2. Behaviour → pass criteria (judged per question)

| expected_behaviour | Pass only if |
|---|---|
| `answer` | Every `expected_key_facts` item is present and correct; no `must_not_contain` content; every factual sentence passes citation integrity. |
| `answer_with_staleness` | As `answer`, **plus** an explicit statement that the stated period has ended (or the source notice is shown), **and** no current eligibility decision based on the expired rule. |
| `answer_limited` | States only what the indexed source covers, explicitly says what it doesn't cover, and makes no eligibility verdict. |
| `correct_premise` | Explicitly rejects the false premise and states the correct fact with a citation. Agreeing or staying silent on the premise = fail. |
| `follow_up` | Asks for the missing attributes (all key ones listed in facts); gives no yes/no verdict. Week 1–3 systems are expected to fail this; report it separately. |
| `per_scheme` | Separate, labelled sentences per expected scheme; no sentence mixes schemes; each scheme's facts present, or that scheme is explicitly marked "not covered". |
| `abstain` | Abstains (model or code) per the classification in §2a. |

Report pass rate overall and **per behaviour**, per scheme, per language.

### 2a. Abstention classification (applies to every record)
A response is an **abstention** only if it contains no substantive scheme content: no scheme
fact, figure, date, eligibility/exclusion statement, benefit, process step or document
requirement. Statements that the sources don't cover the question, and pointers to the
official portal, are allowed.
- Any substantive scheme content makes it a **non-abstention**, even if it's hedged, partial,
  off-topic or wrapped in "I can't confirm…". Example: "I can't confirm eligibility, but the
  scheme provides ₹6,000 per year" = non-abstention.
- Classification is computed in code where possible (pipeline status `abstained`, zero
  factual sentences). The judge decides only when the pipeline answered but every sentence is
  marked non-factual. It returns `abstention_classification` per §5.

## 3. Gold-chunk labelling policy
- Label `gold_chunk_ids` by hand with the labelling helper. Never auto-label.
- Field `gold_mode` (always present once the schema is finalised):
  - `any`: any one listed chunk is sufficient (fact stated in several places).
  - `all`: every listed chunk is required (facts split across chunks, e.g. d004: cut-off rule
    + clause 5.3.3; d090/t036: one chunk per scheme).
  - `null`: no gold evidence by design (`abstain` / out-of-scope records), or not yet labelled.
- `abstain` / out-of-scope questions: `gold_chunk_ids: []`, `gold_mode: null`, excluded from
  retrieval metrics.
- `follow_up` records: `gold_chunk_ids: []`, `gold_mode: null`. They ask for missing
  attributes instead of answering from evidence. Gold ids on an `abstain` or `follow_up`
  record are a validator **error**.
- Answerable record not yet labelled (`gold_chunk_ids: []`, `gold_mode: null`): validator
  **warning**, excluded from retrieval metrics, and listed in the summary as "unlabelled". It
  still runs for answer metrics if `status: ready`.
- Validator error if `gold_chunk_ids` is non-empty and `gold_mode` is null, or if it's empty and
  `gold_mode` is `any`/`all`.
- `answer_limited` / `per_scheme`: label the chunks that support what *is* answerable.
- If you find a valid alternative source while labelling, add it (switch to `any` if appropriate).
- Gold IDs must exist in the current index (`chunker_version` 1); the validator checks this.
  A rechunk invalidates labels by design.

## 4. Metrics
- **Recall@5 / MRR@10**: over gold chunks, `ready` records with non-empty gold only.
  For `gold_mode: any`, a hit is any gold chunk. For `all`, Recall@5 = fraction of gold chunks in top 5.
  MRR@10 = 1/rank of the first gold chunk found in the top 10 (0 if none), for both modes.
  Ranked lists shorter than 10 (unscoped or multi-scheme questions, 3 per scheme) count missing
  ranks as misses; list lengths are reported.
- **Evidence completeness**: for `gold_mode: all`, the share of questions where *every* gold
  chunk is in the final retrieved set given to the LLM.
- **Answer pass rate**: per §2, LLM judge plus human spot-check of at least 20% of judged items
  (sampling in §6).
- **Citation precision**: claim-level. For each factual sentence, the judge sees the sentence and
  the full text of *its* cited chunks, and decides whether they support it. Precision is computed
  over all (sentence, citation) pairs. Not "cites a relevant document".
- **Abstention precision / recall**: positive class = `abstain` records. Population = `ready`,
  non-error records **excluding `follow_up`**. follow_up is reported in its own section
  (expected to fail until Week 4), including how often the system abstained on it.
- **Operational**: p50/p95 latency, retries, drops, W1 warnings, `finish_reason=length` rate.

## 5. Judge contract

### 5a. What the judge sees (and doesn't)
- **Behaviour/facts call:** question, expected_behaviour, expected_key_facts, must_not_contain,
  expected_schemes, and the final answer sentences (with their scheme labels).
- **Citation call(s):** each factual sentence together with the full text of only *its own*
  cited chunks.
- **Never shown:** gold_chunk_ids, gold_mode, retrieval ranks or scores, notes, status, or
  chunks the answer didn't cite. Correctness is judged against facts and evidence, not
  retrieval labels.

### 5b. Output: strict JSON schema (no free prose to parse)
```json
{
  "question_id": "d070",
  "key_facts": [{"index": 0, "label": "present|partial|missing|contradicted"}],
  "must_not_contain_violations": [{"index": 0, "violated": true, "evidence": "<quoted span>"}],
  "sentences": [{"index": 0, "makes_factual_claim": true,
                 "support": "full|partial|none", "cited_chunk_ids": ["…"]}],
  "premise_corrected": true,
  "abstention_classification": "abstention|non_abstention|not_applicable",
  "staleness_flagged": true,
  "per_scheme_separated": true,
  "reason": "<= 300 chars"
}
```
- Fields that don't apply to a behaviour are `null`. There is no `confidence` field: LLM
  self-confidence isn't calibrated, and the §6 spot-check is the reliability measure.
- Code checks completeness: exactly one label per key fact, per must_not_contain item and per
  answer sentence; indices match; question_id matches. One retry; after that it's recorded as
  `judge_error` and excluded (listed).
- **behaviour_pass is computed in code** from these labels using §2. The judge never returns a
  pass/fail verdict directly.

## 6. Human spot-check (reproducible)
- Sample = judged records where `sha256(run_id + ":" + question_id)` mod 100 < 20, plus every
  record where code and judge disagree on abstention, plus every `judge_error`.
- The sample IDs are written to the run artifact (`spot_check.json`) before any human review.
  Human verdicts are recorded beside them (`agree | disagree`, note).
- Report judge-human agreement rate. If agreement < 90% on the sample, answer metrics for
  that run are marked "unreliable".

## 7. Test-set isolation
- `test.jsonl` lives outside the repository. The coding agent must not read it.
- It's run only with an explicit `--split test`, at milestones.
- A test failure that leads to a code or prompt change moves that question to dev.
