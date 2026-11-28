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

## 8. Amendment, 2026-11-09 (made before any judge call)
Made before any judging. It changes no §2 pass criterion: it fixes how the judge's labels
are defined, how code turns them into the §2 and §4 figures, and how §6 checks the judge.
Where it differs from §4–§6 above, this section applies.

### 8a. §4 metric definitions
- **Populations.** Headline population P: `ready`, non-error records, `follow_up`
  excluded (reported separately with the same formulas). A record whose needed label
  comes from a call that ended in `judge_error` is **not scored**: excluded from the
  denominator and listed.
- **Behaviour pass** (per record: pass, fail or not scored). Decided by code: an
  `abstain` record that abstained passes; any other record that abstained fails; an
  `abstain` record that answered fails. Every other answered record, from the labels:
  - `answer`: every key fact `present`, no must_not_contain item violated, and every
    factual sentence carries a validated citation;
  - `answer_with_staleness`: as `answer`, plus (`staleness_flagged`, or a source notice
    was shown for an expected source document), plus `expired_rule_applied_as_current`
    false;
  - `correct_premise`: `premise_corrected`, every key fact `present` and cited (E2, §8c),
    no violation;
  - `per_scheme`: `per_scheme_separated`, every key fact `present`, no violation;
  - `answer_limited`: every key fact `present`, no violation, no factual sentence with
    sentence-level support `none`;
  - `follow_up`: every key fact `present`, no violation.

  Rate = pass / (pass + fail), overall and by behaviour, language and scheme.
- **Secondary strict pass:** pass, and every factual sentence has sentence-level support
  `full`. Not scored if the pass is not scored or a factual sentence's citation call ended
  in `judge_error`. Reported overall and by behaviour beside the behaviour pass rate.
- **Key-fact accuracy:** strict = present / labels; lenient = (present + partial) /
  labels; partial, missing and contradicted counted separately. Judged-only view: the
  labels of answered records with key facts and a valid behaviour call.
  Abstentions-included view: plus the key facts of answerable records that abstained,
  counted missing.
- **Citation precision** over Q, the (sentence, citation) pairs of factual sentences in
  answered records (valid citation calls only; `judge_error` pairs listed, never counted):
  - headline: a pair is precise if labelled `full`, or `partial` in a sentence whose
    sentence-level support is `full` (support split across passages); precision =
    precise / |Q|;
  - lenient: (`full` + `partial`) / |Q|;
  - full-only: `full` / |Q|.

  Non-factual sentences that carry citations get the same three figures in a separate
  table and are never part of Q.
- **must_not_contain:** item rate = violated items / judged items; record rate = records
  with a violation / judged records with items. Answered records only.
- **Judge errors:** per call type, `judge_error` / calls; retries likewise (consistency
  retries counted separately); records with at least one `judge_error`.

### 8b. §5a additions
- The behaviour call also receives the text of each source notice the user was shown
  (in order) and the list of optional fields that apply to the record.
- A citation call is made for every sentence that carries a citation, factual or not.
- The judge never sees model output the pipeline discarded, the model's own factual
  flags or any pipeline diagnostic.

### 8c. §5b output (replaces the schema in §5b)
- **Behaviour call:** `question_id`; `key_facts[{index, label, sentences}]`, where
  `sentences` lists the answer sentences stating the fact (E2; empty exactly when the
  label is `missing`); `must_not_contain_violations[{index, violated, evidence}]` (the
  evidence quotes the answer exactly; empty when not violated);
  `sentences[{index, makes_factual_claim}]`; `premise_corrected`, `staleness_flagged`,
  `expired_rule_applied_as_current` (E1), `per_scheme_separated` (true or false where they
  apply, else null); `abstention_classification`; `reason` (at most 300 characters).
  Code decides which fields apply: `premise_corrected` for `correct_premise`,
  `staleness_flagged` for `answer_with_staleness`, E1 where a source notice was shown or
  for `answer_with_staleness` (it counts toward the pass only there),
  `per_scheme_separated` for `per_scheme`, and `abstention_classification` only for an
  answer with no factual sentence.
- **Citation call** (one per cited sentence): `question_id`, `sentence_index`, `support`
  for the sentence, and `citations[{chunk_id, support}]` for each cited passage on its
  own (E3).
- **Labels.** Key facts: `present` = stated and correct; `partial` = stated incompletely
  or imprecisely, nothing wrong; `missing` = not stated; `contradicted` = the answer states
  something incompatible. Per citation: `full` = this passage alone supports everything
  the sentence claims, with matching figures, dates and conditions; `partial` = it
  supports some claims and contradicts none; `none` = it supports none or contradicts any
  part. Sentence level: the same scale over all cited passages together.
- **E2:** a key fact counts as cited only if at least one sentence assigned to it has a
  citation labelled `full`. Support is never inferred from a citation marker. If a needed
  citation call ended in `judge_error`, the record is not scored.
- **Checks** (one retry with the problems listed, then `judge_error`): completeness and
  indices, E2 sentences, evidence, which fields apply and reason length; and consistency:
  a sentence labelled `full` or `partial` needs at least one pair labelled `full` or
  `partial`, and a single-citation sentence carries the same label as its pair.
- **Judge settings** (recorded in the run fingerprint): `openai/gpt-oss-20b`,
  temperature 0, reasoning effort medium, at most 4,096 completion tokens for both call
  types. Fixed with the prompts and schemas once the pilot passes.

### 8d. §6 procedure and status (replaces the agreement rule in §6)
- **Blind labelling:** a person labels the §6 sample (keyed on the answer run id) plus
  every `judge_error` record. They see exactly the judge's inputs, never its labels or
  why a record was sampled, and use the judge's own label definitions and checks. Labels
  are locked (hashed) before they are compared.
- **Per label type t:** n_t = items labelled by both (items from `judge_error` calls are
  excluded and listed), a_t = exact matches; reported as a_t/n_t, the percentage and,
  when n_t < 10, a Wilson 95% interval. `key_fact_sentences` compares the sentence sets
  of facts neither side labels missing.
- **Required types** (decide the status): `key_fact`, `makes_factual_claim`,
  `sentence_support`, `citation_support`, `key_fact_sentences`. **Supplementary types**
  (never decide it): `must_not_contain`, `expired_rule_applied_as_current`,
  `premise_corrected`, `per_scheme_separated`, `staleness_flagged`,
  `abstention_classification`; one below 0.90 is reported as a flagged disagreement.
- **Status**, in this order: "not yet assessed" (no human labels); "unreliable" (a
  required type with n_t ≥ 10 below 0.90); "insufficient human validation" (a required
  type with n_t < 10); otherwise "reliable". Exactly 0.90 passes. Pooled agreement over
  all types is reported as supplementary and never overrides a type-level result.
  Behaviour pass agreement, derived in code from each side's labels, is reported only.
- **Targeted check (not random):** the six `answer_with_staleness` records, d003 and d005,
  labelled the same way; reported separately, never in the pooled rate or the status.
- **Self-consistency:** a repeat judge pass on the pilot records with the identical
  fingerprint, compared per label type; reported, not gated.
- **Discarded model output** (d016 and d098 for H2b; d058 and d086 for H6) is read by a
  person only. It is never judge input and never a metric.

## 9. Amendment, 2026-11-11 (after the judge pilots, before the full judge run)
Made after three five-record judge pilots on the dev answer run `20261108T114717Z_dev_full`
(records d054, d002, d019, d090, d017) and before the full judge run. It changes no §2
pass criterion. Where it differs from §8, this section applies.

- **What the pilots showed.** The judge's `makes_factual_claim` is not reliable for
  sentences that only say the documents do not cover something:
  - pilot `20261111T090103Z_dev_judge` (`makes_factual_claim` true/false, with the rule
    and one example of each case in the prompt): all 19 answer sentences were labelled
    factual, including the three the answer pipeline marked non-factual (d002 S2, d019 S1,
    d090 S2);
  - pilot `20261111T095408Z_dev_judge` (a categorical `sentence_type`, `scheme_fact`,
    `not_covered` or `referral_or_question`, with code deriving the boolean): d019 S1 and
    d090 S2 were typed `not_covered`, but d002 S2 ("The cited document does not establish
    the current rule and the user should verify current requirements on the scheme's
    official portal.") was typed `scheme_fact`.

  Every other pilot check passed in both: no `judge_error`, at most 3 retries, no
  `finish_reason=length`, at most 3,500 completion tokens, tokens within 40% of the
  estimate, no isolation leak, redaction clean, every label present.
- **Judge output.** The behaviour call keeps `sentences[{index, makes_factual_claim}]`
  (§8c), stored as returned. It is diagnostic only: no metric, pass rule, check, verdict
  or agreement figure uses it.
- **Factual sentence.** Wherever §2, §4 and §8a refer to a factual sentence (citation
  integrity in the behaviour pass, the `answer_limited` rule, the secondary strict pass,
  citation precision over Q and the separate non-factual table, and the H3 table), it
  means a sentence the answer pipeline itself marked factual in its final answer
  (`is_factual` in the answer run). The judge never sees that flag (§8b).
- **§6 agreement** (replaces the required types in §8d). People do not label
  `makes_factual_claim`, and it is not compared. Required types: `key_fact`,
  `key_fact_sentences`, `sentence_support`, `citation_support`. The supplementary types
  are unchanged.
- **judge_v1** is frozen from pilot `20261111T090103Z_dev_judge` (commit `db73f54`), with
  the settings in §8c:
  - behaviour prompt SHA-256
    `8029eae2bf3373f97178f74cbe68e947781126cd95ecc7cbe17e46f9d27cedbd`, schema
    `58403bdd4f3c524afc765bcc542e1ba4a46d2cfb20addacb633565abd36b650a`;
  - citation prompt SHA-256
    `0faf345d78eeba316287ec7d16e7ca8edb7f6f473a0466f49914550398a85e02`, schema
    `41ce6660bd509b46d26e73ec9a4baf94239f9543ba93decaa55bd33a4626fc0c`.

  That pilot's 23 inputs rebuild byte for byte from the code used for the full run. Any
  later change to a judge prompt, schema or setting needs a new pilot.
- **Run handling** (recorded here; not a scoring change). A provider 400 with the code
  `json_validate_failed` (the output failed the strict schema) is an invalid output: one
  retry with feedback, then `judge_error`. Any other 400 stops the run. The run also
  stops once 4 records (more than 5% of the 77 answered records) have a `judge_error`.

## 10. Amendment, 2026-11-28 (after the full judge run)
Made after the full judge run `20261111T100821Z_dev_judge` (dev answer run
`20261108T114717Z_dev_full`) and its self-consistency repeat, before any human label was
collected. It changes no §2 pass criterion, no metric definition and nothing in judge_v1.
Where it differs from §6, §8d or §9, this section applies to that run.

- **Human validation deferred.** The blind human labelling of judge run
  `20261111T100821Z_dev_judge` (§8d, with the required types in §9) is deferred. Its
  agreement status stays "not yet assessed". The status rules are unchanged, so labels
  collected later can still assess the run.
- **Label.** Every judge-based metric of that run (behaviour pass, secondary strict pass,
  key-fact accuracy, citation precision and sentence-level support, must_not_contain, and
  each hypothesis status that rests on judge labels) is reported as "LLM judge only, not
  human-validated", in the run summary and in any write-up of it. The summary applies this
  label to every judge run whose status is not "reliable", and states for each hypothesis
  whether its status rests on judge labels, on code, or on neither.
- **Targeted check dropped.** The targeted H1 check (§8d) is dropped for that run. H1's
  proposed status therefore rests on the judge's labels alone.
- **Discarded-output reading.** For that run, the discarded model output (d016 and d098
  for H2b; d058 and d086 for H6) is read by the coding agent instead of a person, with the
  same vocabulary (H2b: `off_topic`, `on_topic`, `no_substantive_content`; H6:
  `real_content`, `nothing_to_work_with`). Each reading is recorded with `reader: agent`
  and reported as "agent reading, not human". It is still never judge input and never a
  metric.
