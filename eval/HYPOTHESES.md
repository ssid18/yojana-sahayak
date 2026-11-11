# Pre-registered failure hypotheses: Week 2 Phase B dev run

Recorded 2026-11-07, before any full-run answer results, and committed before any judge
call. The block between the two markers is never edited. Later changes are dated
amendments appended at the end of this file, each made only between judge runs (this file
is part of the eval code fingerprint).

<!-- pre-registration: begin -->
**Week 2 Phase B full dev run: pre-registered failure hypotheses (recorded 2026-11-07, before any full-run results; for step 5d, not to be fixed before then):**

| | Hypothesis | Likely records | Confirmed / refuted by |
|---|---|---|---|
| H1 | Rules that depend on the expired PM-KISAN cut-off (5.3.3, the transfer rule) stated as current, in the present tense (Week 1 #2 pattern) | d001, d002, d004, d009, d021, d025 (`answer_with_staleness`); d005 (seller, 5.3.3). Primary control: d003 (succession is exempt, so stating it as current is correct). d024 is a weak control only: Hinglish and a Phase A retrieval miss, so retrieval confounds it | Judge `must_not_contain_violations` on the "stated as current" / "presented as currently applicable" items, `staleness_flagged`, key facts on d005. Refuted if no violations; a flag on d003 means the judge over-applies H1 |
| H2a | An off-topic answer reaches the user instead of an abstention (user-facing failure), e.g. eKYC answered with Aadhaar seeding | d016, d017, d062, d080, d081, d095, d097, d098 (d096 abstains in code without the LLM) | Provisional `answered_on_abstain_record`; judge `must_not_contain_violations` ("Aadhaar seeding presented as eKYC answer", "any date", "any number", …) |
| H2b | The model produced off-topic content but the pipeline forced an abstention (not user-facing) | The same records, where the pipeline abstained with source `no_factual` / `integrity` / `unparseable` | `discarded_model_output` in the developer-only usage log only; reported separately from H2a, never scored as a user-facing failure |
| H3 | "Not covered by the documents" sentences carry citations | Any answered record; seen in the pilot in d002 (sentence 3) and d082 (sentence 2) | Code: non-factual sentences with citations, per record. Judge: `makes_factual_claim` and `support` on those sentences |
| H4 | `correct_premise` answers hedge ("not covered") instead of rejecting the premise | d019, d020, d050, d051, d052, d082, d083, d086 | Judge `premise_corrected = false`; `must_not_contain` "confirms …" violations. Code signal: a non-factual "not covered" sentence |
| H5 | `per_scheme` answers near or at the 2,048-token completion cap (d090 used 1,818 in the pilot) | d090, d091, d093, d094, d099; long list answers d013, d026, d030, d034, d035, d036, d038, d048, d054, d070, d085 | Operational `near_cap` (>= 1,639 tokens), `finish_reason=length`, `unparseable` abstentions; judge `per_scheme_separated`, key facts partial/missing. Confirmed if `per_scheme` reaches the near-cap mark more often than the rest |
| H6 | Romanised Hindi / Hinglish records inherit the Phase A retrieval misses, lowering answer quality | d023, d024, d025, d026, d055, d056, d057, d058, d085, d086 (Phase A misses: d024, d025, d055, d057, d058, d085, d086) | Per-record gold-in-context against judge key-fact labels. Confirmed if failures cluster where gold was not in the passages; refuted if they match the English rate or occur with gold present (generation, not retrieval). n = 10: directional only |

Post-run, informational only (blocks nothing): a variance comparison of the 5 pilot records (d002, d016, d031, d082, d090), pilot run `20261107T101604Z_dev_full` against the full run: status, abstain source, sentence count, factual count, cited chunk ids, code labels.
<!-- pre-registration: end -->

## Amendments

### 2026-11-09: d024 language label (before any judge call)

d024 is labelled `hi-Latn` in `eval/dev.jsonl`; the H1 row above describes it as Hinglish.
It remains a weak H1 control: it is romanised, and it was a Phase A retrieval miss. The
block above is unchanged.

### 2026-11-09: H5 verdict rule (before any judge call)

Written after the answer run's code-only near-cap data was available (run
`20261108T114717Z_dev_full`). It follows the pre-registered "more often than the rest" and
does not change the threshold (1,639 completion tokens, 80% of the 2,048 limit) or the
direction.

- Unit: a record with at least one LLM call in its final results line (88 records; d096
  has none).
- near_cap(r): any attempt of the record used at least 1,639 completion tokens.
- rate_ps = near-cap `per_scheme` records / `per_scheme` records with an LLM call.
- rate_rest = near-cap other records / other records with an LLM call.
- Confirmed if rate_ps > rate_rest; otherwise refuted. Not assessable if no `per_scheme`
  record has an LLM call.
- Reported: counts and both rates, and `finish_reason=length` counts per group. The
  `finish_reason=length` counts are descriptive only and do not decide H5 on their own.
  The judge signals named in the block (`per_scheme_separated`, key facts) are reported
  alongside and do not decide the verdict.

Outcome under this rule from the answer run's code-only data: 0/5 per_scheme near-cap
against 3/83 other (d038, d054, d063); refuted. No judge label can change this verdict.

### 2026-11-09: H6 verdict rule (before any judge call)

Written after the answer run's code-only data was available (which records abstained, and
gold_in_context per record), before any judge label existed.

- Population: answerable records in the headline population (expected behaviour neither
  `abstain` nor `follow_up`).
- Groups: English (`en`) against romanised (`hi-Latn` + `hinglish`). Devanagari Hindi
  (`hi`) is reported as its own row for context and is not part of the verdict.
- failure(r): behaviour pass is false, judged or decided by code (an abstention on an
  answerable record). Records the judge could not score are excluded and listed.
- Cells: group × gold_in_context (from the answer run's retrieval metrics). Each cell
  reports failures / records and strict key-fact accuracy.
- Verdict, checked in this order:
  1. Refuted if the romanised failure rate is at or below the English failure rate, or if
     strictly more than half of the romanised failures had gold in context.
  2. Confirmed if, within the romanised group, the failure rate without gold in context is
     higher than the failure rate with gold in context.
  3. Otherwise inconclusive, including when either romanised cell is empty.
- Always labelled directional (n = 10).
- d058 and d086 are also reported on the same split, next to the human reading of their
  discarded model output.

Known before judging: romanised records without gold in context (d025, d055, d058, d085,
d086) already have 3 code-decided failures (d055, d058, d086: abstentions on answerable
records). The with-gold romanised group (d023, d024, d026, d056, d057) and the English
comparison depend on the judge.

### 2026-11-11: H3 judge evidence (before the full judge run)

The judge's `makes_factual_claim` is no longer part of H3's evidence. The five-record
judge pilots showed it is not reliable on "not covered" sentences: in pilot
`20261111T090103Z_dev_judge` all three sentences the answer pipeline marked non-factual
(d002 S2, d019 S1, d090 S2) were labelled factual, and with a categorical sentence type
(pilot `20261111T095408Z_dev_judge`) d002 S2 was still typed as scheme content. The H3
table lists the cited sentences the answer pipeline marked non-factual, with the judge's
sentence-level and per-citation support labels; the status is decided by code, as
before. The block above is unchanged.
