# Final experiment evidence

The retained configuration is **Evidence Few-shot with 10 relation types
and relaxed schema checks**. DEV selected the C+S stage. Frozen TEST also
evaluates the other combinations on the same extracted triples.

Run [the CPU replay](../README.md#reproduce-the-main-result-from-a-fresh-clone)
to restore the files to the usual workflow paths and rescore TEST.

| Stage | Published results |
|---|---|
| TRAIN relation counts 10, 12, 16, 20 and 30 | [Summary](training/schema_sizes/summary.csv), [five seeds](training/schema_sizes/by_seed.csv), [selection](training/schema_sizes/selection.json) |
| TRAIN prompt comparison at 10 relations | [Summary](training/prompts/summary.csv), [five seeds](training/prompts/by_seed.csv), [selection](training/prompts/selection.json), [citation audit](training/prompts/citation_summary.csv) |
| DEV on the selected extractor | [Profile comparison](dev/fewshot/comparison.csv), [selected s_relaxed C+S](dev/fewshot/selected_comparison.csv), [citation audit](dev/fewshot/support_metrics.csv), [relaxed S plus endpoint P](dev/relaxed_endpoints/auto_summary.csv) |
| TEST with frozen s_relaxed | [By seed and size](test/auto_metrics.csv), [automatic summary](test/auto_summary.csv), [parsing and coverage](test/test_parse_quality.csv) |
| Human TEST evaluation | [Manual summary](proposal_manual_summary.csv), [precision-retention frontier](precision_retention.png), [paired filter analysis](test/test_paired_manual.csv), [citation support](test/support_metrics.csv) |

## Manual precision and retention

Each stage has a separate sample of 100 accepted triples. Uncertain labels
are excluded from precision. Retention and correct-fact removal use the
same fixed 100 raw claims. Precision intervals are Wilson 95%.

| Stage | Correct / decided | Manual precision | 95% interval | Raw retention | Correct raw facts lost |
|---|---:|---:|---:|---:|---:|
| Raw | 3 / 100 | 3.0% | 1.0-8.5% | 100% | 0 / 3 |
| C | 6 / 99 | 6.1% | 2.8-12.6% | 100% | 0 / 3 |
| C+S | 16 / 99 | 16.2% | 10.2-24.7% | 69% | 0 / 3 |
| C+S+P (quote only) | 6 / 100 | 6.0% | 2.8-12.5% | 69% | 0 / 3 |

The [paired analysis](test/test_paired_manual.csv) follows the same items
through each filter. S kept 6/6 correct claims and removed 24/93 incorrect
claims from the C sample. P kept all 100 claims in the C+S sample. Across
the full test set, C+S had 2,402 edges and C+S+P had 2,398. The two
stage-specific estimates of 16.2% and 6.0% came from separate draws.

## Citation existence and support

The separate [TEST provenance audit](test/support_metrics.csv) examined 40
claims from C+S. The quote-existence rule accepted all 40. Nine claims
were correct in the full documents, and the displayed quotation supported
seven. Support precision was 17.5%. Support recall was 100% because the
rule accepted every item. The audit evaluates the displayed quote for
each item.

On DEV, the semantic judge retained only 0.13% of raw IDs and removed
98.83% of raw predictions matching gold. The frozen TEST provenance
ablation therefore uses the quote-existence rule.

## Parsing and coverage

Of 500 TEST responses, 495 parsed normally and five required recovery.
None failed. The five recovered responses all reached the output cap.
Average latency was 143.4 seconds for recovered responses versus
13.1 seconds for normal responses. Recovery preserved three raw gold
matches across the five recovered documents. The
[per-status analysis](test/test_parse_quality.csv) reports these counts and
latencies alongside coverage. Each group contains different documents.

## Selection and limits

- The TRAIN prompt comparison used the same five disjoint blocks of 25
  documents. Evidence Few-shot found 37 unique matches against the
  baseline's 22. Its gold precision was 4.41% compared with the
  baseline's 5.42%.
- On DEV, relaxed C+S improved F1 over raw in five of five samples. Mean
  F1 was 2.71% versus 2.56%. The selected stage retained 66.39% of raw IDs.
- The [automatic TEST table](test/auto_summary.csv) contains all eight
  combinations. At 200 documents the selected C+S retained about 70% of
  raw IDs and reached 7.35% gold precision versus 5.33% for raw.
- Exact normalized gold matching can miss valid facts. The five TEST
  seeds overlap. This was a follow-up evaluation on a previously used
  split. A fresh holdout is needed to confirm the final choices independently.
