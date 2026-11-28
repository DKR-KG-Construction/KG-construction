# Precision and Retention in Knowledge Graph Repair

Detailed results accompanying the [paper](final_report.pdf).

**C+S remains the frozen TEST configuration.** In the primary automatic TEST sample
(200 documents, seed 0), it yielded **13.5% gold-matched precision at 25.5% raw-source
retention**. In the separate proposal TEST review sample, **C+S+P yielded 35.0% precision
on the human-verified document labels at 23.0% raw-sample retention**. The primary
labels originated in an AI-assisted review.
[Automatic counts](../evidence/tables/automatic_tradeoff.csv) · [Proposal scores](../results/proposal_manual_summary.csv) ·
[Evidence and reproduction](../evidence/reproduction_guide.md)

## Proposal sample and annotation provenance

The original key covers the union of five 200-document TEST draws (seeds 0–4). It assigns
100 unique accepted claims per stage, 375 distinct items after cross-stage deduplication,
and 75 overlap items. The frozen extractor is `qwen2.5:3b`, with fingerprint
`1323a05a080630db` and the judge disabled. The scorer excludes uncertain labels from
precision. Retention uses all 100 sampled raw claims and counts a claim as retained if at
least one of its recorded raw sources survives, including through a merge. The precision
and retention denominators refer to different samples within this protocol.
[Frozen config](../config.yaml) · [Freeze record](test_freeze.json) ·
[Scoring counts and intervals](../evidence/tables/review_label_tradeoff.csv)

| Configuration | Correct / determinate | Precision on saved labels (95% Wilson) | Raw-sample retention | Point frontier |
|---|---:|---:|---:|---|
| raw | 4/98 | 4.1% (1.6–10.0%) | 100/100 (100%) | |
| C | 13/97 | 13.4% (8.0–21.6%) | 100/100 (100%) | Yes |
| C+S | 23/100 | 23.0% (15.8–32.2%) | 25/100 (25%) | Yes |
| C+S+P, quote rule | 35/100 | 35.0% (26.4–44.7%) | 23/100 (23%) | Yes |

The completed sheets and original summary were recovered from a second local checkout.
The primary sheet matches the final file from an AI-assisted annotation workspace byte for
byte. The saved secondary sheet matches all 75 assigned overlap IDs and evidence columns.
The project owner confirmed that humans verified the annotations. Reviewer identities
and the independence of the original reviews are undocumented. The two saved files agree on 73/75
items (97.3%, κ = 0.917). Of four raw-sample claims labelled correct, one was removed
by C+S and by C+S+P. Five uncertain labels (two raw and three C) were excluded from
precision. The score’s separate graph-edge retention for C+S+P is 19.49% across the
five seed runs. That denominator counts raw graph edges summed across seeds.
[Regenerated summary](../results/proposal_manual_summary.csv) · [Reproduction guide](../evidence/reproduction_guide.md)

![Precision and raw-sample retention on the saved proposal review labels](../evidence/review_label_tradeoff.svg)

Each stage samples its own accepted claims. Shared documents and overlapping seeded samples
limit independence. Wilson and item-bootstrap intervals describe uncertainty within the
label sample. They provide limited evidence about between-stage differences.
The frontier marks configurations for which no other plotted point is at least as high on
both axes and strictly higher on one axis. P alone has no proposal review sample.
[Review comparison table](../evidence/tables/review_label_tradeoff.csv)

## Frozen TEST automatic comparison

Automatic precision uses matched Re-DocRED gold edges divided by predicted graph edges.
Raw-source retention uses surviving parsed raw triple IDs divided by all parsed raw triple
IDs. Duplicate triples can collapse into the same predicted edge. Exact mention matching and
incomplete gold limit the interpretation of matched-gold precision and recall.
[Primary table](../evidence/tables/automatic_tradeoff.csv) · [Evaluation definitions](../src/kgrepair/evaluate.py)

| Configuration | Matched / predicted edges | Automatic precision | Raw-source retention | Point frontier |
|---|---:|---:|---:|---|
| raw | 93/2,301 | 4.0% | 3,917/3,917 (100%) | Yes |
| C | 79/2,211 | 3.6% | 3,917/3,917 (100%) | |
| C+S | 71/525 | 13.5% | 997/3,917 (25.5%) | Yes |
| P, quote rule alone | 85/1,925 | 4.4% | 3,172/3,917 (81.0%) | Yes |
| C+S+P, quote rule | 66/439 | 15.0% | 806/3,917 (20.6%) | Yes |

![Automatic precision and raw-source retention on frozen TEST](../evidence/automatic_tradeoff.svg)

The intervals are 95% percentile bootstraps resampling documents within the primary
sample. The original evaluation files in the package preserve all eight configurations and
all seeds and sizes. The figure compares the five configurations tabulated above. Its
frontier uses point estimates and does not account for uncertainty in the rankings.
[Automatic counts and intervals](../evidence/tables/automatic_tradeoff.csv) ·
[Artifact manifest](../evidence/reproduction_guide.md)

## Citation existence, relation support, and document support

**Quote exists** means a nonempty normalized quote matches a substring of the normalized
document. Normalization applies Unicode NFKC, lowercases, and removes characters outside
Python’s Unicode `\w` class as well as underscores. The rule tries the claimed sentence,
then the other sentences, then the joined document, allowing a cross-sentence match.
The frozen P gate also requires eight normalized characters. It requires neither a match
in the claimed sentence nor endpoint names in the quote.
[Normalization](../src/kgrepair/textutil.py) · [Quote rule](../src/kgrepair/repair.py) · [Config](../config.yaml)

**Quote supports the relation** asks whether the matched evidence establishes the head,
relation, tail, and direction. **Document support** asks whether the full document supports
the same directed claim. The original proposal sheets contain full-document labels.
The new 20-item citation audit below provides a focused estimate of quote support. An
independent human quote-support estimate still requires dedicated judgments.
[Annotation guidelines](annotation_guidelines.md) ·
[Item-level evidence join](../evidence/tables/proposal_quote_items.csv)

| Population | Quote exists | Quote-rule pass | Quote supports the relation | Document support |
|---|---:|---:|---|---:|
| All parsed raw sources, full TEST cache | 8,057/9,787 (82.3%) | 8,057/9,787 (82.3%) | Unmeasured | No full-document review of this population |
| All distinct proposal items, displayed quote | 328/375 (87.5%) | 328/375 (87.5%) | Unmeasured | 68/370 determinate (18.4%), human-verified |
| Proposal C+S+P items, displayed quote | 100/100 (100%) | 100/100 (100%) | Unmeasured | 35/100 (35%), human-verified, at 23/100 raw-sample retention |
| Proposal overlap only, displayed quote | 62/75 (82.7%) | 62/75 (82.7%) | Unmeasured | 14/75 (18.7%), saved second review |
| Exploratory C+S+P spot check | 20/20 (100%) | 20/20 (100%) | 3/19 determinate (15.8%), Codex source review | 7/20, saved human-verified labels |

For the spot check, the audit script draws 20 of the 100 C+S+P items from their sorted IDs
using seed 412. Codex rated the displayed span against the schema, using the document
to resolve references while requiring the span to supply the asserted relation. The review found
3 supported, 16 unsupported and one uncertain citation. The 95% Wilson interval for
determinate judgments is 5.5–37.6%. This small after-the-fact audit uses one AI reviewer
and may contain correlated judgments. It leaves the original proposal scores intact.
[Ratings and reasons](../evidence/quote_support_review.csv) ·
[Spot-check calculation](../evidence/tables/test_quote_support_spot_check.csv)

Among matching raw quotes, 1,733 were located in another sentence and 176 matched only
across sentence boundaries. The raw source counts include repeated triple sources. Proposal
item counts use the single displayed quote; the graph rule retains a merged edge if any
source citation passes. In the proposal items, both reviews of the overlap identify one
document-supported claim with an invalid citation. The primary review has four such claims
overall, and 259 items with a matching quote and an incorrect full-document claim label.
The C+S+P sample includes 65 such items despite all 100 displayed quotes matching.
[Raw citation counts](../evidence/tables/raw_quote_existence.csv) ·
[Proposal counts and review scopes](../evidence/tables/proposal_provenance.csv)

- **Supported claim, invalid citation.** Both saved reviews support the Berlin-Hohenschönhausen
  Memorial’s membership in the Platform of European Memory and Conscience (item
  `f5a7a2dba099bd97`, document 355). The extractor replaced the source sentence’s pronoun
  with the memorial’s name. The changed wording fails normalized substring matching.
  [Item evidence](../evidence/tables/proposal_quote_items.csv)
- **Existing quote, unsupported relation.** The quote for `09fcf106975ce3ad` (document 38)
  concerns a song Nick Kamen recorded. Both saved reviews explain that France appears in
  its chart history and the text supplies no French birthplace for the singer. A matching
  citation therefore passes P while the birthplace claim remains unsupported.
  [Item evidence](../evidence/tables/proposal_quote_items.csv)

## Response quality and recovery

Of **500 saved TEST document records**, **144/500 (28.8%)** failed normal parsing and
needed prefix recovery or remained unparseable. The cache contains one final record per
document. It cannot establish how many intermediate request retries failed.
[Per-response audit](../evidence/tables/response_audit.csv) ·
[Outcome counts](../evidence/tables/response_quality.csv)

| Final response status | Count | Reached 6,144-token cap | Parsed triple sources | Excess sources with repeated triple identity |
|---|---:|---:|---:|---:|
| Valid | 356/500 (71.2%) | 0 | 3,092 | 95 |
| Recovered malformed/truncated prefix | 89/500 (17.8%) | 89 | 6,695 | 4,059 |
| Unrecoverable | 55/500 (11.0%) | 55 | 0 | 0 |
| Request failure recorded | 0/500 (0%) | 0 | 0 | 0 |

All recovered responses closed the entity array and left the triple array open.
The parser retained complete decodable triples. There was discarded text after the last
complete item in 84 recovered responses (11,366 characters after trimming outer whitespace).
The other five recoveries ended at an item boundary. All 55 unrecoverable responses
left the entity array unclosed and contributed no graph content. Together, their discarded
responses contained 1,539,911 characters. No complete malformed items were counted as
discarded by the parser, including the prefix prefilter. The logs have token counts
without finish reasons. Reaching the cap coincides with every parse defect in this cache.
A higher-cap counterfactual and the number of missing or never-generated triples are unknown.
[Response audit and overlapping signals](../evidence/tables/response_audit.csv)

Recovered responses account for 68.4% of parsed triple sources. Of the 6,695 recovered
sources, 4,059 (60.6%) repeat an earlier directed triple identity within the same
document, and 3,951 repeat its citation too. The corresponding counts for valid responses
are 95/3,092 (3.1%) and 20/3,092. All 445 usable responses yielded at least one triple.
As a separate completeness proxy, unique raw gold coverage was 187/7,563 (2.47%) in
valid documents, 58/2,115 (2.74%) in recovered documents, and 0/1,312 in unrecoverable
documents. These are different populations with incomplete gold. The raw coverage and
source yield do not measure how much of each intended response was recovered.
[Full-cache stratification](../evidence/tables/automatic_recovery_sensitivity.csv) ·
[Response quality counts](../evidence/tables/response_quality.csv)

### Primary TEST sensitivity excluding recovered outputs

The table uses the primary 200-document TEST sample with the frozen scoring and repair
rules. Each cell pairs automatic precision with raw-source retention. The exclusion
keeps the 26 unrecoverable documents as empty outputs. As they contribute no sources
or edges, its precision and retention equal the valid-only subset’s. Benchmark recall
uses the larger gold denominator in the exclusion subset.
[Subset denominators and recall](../evidence/tables/automatic_recovery_sensitivity.csv)

| Configuration | All 200 | Valid only (138) | Recovered only (36) | Excluding recovered (164) |
|---|---:|---:|---:|---:|
| raw | 4.0% / 100% | 6.3% / 100% | 1.9% / 100% | 6.3% / 100% |
| C | 3.6% / 100% | 5.8% / 100% | 1.4% / 100% | 5.8% / 100% |
| C+S | 13.5% / 25.5% | 16.2% / 31.1% | 8.0% / 23.1% | 16.2% / 31.1% |
| P, quote rule alone | 4.4% / 81.0% | 7.4% / 79.0% | 1.8% / 81.8% | 7.4% / 79.0% |
| C+S+P, quote rule | 15.0% / 20.6% | 19.7% / 25.2% | 6.5% / 18.7% | 19.7% / 25.2% |

In the separate proposal review, C+S+P yielded 25/67 (37.3%) on valid-output labels at
19/59 (32.2%) raw-sample retention. For recovered outputs it yielded 10/33 (30.3%) at
4/41 (9.8%) retention. Excluding recovered outputs leaves the valid-output subset of
the proposal sample. These subgroup differences are descriptive. Output length, document
composition, and duplicates may affect them. Recovery makes complete triples usable
while leaving the generation failure and downstream quality differences visible.
[Saved-label sensitivity](../evidence/tables/review_label_recovery_sensitivity.csv)

## Judge selection · separate development evidence

Keep the judge disabled and retain the DEV-selected C+S configuration. The historical
200-document DEV summaries say C+S retained 22.07% of raw sources at 12.00% automatic
precision, the quote rule retained 16.84% at 11.33%, and the corrected-context judge
retained 0.096% at 42.00%. The judge reportedly removed 98.80% of gold-matched raw
sources. The request-level artifacts for that comparison are unavailable.
[Historical development counts](#historical-development-counts)

The five-document DEV smoke experiments are exploratory. Offline replay from saved responses
and verdicts reproduced every archived per-document count. The manifests agree on extraction,
recovery inputs and judge settings across prompt revisions. All conditions share 214 parsed
raw sources, including complete triples recovered from two documents. The raw, C and P-only
rows are additional baselines scored offline on those five documents. The DEV table includes
leave-one-document-out ranges to show dependence on individual documents. Technical-error
counts are shared across the document and quote decisions for an issue on the same response.
[Replayed DEV comparison](../evidence/tables/dev_judge_tradeoff.csv)

| Prompt revision | Configuration | Automatic precision | Raw-source retention | Technical errors / unresolved edges |
|---|---|---:|---:|---:|
| All three | raw | 3/51 (5.9%) | 214/214 (100%) | 0 / 0 |
| All three | C | 2/49 (4.1%) | 214/214 (100%) | 0 / 0 |
| All three | P, quote rule alone | 1/35 (2.9%) | 129/214 (60.3%) | 0 / 0 |
| All three | C+S | 2/13 (15.4%) | 33/214 (15.4%) | 0 / 0 |
| All three | C+S+P, quote rule | 0/8 (0%) | 18/214 (8.4%) | 0 / 0 |
| Initial and semantic | Document judge | 2/13 (15.4%) | 33/214 (15.4%) | 0 / 0 |
| Initial and semantic | Quote judge | 0/8 (0%) | 18/214 (8.4%) | 0 / 0 |
| Exact | Document judge | 0/2 (0%) | 12/214 (5.6%) | 3 / 3 |
| Exact | Quote judge | 0/2 (0%) | 12/214 (5.6%) | 3 / 3 |

![Automatic precision and raw-source retention on the five DEV smoke documents](../evidence/dev_judge_tradeoff.svg)

The point frontier contains raw and C+S, with the initial and semantic document judges tied with C+S.
The document judges did no filtering in those revisions and accepted the incorrect
Salt Lake City birthplace claim. The exact revision rejected a directly implied
school-in-Cuba relationship and had unresolved judgment errors. The initial and semantic
quote judges tied the quote-rule gate and lost both gold-matched edges. The historical
case review also describes paraphrased evidence that failed the quote gate. C+S removed
1/13 gold-matched raw sources. The three quote judges and the exact document judge
removed 13/13. The saved human review sheets are blank. Estimating false-acceptance and
false-rejection rates on genuine support judgments still requires reviewing both accepted
and rejected claims.
[Replayed decisions and matched-gold removals](../evidence/tables/dev_judge_tradeoff.csv) ·
[Source-level judgments](../results/dev_judge_smoke_v3/claims.csv)

### DEV evidence judgments on the fixed C+S sources

| Prompt revision | Quotes exist and pass the rule | Judge says quote supports the relation among existing, determinate quotes | Judge says full document supports the claim among determinate decisions |
|---|---:|---:|---:|
| Initial | 18/33 (54.5%) | 18/18 (100%) | 33/33 (100%) |
| Exact | 18/33 (54.5%) | 12/15 (80.0%) | 12/30 (40.0%) |
| Semantic | 18/33 (54.5%) | 18/18 (100%) | 33/33 (100%) |

The exact revision had three technical errors, all on existing quotes. These are judge
verdict rates, and repeated claims may share a cached response. The semantic revision also
returned “quote supports” for all 15 nonexistent quotes, which the deterministic gate
rejected. For example, cached claim `2:5` inferred Jeff Healey’s birthplace from an
existing quote about where album tracks were recorded. The quote policy accepted it.
[DEV provenance counts](../evidence/tables/dev_judge_provenance.csv) · [Evidence manifest](../evidence/reproduction_guide.md)

Any new judge selection belongs on DEV. Hold the saved extraction and recovery fixed,
check both dimensions of provenance on a blinded sample of accepted and rejected claims,
and compare precision paired with retention, false accepts, false rejects, and unresolved
or failed requests. Existing TEST artifacts remain the record of the frozen run.
[Reproduction commands](../evidence/reproduction_guide.md)

The subsequent protocol comparison supports retaining C+S. On three fresh DEV documents, the separate document judge tied C+S at 14.3% gold-matched precision and 6.5% raw-source retention. The separate quote judge reached 0% precision at 5.6% retention. The local model still accepted provisionally unsupported claims. [Fresh DEV scores](../evidence/dev_protocol/fresh/scores.json)

On a later four-document DEV validation batch, frozen grounded consensus rejection removed two provisionally unsupported edges and retained the one clearly supported edge. Provisional precision among determinate retained edges increased from 20.0% to 33.3%, while raw-source retention fell from 50.0% to 33.3%. Automatic precision was 0% for both policies because C+S had already removed the sole gold match. Two capped extractions were unusable. We report the consensus judge as a separate DEV result and retain the frozen TEST configuration. [Validation scores](../evidence/grounded_validation_scores.json) · [Frozen protocol](../evidence/grounded_validation_protocol.md)

## Historical development counts

The original five-seed DEV comparison reported the following aggregate values. Its request-level inputs are unavailable. The separate TRAIN pilot has a [saved metrics table](../results/pilot_metrics.csv).

| Configuration | Precision | Recall | F1 | Raw retention | Correct-removed share |
|---|---:|---:|---:|---:|---:|
| C+S | 0.1200 | 0.01249 | 0.02262 | 22.07% | 30.05% |
| C+S+P (quote rule only) | 0.1133 | 0.00882 | 0.01636 | 16.84% | 51.10% |
| C+S+P (corrected-context LLM judge) | 0.4200 | 0.000329 | undefined | 0.096% | 98.80% |
