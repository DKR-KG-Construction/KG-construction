# Annotation guidelines

The workflow writes both audits after DEV or frozen TEST evaluation. Keep
the original `item_id`, headers and evidence unchanged. Fill the designated
label fields and use `notes` for a short explanation of ambiguous or
incorrect claims.

## Fact annotation

Under `test/annotation/`, annotator 1 fills `annotator1.csv` and annotator 2
independently fills the assigned overlap in `annotator2.csv`. The two
annotators use the same `docs.txt`. They do not need the gold labels or the
private `key.json`. Read the full document and check both entities, the
definition of the relation and its direction.

| Label | Meaning |
|---|---|
| `correct` | The document states or directly implies the exact directed relation. |
| `incorrect` | The fact is unsupported by the document or has the wrong entity, type, relation or direction. |
| `uncertain` | The claim remains ambiguous after reading the whole document. |

Use the document as evidence. A correct fact can have an irrelevant citation.
Precision uses the first annotator's correct labels divided by decided
items. The second annotator measures agreement on the overlap. In the
frozen protocol, uncertain labels are reported and excluded from precision.

## Citation audit

In `provenance/labels.csv`, set both `fact_correct` and
`quote_supports_relation` to `yes`, `no` or `uncertain`.
The first label answers whether the full document supports the fact.
The second answers whether the displayed quote establishes that exact
relation between those endpoints. Mentioning both endpoints is insufficient.
For example, a person's birthplace does not establish citizenship. Use
`yes` for the fact and `no` for the quote if the fact is established
elsewhere in the document.

The scoring code computes `quote_exists` independently. Keep the private
`predictions.json` with the original audit, hidden during review. Once the
TEST sheets are complete, run `workflow --stage score` in the same run
directory. This writes the manual summary, frontier figure and support
metrics. [Run and replay commands](../README.md).
