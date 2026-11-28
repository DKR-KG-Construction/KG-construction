# Reproduction guide

Git previously excluded the manual summary, so the package now includes the [regenerated CSV](../results/proposal_manual_summary.csv), the original completed annotations and their sample key.

Read the [report](../docs/final_report.pdf) for the findings and the [detailed results](../docs/final_report.md) for item-level evidence and denominators. The archive contains the pinned inputs, scoring code, original TEST results and a manifest with SHA-256 checksums.

## Reproduce from the ZIP

Extract into a new directory and run from its root with Python 3.11+. Install dependencies
from `requirements.lock` if they are not already available. Ollama and model generation
are unnecessary. The archive manifest is `MANIFEST.json` and gives each file’s path,
size, SHA-256, source and role.

```powershell
python -m pip install -r requirements.lock
$env:PYTHONPATH = 'src'
python scripts/package_review_evidence.py verify
python scripts/review_evidence.py --inputs outputs/reviewer_inputs --out reproduced/tables
python scripts/review_dev_evidence.py --out reproduced/tables
python scripts/plot_review_tradeoff.py --tables reproduced/tables --out reproduced/plots
python scripts/package_review_evidence.py verify --reproduced reproduced
python scripts/reproduce_dev_protocol.py --out reproduced/dev_protocol
```

The audit asserts the recorded frozen config and raw fingerprint, checks raw parser counts
against preserved per-document results, and matches the proposal sample key’s edge counts
to archived TEST aggregates. Its bootstrap and cohort analyses work from the archived
counts. The scorer writes a new CSV to the specified review output directory, preserving
the original TEST results and source annotations. The DEV script verifies the shared
input hashes across manifests and replays the cached verdicts against saved per-document
counts. The plot command reads the regenerated tables. The final verification compares the
new outputs with the packaged deliverables, normalizing only line endings.

The last command replays the additional pilot and fresh DEV caches, checks the emitted decisions and counts, and regenerates their frontier figures and provisional scores. To repeat with Ollama, use the saved raw extractions and new output directories.

```powershell
python scripts/compare_judge_options.py --protocol separate --raw outputs/raw/dev_smoke.jsonl --n-docs 5 --out results/local_separate_pilot
python scripts/compare_judge_options.py --protocol paired --raw outputs/raw/dev_protocol_fresh.jsonl --n-docs 3 --out results/local_paired_fresh
python scripts/compare_judge_options.py --protocol separate --raw outputs/raw/dev_protocol_fresh.jsonl --n-docs 3 --out results/local_separate_fresh
```

[Fresh DEV comparison scores](dev_protocol/fresh/scores.json)

The same offline command verifies the later grounded judge protocol hashes, the validation labels and raw inputs recorded before judging, and the replayed acceptance and consensus decisions. [Validation scores](grounded_validation_scores.json) · [Frozen validation protocol](grounded_validation_protocol.md)

To run the legacy scorer directly inside the extracted copy:

```powershell
$env:PYTHONPATH = 'src'
python -m kgrepair score-proposal-annotation --sample-dir annotation/proposal_test --labels outputs/reviewer_inputs/annotator1_final_review.csv --labels2 outputs/reviewer_inputs/annotator2_rewiev.csv
```

The legacy command writes `results/proposal_manual_summary.csv`. Use a separate copy
if retaining checksum verification of the archive, since the legacy writer omits the
review provenance fields added by the audit. For fresh independent scoring, supply
the completed independent review files in place of the recovered sheets.

## Reproduce in Google Colab

Copy `review-package.zip` to `MyDrive/DKR_KG_Construction/`. Open [the reproduction notebook](../notebooks/00_colab_reproduce.ipynb) in Colab, select a CPU runtime and run all cells. It verifies the archive, recomputes automatic TEST metrics, scores the completed review sheets and verifies the derived figures and cached DEV comparisons. Results go into a new Drive folder. This path uses the archive as its code and data snapshot.

## Optional Colab workflow

In the checkout, use notebooks 01 and 02 for configuration setup and TRAIN/DEV selection, then 03 for resumable extraction and 04 for evaluation and annotation. The notebooks share the Google Drive directory `MyDrive/DKR_KG_Construction/`. For manual review, give annotators the [annotation instructions](../docs/annotation_guidelines.md).

## Build the report

The [editable LaTeX source](../docs/final_report.tex) uses the [bundled style file](../docs/neurips_2026.sty) from the [NeurIPS 2026 author kit](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip) in preprint mode. From the repository root, run:

```bash
cd docs
tectonic final_report.tex
```

## Evidence index

| Evidence | Contents |
|---|---|
| [Proposal summary](../results/proposal_manual_summary.csv) | Original scorer’s counts, raw-sample and graph-edge retention, uncertainty, correct removals and overlap agreement, with label provenance |
| [Review precision and retention](tables/review_label_tradeoff.csv) · [figure](review_label_tradeoff.svg) | Proposal TEST, saved labels and observed frontier |
| [Automatic precision and retention](tables/automatic_tradeoff.csv) · [figure](automatic_tradeoff.svg) | Frozen TEST primary sample, matched-gold estimates, cluster bootstrap and observed frontier |
| [Raw quote scan](tables/raw_quote_existence.csv) | Normalized match, position relative to claimed sentence, and frozen P-rule outcome at raw-source level |
| [Proposal citation and document support](tables/proposal_provenance.csv) · [per-item join](tables/proposal_quote_items.csv) | Displayed citation existence, document labels, and coverage of the independent quote-support field |
| [TEST quote-support spot check](tables/test_quote_support_spot_check.csv) · [rating reasons](quote_support_review.csv) | New Codex source review of 20 fixed proposal C+S+P items, with separate quote existence and saved document-support counts |
| [Response quality](tables/response_quality.csv) · [per-document audit](tables/response_audit.csv) | Final request and parser status, cap, recovery, discarded content and duplicates |
| [Automatic recovery sensitivity](tables/automatic_recovery_sensitivity.csv) · [review-label sensitivity](tables/review_label_recovery_sensitivity.csv) | Valid and recovered subsets, full samples, and exclusion analysis with separate denominators |
| [Exploratory DEV tradeoff](tables/dev_judge_tradeoff.csv) · [figure](dev_judge_tradeoff.svg) | Replayed judge options and offline baselines, marked by origin, with leave-one-document-out ranges |
| [Exploratory DEV provenance](tables/dev_judge_provenance.csv) | Quote existence, semantic verdict rates and unresolved error counts for the fixed C+S sources |

The bundled TEST data is from the project's pinned Re-DocRED snapshot, commit
`ccfb54f5ddf5836027c87badda10f6dfc56efaac`. The dataset is attributed to Tan et al.,
*Revisiting DocRED – Addressing the False Negative Problem in Relation Extraction*,
EMNLP 2022. The project records MIT repository licensing and CC BY-SA provenance
for Wikipedia-derived text. [Upstream dataset](https://github.com/tonytan48/Re-DocRED) ·
[Pinned data checksums](../scripts/CHECKSUMS.sha256)
