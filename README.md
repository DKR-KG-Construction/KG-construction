# LLM-Assisted Knowledge Graph Construction with a Precision Budget

This project measures how repair steps change the precision of an LLM-extracted knowledge
 graph and how much correct content they remove. It uses the official Re-DocRED splits,
 a pretrained local extractor, cached responses, and independent manual annotation.
 There is no model training or fine-tuning.

## Current status

The midway experiment has completed automatic TEST evaluation and two-person manual annotation.
The extractor is `qwen2.5:3b`. The DEV-selected configuration is **C+S**; the optional
`llama3.2:3b` provenance judge is disabled in the frozen experiment.

The main comparison is `raw`, `C`, `C+S`, and `C+S+P`; automatic evaluation also covers all
eight C/S/P combinations. Each document is extracted once, and its saved response is reused.

| Stage | Operation |
|---|---|
| raw | Parsed extractor output before repairs |
| C | Within-document alias merging using normalized names and unambiguous person-name containment |
| S | Structural and schema checks, including relation validity, endpoints, direction, and allowed type pairs |
| P | Quote-existence validation in the current experiment; optional LLM support validation is implemented |

**Protocol limitation:** the proposal describes P as checking both quotation existence and
support for the relation. The reported P ablation checks quote existence only. It must be
reported as `quote_only`, rather than full support validation. C+S was selected using DEV;
the manual TEST results below do not change that selection.

## Manual results

The primary annotator completed 375 distinct items, sampled as 100 accepted triples per main
stage from the combined five-seed, 200-document TEST runs. Cross-stage duplicate claims were
labelled once. The second annotator independently checked 75 items (20% overlap).

| Stage | Correct / determinate labels | Manual precision | 95% Wilson interval | Raw-sample retention | Correct raw facts removed |
|---|---:|---:|---:|---:|---:|
| raw | 4 / 98 | 4.1% | 1.6-10.0% | 100% | 0 / 4 |
| C | 13 / 97 | 13.4% | 8.0-21.6% | 100% | 0 / 4 |
| C+S | 23 / 100 | 23.0% | 15.8-32.2% | 25% | 1 / 4 |
| C+S+P (quote only) | 35 / 100 | 35.0% | 26.4-44.7% | 23% | 1 / 4 |

Five uncertain labels (two raw, three C) are excluded from precision denominators under the
frozen `annotation.uncertain: exclude` policy. Agreement is **73/75 (97.3%)**, with
**Cohen's kappa = 0.917**. Primary labels determine precision; secondary labels measure
agreement and are not automatically substituted or adjudicated.

Measured precision increases across the sampled stages while schema and provenance filtering
remove substantial content. Only four raw-sample facts were labelled correct, so the 25%
correct-removal estimate is based on one fact and is highly uncertain. Stage samples are not
fully paired; these point estimates alone do not establish a statistically significant
improvement between stages.

These values come from the local `results/proposal_manual_summary.csv`. Raw annotations and
generated results are Git-ignored; this table preserves the aggregate results in the repository.
The [midway report](docs/midway_check.md) contains earlier TRAIN/DEV evidence and experiment
context; its annotation-pending status describes the period before this scoring run.

## Automatic evaluation and limitations

- Official splits: 3,053 TRAIN, 500 DEV, and 500 TEST documents. A schema of 14 relations and
  six entity types is derived from TRAIN. Gold labels are never included in real-model prompts.
- TEST uses nested samples of 25, 50, 100, and 200 documents with five seeds: 0-4. This produces
  160 metric rows across eight configurations. Seed 0 at 200 documents is the configured
  primary automatic run; manual precision is the primary quality measure.
- All 500 TEST responses are cached: 356 parse normally, 89 recover complete prefixes, and
  55 remain unparseable. Failed responses contribute no extracted edges but remain in the
  document population. Partial recovery can omit facts and affects interpretation.
- Automatic matching uses exact normalized mention overlap against gold restricted to schema
  relations. Incomplete gold and heuristic entity matching limit automatic precision estimates.
  Automatic F1 uses unique-triple precision to penalize duplicate predictions.
- Raw-sample retention above measures whether sampled raw facts remain represented, counting
  merged facts as retained. The scoring CSV also reports aggregate graph-edge retention across
  seed runs; deduplication can reduce that measure even when no raw facts disappear.
- Samples overlap across seeds and items can share documents, so seed variation and item-level
  confidence intervals do not capture every source of uncertainty.
- Public Wikipedia-derived text may overlap with model pretraining. Model/runtime versions
  can also affect regenerated responses despite deterministic generation settings.

## Install

Use 64-bit CPython 3.11–3.14. The CLI and the [Colab notebooks](docs/colab.md) use
the same pipeline in `src/kgrepair/workflow.py`. `requirements.txt` pins all Python dependencies,
including test tools. The notebooks embed these pins and install them from PyPI when needed.
For tests, run `python -m pytest -q tests` with `src` on `PYTHONPATH`.

From the repository root in PowerShell:

```powershell
py -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
& $py -m kgrepair workflow --stage doctor
& $py -m kgrepair workflow --stage smoke
```

On Linux/macOS, create the environment with `python3 -m venv .venv`, activate it with
`source .venv/bin/activate`, set `export PYTHONPATH=src` and use `python` in the same commands.

The smoke run uses synthetic documents, a mock model and synthetic labels. To also check live
extraction, start the pinned Ollama service and run the following in the same environment:

```powershell
& $py -m kgrepair workflow --stage smoke --with-ollama --run-dir outputs/ollama-check
```

The live check sends three short synthetic documents through the configured extractor. Each check
writes fresh raw responses and parsing diagnostics under `outputs/ollama-check/smoke/ollama_smoke/`.
Look for `Ollama smoke passed` before the synthetic pipeline runs. The first check may need to
download the extractor. See [Colab smoke options](docs/colab.md#start-a-run) for the notebook equivalent.

Scoring completed labels,
evaluating fully cached predictions and replay also run on a CPU. For live extraction and semantic
judging, 16 GB of system RAM and about 10 GB of free disk space are practical starting points. An
NVIDIA GPU with 6–8 GB of VRAM or a Colab T4 is a practical starting point for the pinned 3B models.
An RTX 3050 with 4 GB may offload some layers to the CPU, especially with the 12,288-token extraction
context. The ten-document pilot gives a machine-specific runtime estimate. Run `ollama ps` during
inference to check GPU/CPU placement. [Ollama GPU support](https://docs.ollama.com/gpu) ·
[Ollama context length](https://docs.ollama.com/context-length) · [RTX 3050 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3050/)

For a new full run, start Ollama `0.13.5` at `127.0.0.1:11434` and ensure its executable is on
`PATH`. If necessary, unpack the Windows ZIP from the pinned release and run `ollama serve`.
`doctor` reports the running version, visible NVIDIA GPU and installed model digests. The first
stage that needs a model pulls it if absent and verifies its digest. The extractor is `qwen2.5:3b`.
Only semantic provenance uses `llama3.2:3b`. Colab installs the pinned Linux release automatically.
[Ollama 0.13.5 release assets](https://github.com/ollama/ollama/releases/expanded_assets/v0.13.5)

## Run each stage

Append the flags below to `& $py -m kgrepair workflow` in the PowerShell session above, or to
`python -m kgrepair workflow` after activating the Linux/macOS environment. Full runs are stored
under `outputs/workflow/full` and the smoke run under `outputs/workflow/smoke`.
Use `--run-dir outputs/my-run` on every command for a named run. The mode is appended to that path.
If a run was started with another source release, use that release to resume it or use a new run directory.

| Flags | Colab | Work and saved outputs |
|---|---|---|
| `--stage doctor` | 01 setup | Reports Python package versions, Ollama and visible GPU. |
| `--stage smoke` | 01–05 with `MODE = 'smoke'` | Checks the full flow on CPU and writes synthetic metrics and evidence. Add `--with-ollama` for a live extraction check. |
| `--stage setup` | 01 | Saves `settings.json` and `run_lock.json`. Use `--prompt`, `--train-docs` or `--relation-counts` to override the defaults. |
| `--stage data --split train` | 01–05 download on demand | Optional prefetch of a pinned Re-DocRED split into `data/`. Omit `--split` to prefetch all splits. |
| `--stage pilot` | 01 | Checks extraction on up to ten TRAIN documents and writes the pilot cache, raw baseline metrics and parsing diagnostics under `pilot/`. |
| `--stage train` | 02 | Compares 10, 12, 14, 16, 18 and 20 relation types. Saves `train/schema_comparison.csv`, the selected schema and the C/S/P profiles. |
| `--stage compare-prompts --relation-counts 12` | See [Colab prompt runs](docs/colab.md#compare-extractor-prompts-on-train) | Compares four raw extractors at one schema size on TRAIN and samples their citations for review. |
| `--stage tune` | Repository CLI | Compares schema sizes and six prompts on five paired TRAIN blocks and prepares two blinded raw citation audits. |
| `--stage extract --split dev` | 03 | Saves resumable raw baseline predictions under `raw/` and parsing diagnostics under `dev/`. |
| `--stage evaluate --split dev` | 04 | Compares eight default combinations and eight targeted repair variants on the same raw cache. Writes `dev/compare/comparison.csv` and opens a shared citation-support review sheet. |
| `--stage freeze` | 04 | After the DEV review, saves `test_selection.json` and hashes the selected config, schema, prompts, data and decision. |
| `--stage extract --split test` | 03 with `SPLIT = 'test'` after freeze | Saves raw responses to `raw/test.jsonl`. The local CLI can cache them as soon as the TRAIN schema is selected. |
| `--stage evaluate --split test` | 05 | Evaluates all eight combinations on nested TEST samples of 25, 50, 100 and 200 documents across five seeds. Reuses TEST raw outputs if present. Writes automatic metrics and the annotation sheets. |
| `--stage evaluate --split test --cached-only` | 05 with `CACHED_ONLY = True` | Evaluates using the frozen raw cache and any required judge cache on CPU. |
| `--stage score` | 05 final cell | Scores completed manual reviews on CPU and writes the manual evidence and plot. |
| `--stage replay --archive PATH` | 05 with `HISTORICAL_PACKAGE` | Replays an unpacked historical package or completed portable run on CPU and writes `historical_test/`. |

TRAIN relation frequencies and schema type-pair statistics come from all 3,053 documents. By
default, the extractor runs on the same first 25 TRAIN documents for each candidate (150 document
runs for six candidates). Use `--train-docs` at setup to change this count. The selected base
prompt stays fixed while its relation list changes. The candidates use the same gold scope and the
selection maximizes raw F1, with fewer relations breaking ties. The workflow uses a fixed model.

### Compare extractor prompts on TRAIN

`baseline` uses the original instructions. `compact` asks the model to shorten the response and omit
ambiguous claims. `context` asks the model to resolve a pronoun or shortened name using an adjacent
sentence and quote the single sentence that expresses the relation.
`evidence` starts with statements that support a relation and returns one or two sentence IDs per
triple. Python copies the corresponding sentences from the dataset.

With Ollama running, compare all four prompts at 12 relation types on the same first 25 TRAIN
documents with one command.

```powershell
& $py -m kgrepair workflow --stage compare-prompts --relation-counts 12 --run-dir outputs/prompt-comparison-12
```

This makes 100 extraction requests on a fresh run. Use the directory from a compatible earlier
three-prompt comparison with the same relation count and `--train-docs` to reuse its cache and
generate just the new variant. Use a new directory to change the number of documents or relations.

The shared files are saved under `outputs/prompt-comparison-12/full/`.

| File | Contents |
|---|---|
| `prompt_comparison.csv` | Raw prediction counts, precision, recall, F1, unique gold matches (`tp_unique`), quote presence, recoveries and responses at the token limit. |
| `citation_labels.csv` | Blinded sample of up to 15 raw claims per prompt. Mark `fact_correct` from the document and `quote_supports_relation` from the displayed evidence, using `yes`, `no` or `uncertain`. Identical sampled claims with identical evidence share a label. Keep `citation_key.json` private. |
| `citation_summary.csv` | Counts of correct facts and supporting quotes per prompt, plus an estimate of correct and supported raw triples per document. Repeat the command with completed labels to score the audit from the cache on CPU. |

Each prompt has its own run under `outputs/prompt-comparison-12/<prompt>/`. Use the selected prompt's
directory for later DEV extraction. Treat the TRAIN metrics and the small citation audit as pilot results.

### Tune schema size and prompts on five TRAIN blocks

Set `PYTHONPATH=src` and use the repository environment. The smoke run uses the mock backend.
Start the pinned Ollama server before the full run.

```powershell
python -m kgrepair workflow --stage tune --mode smoke --run-dir outputs/tuning
python -m kgrepair workflow --stage tune --run-dir outputs/tuning
```

In full mode, the command draws 25 TRAIN documents for each of seeds 0 through 4 without
overlap. It saves the document IDs in `full/tuning_plan.json` and uses the same documents
for every candidate in both phases. The original 25 pilot documents and the demonstration
sources are excluded from these blocks. The relation ranking uses the full pinned TRAIN split.

1. Compare 10, 12, 16, 20 and 30 relation types with the `baseline` prompt. The schema contains
   the top-ranked types by TRAIN frequency. The default prompt phase uses the size with the
   highest pooled raw F1 in the proposal's 10–20 range, breaking ties in favour of fewer types.
   The report also records the highest-scoring size across all five candidates.
2. Compare `baseline`, `compact`, `context`, `evidence`, `evidence_fewshot` and `evidence_grouped`
   at the chosen schema size. The few-shot prompt uses handwritten demonstration answers based
   on three TRAIN excerpts. The grouped prompt divides the active ranked relation list into two
   disjoint groups, sends the same document once per group, and combines the responses.

The full run starts with 625 document requests for schemas. The prompt phase reuses the
baseline for the chosen size and makes another 750 requests with an empty cache. To stop
after schemas and inspect the results, add `--tune-phase schemas`. To continue with the
automatic choice, use `--tune-phase prompts`. To try an explicit size, including 30, add
`--schema-size 30` to that prompt command. Each size has its own prompt report.

Under `outputs/tuning/full/`, the `schemas/` and `prompts/top_<size>/` report directories each
contain `by_seed.csv` with the five block results and `summary.csv` with pooled automatic metrics,
mean and standard deviation across blocks, parse outcomes and quote presence. Gold denominators
are shared across candidates. Types outside the active schema cannot contribute true positives.

Each phase writes `citation_labels.csv` after all of its candidates finish. It contains up to 15
random raw claims per candidate across the five blocks. Fill `fact_correct` and
`quote_supports_relation` with `yes`, `no` or `uncertain`. Keep `citation_key.json` private.
Repeat the same command to score the completed audit into `citation_summary.csv` or resume
unfinished extraction. Once extraction is cached, scoring runs on CPU.

The prompt report includes a `selection.json` with the best prompt by pooled raw F1 and a
candidate path relative to `outputs/tuning/full/`. Use that path, or another candidate of
the same size chosen after the audit, with `workflow --stage extract --split dev --run-dir`.
The candidates contain their own pinned workflow settings and DEV profiles.

### Start a new run with a chosen prompt and schema size

For a fresh default run, prepare an already chosen prompt and schema size with `--fixed-schema`.
The setup ranks relations and computes type-pair statistics on TRAIN, then saves the selected
schema and DEV profiles without making model requests. Start Ollama before the extraction command.

```powershell
& $py -m kgrepair workflow --stage setup --prompt context --relation-counts 12 --fixed-schema
& $py -m kgrepair workflow --stage extract --split dev
```

Both commands use `outputs/workflow/full` by default. If that directory already belongs to another
experiment, supply the same new `--run-dir` to both commands. The DEV responses are saved in
`raw/dev.jsonl` under the run directory.

### Cache TEST responses while reviewing DEV

Once the prompt and TRAIN schema are selected, the local CLI can generate the raw TEST cache while
you review DEV. Use the same `--run-dir` as for DEV whenever the run has a custom directory.

```powershell
& $py -m kgrepair workflow --stage extract --split test
```

Keep the TEST cache out of the DEV decisions. TEST evaluation still requires `--stage freeze` and
reuses the cache if the frozen extractor fingerprint matches. Repeat the extraction command to
resume interrupted generation. The local CLI can resume runs from `a90b6b6`, `9ad677c` and `d6c4399` with their
existing locks and caches.

### Evaluate repair profiles on DEV

On DEV, each targeted repair variant changes one stage and is compared with the same default
combination on the same documents. If a sample contains gold facts and the filter returns zero
edges, recall and F1 are zero and precision is undefined. See the [DEV profiles](docs/colab.md#dev-repair-options).

Example command for one DEV option:

```powershell
& $py -m kgrepair workflow --stage evaluate --split dev --dev-mode single --profile default --combination 'C+S'
```

On DEV, complete the `provenance/labels.csv` sheet under the comparison job before running
`--stage freeze`. On TEST, fill the sheets under `test/annotation/` and `test/provenance/` before
running `--stage score`. Keep the annotation keys private. Run new settings in a new directory.
TEST evaluation uses frozen settings. The historical study already used the official TEST split,
so use an unseen holdout for independent confirmation of new settings.

## Results and reproducibility

| Path relative to the run directory | Contents |
|---|---|
| `run_lock.json`, `settings.json`, `runtime/` | Source ID, pinned input data, model digests, prompts and run settings, and the observed runtime. |
| `raw/dev.jsonl`, `raw/test.jsonl`, `judge/cache.jsonl` | Cached model predictions and semantic judgments for resuming and replaying. |
| `test/results/auto_metrics.csv`, `auto_summary.csv`, `per_doc.csv` | Gold-based precision, recall and F1 and metrics relative to raw, including retention and removal of correct facts. |
| `test/results/run_metadata.json`, `rejections.jsonl`, `parsing_summary.csv`, `parsing_by_doc.csv` | Provenance mode, rejection reasons and malformed/recovered response diagnostics. |
| `test/results/proposal_manual_summary.csv`, `precision_retention.png` | Manual precision and retention with uncertainty intervals. |
| `test/annotation/`, `test/provenance/`, `test/evidence_manifest.json` | Blinded fact labels, citation-support audit and evidence file hashes. |

Archive the run directory with its dataset splits, profiles, freeze, raw and judge caches, labels
and manifest. Replaying cached predictions and the original labels is how to recover the reported
tables. Fresh model generations can vary across hardware and drivers and create a new annotation
sample. Across Python versions, aggregate statistics can differ in the last floating-point digit.
Extraction resumes from its raw cache. A TEST input mismatch stops evaluation.

For the original quote-only study, point `--archive` at the unpacked `KG-construction-final`
directory containing `config.yaml`, `docs/test_freeze.json`, `outputs/raw/test.jsonl` and
`annotation/proposal_test/`. Use a separate output directory:

```powershell
& $py -m kgrepair workflow --stage replay --archive 'output_external_run/KG-construction/KG-construction-final' --run-dir outputs/historical-replay
```

The original package is required for this command. A Git checkout alone contains the code and
historical settings. The original Git Bash commands (`bash run.sh data`, `extract-test`,
`evaluate-test`, `proposal-sample`) remain available for the legacy directory layout.

## Annotation and scoring

The completed local sample is under `annotation/proposal_test/`:

- `annotator1.csv`: all 375 primary items.
- `annotator2.csv`: the assigned 75-item independent overlap.
- `docs.txt`: source documents used for judging claims.
- `key.json`: private stage mapping used by scoring; keep it hidden from annotators.

Follow [the annotation guidelines](docs/annotation_guidelines.md). Judge claims against the full
source document, fill only `label` and `notes`, and preserve IDs and evidence columns. Labels
are `correct`, `incorrect`, or `uncertain`. An incorrect quote alone does not invalidate a fact
supported elsewhere in the document. Preserve original independent labels before discussing
any disagreements.

To rescore the completed files in Git Bash:

```bash
bash run.sh proposal-score
```

Or in PowerShell, from the repository root:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m kgrepair score-proposal-annotation
```

Scoring validates the frozen setup, assigned IDs, and complete labels. It writes
`results/proposal_manual_summary.csv`, including Wilson and bootstrap intervals, uncertainty
counts, retention, correct-fact removal, and overlap agreement. It does not require new LLM calls.

## Development commands

Use a separate experiment checkout for further development. Prompt/rule changes belong on TRAIN,
with DEV used for selection before a new TEST experiment. Existing TEST outcomes must not guide tuning.

| Command | Purpose |
|---|---|
| `bash run.sh pilot` | Build the TRAIN schema and extract a 10-document TRAIN smoke test |
| `bash run.sh train-baseline 200` | Extract and evaluate a larger TRAIN sample |
| `bash run.sh extract-dev` | Cache DEV extraction |
| `bash run.sh evaluate-dev` | Compare repairs on cached DEV outputs |
| `bash run.sh freeze-test` | Record inputs for a deliberately selected new experiment |

The historical DEV judge comparison informed disabling the judge. Changing judge generation
settings now invalidates its cache keys; historical cached judgments are not reused as results
from the revised settings. Optional judge-enabled development requires `llama3.2:3b` in Ollama.

## Repository layout

```text
config.yaml                    selected experiment settings
prompts/                       extractor and optional judge prompts
schema/schema.json             frozen TRAIN-derived schema
src/kgrepair/                  extraction, repairs, evaluation, annotation, statistics
scripts/                       pinned dataset download and checksums
tests/                         synthetic pipeline and HTTP backend checks
docs/test_freeze.json           existing TEST freeze manifest
docs/annotation_guidelines.md   shared annotation rules
docs/midway_check.md            historical preliminary evidence and run context
results/pilot_metrics.csv       tracked TRAIN pilot results
```

`data/Re-DocRED/`, `outputs/`, `annotation/`, and most `results/` files are ignored by Git.
Keep local backups of cached responses, annotation files, stage keys, and result tables if
sharing or archiving the study. A source-code clone alone does not include the completed labels.

## Citation and disclosure

Dataset: Tan et al., *Revisiting DocRED: Addressing the False Negative Problem in Relation
Extraction*, EMNLP 2022. See the [Re-DocRED repository](https://github.com/tonytan48/Re-DocRED).
The dataset repository uses the MIT License; its Wikipedia-derived text has CC BY-SA provenance.
Dataset files are not redistributed in this repository.

AI tools assisted with code and documentation. The project authors are responsible for
checking the implementation, annotation process, and results, and for disclosing tool use
according to course policy.
