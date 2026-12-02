# LLM-assisted knowledge graph construction

We extract a directed, typed graph from each Re-DocRED document with a fixed local
model and measure what graph repair improves and what it removes. The baseline
is the parsed, unfiltered graph (`raw`). Each ablation uses the same model
responses. C merges aliases and duplicate edges. S validates the structure and
TRAIN-derived type pairs. P checks quoted text. The frozen TEST ablations use
`quote_only`. We measure semantic support separately with human labels.

## Reproduce the main result from a fresh clone

From the repository root, using 64-bit CPython **3.11–3.14**:

```console
python reproduce.py
```

This command creates `.venv-reproduce`, installs the exact versions in
[`requirements.txt`](requirements.txt) and verifies and restores the
[final experiment bundle](data/evidence/README.md). It recalculates the
frozen `evidence_fewshot / s_relaxed` TEST evaluation on CPU from saved
model responses and the original human labels. The command needs no
Ollama server, GPU, API key, Drive or notebook files. Internet access is
needed for the initial dependency installation.
If the pinned dependencies are already installed, run
`python reproduce.py --no-install` to replay offline.

The bundle restores the TRAIN and DEV selection studies to the same paths
used by the CLI. The replay verifies all eight TEST combinations at four
sample sizes and five seeds, the manual precision–retention frontier,
the citation-support audit, parsing quality and the paired manual comparisons.

| What to inspect | Directory or report |
|---|---|
| TRAIN schema sizes 10, 12, 16, 20 and 30 | `outputs/tuning/full/schemas/` |
| Six TRAIN prompts at the selected size | `outputs/tuning/full/prompts/top_10/` |
| Final DEV profiles, selection and DEV audit | `outputs/tuning/full/candidates/top_10/evidence_fewshot/full/dev/` |
| Frozen TEST metrics and annotations | `outputs/tuning/full/candidates/top_10/evidence_fewshot/full/test/` |
| Published tables, frontier and interpretation | [Results index](results/README.md) and [manual summary](results/proposal_manual_summary.csv) |

## System requirements

| Task | Requirements |
|---|---|
| Recompute published TEST results | 64-bit CPython 3.11–3.14 with `venv` and `pip`, CPU, about 1 GB of free disk space for the environment and outputs. No GPU or model server. |
| Rule-based evaluation or scoring of your own cached run | Same Python environment, the checked dataset split, cached responses and corresponding settings. Scoring also needs the original completed annotation sheets. |
| New extraction and optional semantic judging | Ollama **0.13.5** listening on `http://127.0.0.1:11434`. The workflow verifies `qwen2.5:3b` and, for the judge, `llama3.2:3b` against their pinned digests. Allow roughly 16 GB of RAM and 10 GB of free disk for models and experiment files. These are practical starting points. |

A GPU is optional for inference. An NVIDIA GPU with 6–8 GB VRAM is a
practical starting point for the 3B model. A 4 GB RTX 3050 can offload
layers to CPU, especially with the 12,288-token context. Use the ten-document
pilot on the target machine to estimate wall time. Check actual device
placement with `ollama ps`. Use the versioned
[Ollama release](https://github.com/ollama/ollama/releases/tag/v0.13.5)
and launch `ollama serve` in a separate terminal for live work.

## Project layout

```text
data/
  Re-DocRED/                 # checked TRAIN, DEV and TEST documents, shared across runs
  runs/<experiment>/<mode>/ # response caches, parsed triples and judge caches
    raw/
      dev.jsonl             # original model responses and request metadata
      dev.triples.jsonl     # directly readable entities, triples and quotes
      test.jsonl
      test.triples.jsonl
      train/                # per-candidate TRAIN caches
    judge/
  evidence/                 # versioned final experiment bundle and SHA-256
outputs/<experiment>/<mode>/
  settings.json             # prompt, sampling and experiment settings
  run_lock.json             # code/data/environment identifiers
  train/                    # schema comparisons and generated profiles
  dev/                      # repair comparisons, diagnostics and citation audit
  test/                     # test metrics, annotation sheets, plots, manifest
results/                    # small published results tracked in Git
src/kgrepair/               # workflow and model, graph, evaluation modules
prompts/extraction/         # extraction templates and Few-shot examples
prompts/judge/              # judge instructions and claim message template
```

Only `results/` and the compact evidence bundle are committed as experiment
artifacts. Generated raw files and corpora are ignored. Use the same
`--run-dir outputs/<experiment>` for all stages of a run. The mode is appended
automatically. Paths outside an `outputs/` tree use a local `data/<mode>/`
directory next to the mode directory. Archived frozen version-1 runs remain
readable via `replay --archive`.

## Run a new experiment

Set up the Python environment once. Commands here use PowerShell.

```powershell
py -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
& $py -m kgrepair workflow --stage doctor
& $py -m kgrepair workflow --stage smoke
```

On Linux/macOS, use `python3 -m venv .venv`, `source .venv/bin/activate`,
`export PYTHONPATH=src` and replace `& $py` with `python`.
The basic smoke test uses synthetic inputs and a mock backend.
After launching Ollama, add `--with-ollama` to check real extraction on
three short documents. A ten-document pilot for a real run uses
`--stage setup` followed by `--stage pilot` with the same run directory.

### Choose the schema and prompt on TRAIN

The source templates are in [prompts/extraction/](prompts/extraction/).
`compact.txt` and `context.txt` extend the baseline with `{{BASELINE}}`.
The Few-shot and grouped templates extend `evidence.txt` with
`{{EVIDENCE}}`. Few-shot also inserts examples from `fewshot_examples.json`
that use relations in the candidate schema. `{{RELATIONS}}` and
`{{ENTITY_TYPES}}` are filled before sending a request. The grouped candidate
makes two requests on the same document, each with a different relation list.
The [judge templates](prompts/judge/) define the system instructions and
the claim message. Each generated run snapshots the resolved templates
alongside its configuration. Use a new run directory after editing the sources.

```powershell
$tune = 'outputs/new-study'
& $py -m kgrepair workflow --stage tune --tune-phase schemas --run-dir $tune
& $py -m kgrepair workflow --stage tune --tune-phase prompts --schema-size 10 --run-dir $tune
```

The first stage compares 10, 12, 16, 20 and 30 relation types with the same
baseline prompt. The second stage compares six prompts on the same five
disjoint blocks of 25 TRAIN documents. It can use the size selected by the
first stage by omitting `--schema-size`. Results are in
`full/schemas/` and `full/prompts/top_<size>/`. The prompt selection JSON
gives the candidate directory for the remaining commands.
The lightweight alternative is `--stage setup` followed by `--stage train`.

### Extract DEV, select a profile and freeze

```powershell
$run = "$tune/full/candidates/top_10/evidence_fewshot"
& $py -m kgrepair workflow --stage extract --split dev --run-dir $run
& $py -m kgrepair workflow --stage evaluate --split dev --run-dir $run
& $py -m kgrepair workflow --stage evaluate --split dev --dev-mode single --profile s_relaxed --combination 'C+S' --run-dir $run
```

The first DEV evaluation compares 16 variants, including the semantic judge.
The single-profile run evaluates the chosen `C+S` variant without the judge.
Inspect `full/dev/compare/comparison.csv` before selecting a profile.
Complete `full/dev/single_s_relaxed_C_S/provenance/labels.csv` before freezing.

```powershell
& $py -m kgrepair workflow --stage freeze --run-dir $run
& $py -m kgrepair workflow --stage extract --split test --run-dir $run
& $py -m kgrepair workflow --stage evaluate --split test --cached-only --run-dir $run
```

Complete the independent [fact and evidence review sheets](docs/annotation_guidelines.md)
under `full/test/`, then run:

```powershell
& $py -m kgrepair workflow --stage score --run-dir $run
```

## Reproducibility controls

- The corpus is pinned and checked by [SHA-256](scripts/CHECKSUMS.sha256).
  Full runs download missing split files on demand. After setup,
  `--stage data` can prefetch all three.
- TRAIN determines relation frequency and type-pair statistics. DEV
  selects repair settings. The actual extractor sees document text,
  schema descriptions and any TRAIN demonstrations. It does not receive
  the target document's gold labels.
- Save the prompt, schema, runtime information, raw caches, frozen
  decision, labels and `test/evidence_manifest.json` together.
  Keep the annotation key hidden while annotators work. For a live run
  that uses the judge, archive its cache as well.
- Fix the code version and use a new run directory when changing an
  experiment. A TEST fingerprint mismatch stops evaluation.
  New inference can differ between machines even with the same seeds.
  Cached replay is the method for recovering the published tables.
- The final experiment was evaluated on a previously used TEST split.
  A fresh holdout is needed to independently confirm the newer choices.

See the [results and limitations](results/README.md) for the comparison with
the raw baseline, the precision–retention frontier and the analysis of
recovered responses.

## Earlier evaluation

The earlier TEST evaluation used a different extraction and sampling protocol.
Its report, code and evidence are available together at the original commit.
[Earlier evaluation at `99bb84f`](https://github.com/DKR-KG-Construction/KG-construction/tree/99bb84f7a1b96192168dea2c0ba2b706b660d533)
