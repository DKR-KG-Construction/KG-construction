# Colab Experiment Workflow

Download the five `.ipynb` files from the same release and open them in Colab in order. Each notebook has the exact package versions from `requirements.txt` embedded in its setup cell. The setup checks the current runtime and installs the pinned packages from PyPI when needed, including in a fresh runtime. Running the notebooks requires neither a Git checkout nor an uploaded `requirements.txt`.

Mount your own Google Drive in each notebook. Notebook 01 writes the shared Python module from its `%%writefile` cell, verifies the checksum and saves a release-specific copy under `MyDrive/DKR_KG_Construction/shared/`. Notebooks 02–05 import that copy and use the saved run settings and artifacts from earlier stages. Full mode also downloads the pinned dataset and models on demand.

## Start a run

Set the mode in notebook 01. It saves the prompt, model settings, relation counts, repair profiles, thresholds and seeds to Drive. Later notebooks use the run selected by notebook 01.

- `smoke` runs on CPU with synthetic data and a mock model. TEST uses synthetic labels to check the scoring workflow.
- `full` uses Re-DocRED and Ollama. Use a T4 for extraction and semantic judge calls. Complete the manual review sheets to finish scoring.

The default run name is `colab_workflow_v7`. Use a new run name when changing the experiment. To resume an existing run, use the notebooks from its original release, rerun the setup cells of notebook 01 with the original settings, then reopen the interrupted notebook. All run inputs and outputs, including raw and judge caches, are under `MyDrive/DKR_KG_Construction/experiments/<RUN_NAME>/<MODE>/`.

For a first check, use the default CPU runtime, leave `MODE = 'smoke'` in notebook 01 and run all cells in notebooks 01–05. A completed smoke run contains `dev/compare/comparison.csv`, `test/results/auto_metrics.csv`, `test/results/proposal_manual_summary.csv` and `test/evidence_manifest.json`.

Set `SMOKE_WITH_OLLAMA = True` in notebook 01 to also check live extraction on three short synthetic documents. The notebook starts the pinned Ollama service and downloads the extractor if needed. The live responses and diagnostics are saved under `ollama_smoke/` inside the run. The 01–05 smoke metrics still come from the mock backend.

| Notebook | Purpose |
|---|---|
| [01 Setup and TRAIN pilot](../notebooks/01_colab_experiment_setup.ipynb) | Activates the run, saves its settings and checks extraction on ten TRAIN documents. |
| [02 TRAIN schema selection](../notebooks/02_colab_experiment_runner.ipynb) | Compares 10, 12, 14, 16, 18 and 20 relations on the same first 25 TRAIN documents by default. Uses the complete TRAIN split for relation frequencies and schema statistics. |
| [03 Raw baseline extraction](../notebooks/03_colab_extract.ipynb) | Extracts DEV by default. Set `SPLIT = 'test'` after notebook 04 freezes the run if you want a separate TEST extraction. |
| [04 DEV comparison and TEST freeze](../notebooks/04_colab_evaluate_annotate.ipynb) | Runs the whole comparison plan or one profile and combination. Saves evidence and freezes the decision. |
| [05 Frozen TEST evaluation](../notebooks/05_colab_test.ipynb) | Reuses the frozen raw cache or extracts it if missing, evaluates all eight combinations and scores manual labels. Set `CACHED_ONLY = True` for CPU evaluation with complete raw and judge caches. |

## Compare extractor prompts on TRAIN

In notebook 01, set `MODE = 'full'`, `TRAIN_RELATION_COUNTS = [12]` and `TRAIN_DOCS = 25`. Choose
`baseline`, `compact` or `context` in `PROMPT_VARIANT` and set a separate `RUN_NAME` for each one.
Run notebook 01 through **Save and activate the run**, then run notebook 02. Each prompt uses the
same first 25 TRAIN documents and the same 12 relation types. Compare the saved `train/schema_comparison.csv`
files for precision, recall, F1, unique gold matches, recovered responses and responses at the token limit.
Activate the winning run from notebook 01 before continuing with notebook 03.

## DEV repair options

Keep `DEV_MODE = 'compare'` to evaluate 16 entries: the eight base combinations and eight targeted variants. Compare each variant with the corresponding default combination on the same documents and seeds. The rule variants run on CPU from the raw cache. Only `p_semantic` uses the judge. Set `DEV_MODE = 'single'` and choose `SINGLE_PROFILE` and `SINGLE_CONFIG` to evaluate one option. Changing the extractor prompt requires a new extraction run.

| Profile | Repair setting | Default DEV comparison |
|---|---|---|
| `default` | Exact normalized matches plus unambiguous person-name containment, TRAIN-derived type pairs, and quote existence | All eight combinations |
| `c_exact` | Disable person-name containment | `C+S` |
| `c_same_type` | Require the same predicted type when merging exact normalized matches. This tests ambiguous names across types. | `C+S` |
| `s_structure` | Check entities, relation IDs, known types and self-loops. Skip the TRAIN-derived pair check and its direction constraint. | `C+S` |
| `s_relaxed` | Allow type pairs seen at least twice in TRAIN, without a share threshold | `C+S` |
| `s_strict` | Require ten TRAIN occurrences per type pair. The default minimum is five. | `C+S` |
| `p_sentence` | Require the quote to match the indicated sentence | `C+S+P` |
| `p_endpoints` | Require the quote to mention both entities using their extracted names or aliases | `C+S+P` |
| `p_semantic` | Ask the semantic judge whether the quote supports the relation | `C+S+P` |

Use the review sheet path printed by notebook 04. In compare mode, `support_metrics.csv` scores quote existence, sentence matching, endpoint presence and the semantic judge against the same manual support labels and reports retention for each filter. Full runs require those labels before freezing. Keep the prediction key private. Once TEST is frozen, use a new run to evaluate different DEV choices. Notebook 05 reports the chosen repair profile and uses the frozen settings for its eight-way comparison. Apply any additional repair profile changes on TRAIN and evaluate them on DEV before TEST.

## Reproducibility and evidence

The run records the shared code hash, training settings, pinned dataset hashes, Ollama release and model digests, and actual runtime versions. Keep the selected settings and prompts, freeze, raw and judge caches, annotations, and `evidence_manifest.json` together. Use the original caches and labels to recover reported numbers exactly. New GPU generations may differ across hardware and drivers. Include the manual summary, the precision–retention plot and parsing diagnostics in the evidence package.

For CPU replay, use full mode and run the setup cells of notebook 01 through **Save and activate the run**. In notebook 05, set `HISTORICAL_PACKAGE` to the unpacked original `KG-construction-final` directory or a completed run directory. Keep the archive's settings, schema, data, caches and labels byte-for-byte. Replay writes to `historical_test`. New runs on the already studied official TEST split are follow-up results. Use an unseen holdout for independent confirmation.
