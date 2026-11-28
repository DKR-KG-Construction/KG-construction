# Knowledge graph construction

Extract directed relations from Re-DocRED documents with a local Qwen model. The default pipeline merges entity aliases and removes edges that violate the relation schema (C+S). Each retained edge points back to the model response through its source IDs.

## Build a graph

From the project root in Git Bash, with Ollama running and the dependencies and dataset installed:

```bash
bash run.sh build
```

The command verifies the installed Ollama model digest and hashes the weights against `model.lock.json`. It processes DEV document 8 by default. Pass a document ID, for example `bash run.sh build 12`, to process another document. The terminal prints the retained relations. Each run writes a new directory under `outputs/graphs/` with the raw response and `graph.json`, including nodes, edges, rejection reasons and model identity. A valid extraction can produce an empty graph. Fresh model calls can vary even with the same weights and seed.

## Setup

Use Python 3.11 or newer, Git Bash or Bash, and local Ollama. On Windows:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.lock
bash run.sh data
ollama pull qwen2.5:3b
```

The data command downloads and verifies the pinned Re-DocRED files. On Linux or macOS use `.venv/bin/python` for installation. The build checks the full model digest after installation; a newer model published under the same tag requires the pinned model to be restored locally.

## Evaluation

Run `bash run.sh test` for the offline suite. The frozen primary TEST sample contains 200 documents. Raw extraction achieved **4.0% automatic precision at 100% raw-source retention**. C+S achieved **13.5% at 25.5% retention**, with recall of 1.7%. Adding quote matching raised precision to **15.0% at 20.6% retention**. A quote match establishes that the excerpt occurs in the document. Semantic support is measured separately. [Automatic results](evidence/tables/automatic_tradeoff.csv)

On the separate human-verified sample, C+S with quote matching achieved **35% reviewed precision at 23% raw-sample retention**. The primary labels originated in an AI-assisted review. Across the full extraction cache, 144 of 500 responses needed recovery or were unusable. [Reviewed results](results/proposal_manual_summary.csv) · [Response quality](evidence/tables/response_quality.csv)

The [technical report](docs/final_report.pdf) describes the measurements and optional judge experiments. The [reproduction guide](evidence/reproduction_guide.md) covers offline reproduction from archived inputs. Use the saved results for exact historical measurements.

To reproduce the published results in Google Colab, open the [CPU reproduction notebook](notebooks/00_colab_reproduce.ipynb) and follow its first cell.
