# Final experiment bundle

final_run.zip contains the complete TRAIN and DEV selection studies,
the frozen Evidence Few-shot / s_relaxed TEST inputs, and the original
manual annotation and citation sheets. The checksum is in final_run.sha256.

Run python reproduce.py from the repository root. It restores the corpus,
raw caches and experiment files under data/ and outputs/tuning/full/ using
the same layout as the CLI. It then recalculates the frozen TEST metrics
and checks them against the published tables. Existing input files with
different bytes cause an error rather than being overwritten.

The corpus is from [Re-DocRED at the pinned revision](https://github.com/tonytan48/Re-DocRED/tree/ccfb54f5ddf5836027c87badda10f6dfc56efaac).
See [Tan et al., EMNLP 2022](https://aclanthology.org/2022.emnlp-main.580/)
and the accompanying [repository license](LICENSE-Re-DocRED).
The documents derive from Wikipedia. Article titles and wording are
preserved in the data. Wikipedia text is available under
[CC BY-SA](https://en.wikipedia.org/wiki/Wikipedia:Copyrights).
