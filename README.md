# BetterNN

BetterNN trains an ensemble on scored molecules and uses 4096-bit Morgan and atom-pair fingerprints to rank a library. The implementation is based on `deep-ensemble-models`.

## Reproduce the paper

The [analysis guide](docs/paper-release.md) gives the CPU commands for the [BoltzDock](https://github.com/IFMlab/BoltzDock) data archive. Use the archive’s `paper-index.md` to locate the inputs for each figure and table.

## Train on a new library

With Python 3.12 and uv on Linux, run the ADRA2B example:

```sh
uv sync --frozen
uv run python scripts/run_betternn.py --data-dir data/sample --seeds 42 --budget 0.02 --gpus 0 --no-interactive
```

For CPU training use `--gpus cpu`. The example measures performance within a scored library. For a separate screening library, put the scored molecules in `data/target/library.csv` (columns `smiles,zincid,consensus_score`) and the molecules to rank in `candidates.csv` (`smiles,zincid`):

```sh
uv run python scripts/run_betternn.py --data-dir data/target --screen-file candidates.csv --seeds 42 --top-k 1000
```

The second command trains on the scored set and writes all predictions and the ranked shortlist to `results/`. Use `--help` for alternative column names, seeds and streaming options.

## Paper and contributions

[Artem Lennoi](https://github.com/ArtGeralt), [Kira Korelskaia](https://github.com/KiraCai), [Gregory Sinenka](https://github.com/hryhory-sinenka) and [Marco Cecchini](https://github.com/mcecchini75). [A virtual screening pipeline for ultra-large library ranking based on Boltz-2 scoring](https://doi.org/10.64898/2026.12.18.775133). *bioRxiv* (2026), preprint.

Artem Lennoi and Kira Korelskaia contributed equally. Lennoi developed BoltzDock by combining Uni-Dock with Boltz-2. Korelskaia built and trained the BetterNN surrogate. Gregory Sinenka and Marco Cecchini jointly designed and directed the study, wrote the paper and are the corresponding authors. All four authors analyzed the data.
