# Reproducing the BoltzDock analyses

The data archive contains the figure and table index (`paper-index.md`). [Model settings](paper-settings.json) gives the training parameters.

## Run the analyses

Use Python 3.12. Run the following commands from the BetterNN directory. Set `DATA` to the absolute path of the unpacked data archive and `OUT` to a new path outside it.

```sh
DATA=/path/to/BoltzDock-Data
OUT=/path/to/analysis-output
python3.12 -m venv .paper-env
.paper-env/bin/python -m pip install -r requirements-paper.txt
.paper-env/bin/python -m unittest discover -s tests -v
.paper-env/bin/python scripts/analyze_paper.py "$DATA" "$OUT"
.paper-env/bin/python scripts/analyze_100k.py "$DATA" "${OUT}-100k"
```

Prediction arrays in `<target>.npz` use the key `b{budget}_s{seed}`, where budget is a fraction. The first analysis reads the archived scores, training records and predictions on CPU. The largest tables contain approximately ten million rows. Add `--summaries-only` to the first analysis for a shorter run covering the budget scans, Figure 10, experimental panel and probe. The second analysis computes the 100K comparisons from the individual score files. The 100K results are in `sources_100k/metrics/`. The matching 1M panel is in `results/figure2b.csv`.

## Scores and training sets

- **Component scores.** For each target and library, orient the docking score by reversing its sign. Scale each component to [0, 1] using that collection’s minimum and maximum. The BoltzDock consensus is the mean of the scaled docking score and the scaled Boltz-2 affinity probability.
- **Training labels.** Read the score exports in `scoring/` directly. The six 1M benchmarks use `score_consensus_0p5_0p5`. AmpC and CNR1 10M use `consensus_score` from the combined files. The CNR1 10M input preserves the selected rows in source order at float32 precision. Row indices start at zero after the header. Each occurrence of a repeated identifier retains its own source row.
- **Acquisition.** The retrospective runs used MiniBatchKMeans strata with active compounds eligible for selection. The size scans retained the active compounds and sampled the background without replacement (RandomState 0). Clustering used up to 200 clusters and 100,000 rows, seed 42, batch size 8,192, one initialization and 100 iterations.
- **Uniform draws.** The Table S6 controls sample background rows after ID filtering. The billion-scale training draws use the pool before final ID deduplication, excluding positives. For each repeat r from 0 to 9, the script reconstructs a draw without replacement using RandomState(1000 + r) and sorts the positions. Both training labels use this rule.

## Evaluation

- **Budget.** For each training size, calculate the mean binder ROC-AUC minus one sample standard deviation over seeds 100–109. Select the smallest acquired count at which this value reaches the specified fraction of the oracle ROC-AUC and stays above or at that threshold at every larger tested size. Divide the stated library size by this count. Table 5 uses 0.98; sensitivity analyses use 0.90 and 0.95.
- **Enrichment.** Figure 6 uses a separate enrichment experiment at the budgets selected by the budget scan. Rescoring reorders the selected prefix. Figure 9 uses 499 and 998 training examples. Figures 7 and 9 use the first occurrence of each AmpC identifier at the corresponding analysis stage. The enrichment runs use population SD; the uniform controls and full-library summaries use sample SD.
- **AmpC screen.** Figure 10 compares per-draw recovery counts for models trained on BoltzDock and UniDock labels. `single_screen/predictions/` contains the separate compound-level ranking computed from the five saved networks of the 10M full-pool ensemble.
- **Experimental panel.** The membership table lists all 1,521 compounds. The analysis uses 1,425 with eligible assay results, a consensus score and a reference prediction, excluding training-pool members. `in_training_pool` records pool membership, independently of selection in individual draws. Apply each potency threshold to the fixed analysis panel, use the negative DOCK score for the baseline, and average replicate metrics. At tighter potency cutoffs, the comparison group includes weaker inhibitors.
- **Probe.** The top 0.01% by oracle score define pseudo-positives. The nominal 0.1% acquisition gave 999 training examples after flooring. The probe ROC-AUC covers the scored pool. The analysis takes the median across seeds and fits log10 of training budget against this median across the six calibration targets. AmpC is held out by target.
