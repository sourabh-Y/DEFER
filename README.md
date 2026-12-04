# DEFER: A Framework for Uncertainty-Based Selective Hallucination Detection

Code and results for the paper **"DEFER: A Framework for Uncertainty-Based Selective Hallucination Detection"**.

DEFER treats hallucination detection as selective classification. A frozen Transformer encoder maps each source–response pair to a feature vector, an uncertainty-aware decision stage produces one or more predictive distributions, and an uncertainty score decides whether the prediction is returned or the input is deferred for further verification.

Five decision stages are trained under a matched budget on the same features:

| Decision stage | Predictions per input |
|---|---|
| Deterministic MLP | 1 |
| Deterministic MLP + temperature scaling | 1 |
| MC dropout | 20 |
| Deep ensemble | 5 |
| Variational (mean-field Gaussian) | 20 |

Four uncertainty scores are evaluated: confidence, entropy, variance, and mutual information.

## Repository structure

```
DEFER/
├── codes/
│   ├── defer_exp.py        # pipeline: models, training, selection, metrics, deferral diagnostics
│   ├── notebook_cell.py    # minimal example of calling run_all()
│   ├── shift_eval.py       # cross-domain evaluation (QA <-> Dialogue)
│   ├── significance.py     # paired bootstrap tests with Holm correction
│   ├── make_tables.py      # builds the result tables (CSV + LaTeX)
│   ├── make_figures.py     # builds the accuracy-rejection curves
│   ├── check_props.py      # numerical checks of Propositions 1-3
│   ├── baselines.py        # Mahalanobis, kNN and Deep Gamblers baselines
│   ├── wikihades.ipynb     # one notebook per setting: feature extraction + run_all()
│   ├── factchd.ipynb
│   ├── dialogues.ipynb
│   ├── general.ipynb
│   ├── QA.ipynb
│   └── summ.ipynb
├── results/
│   ├── main_results.csv        # accuracy, F1, ECE, E-AURC (plus balanced accuracy and error AUROC)
│   ├── score_comparison.csv    # E-AURC of each score per decision stage
│   ├── deferral.csv            # enrichment of hallucinations among deferred inputs
│   ├── selected_widths.csv     # hyperparameters selected on validation NLL
│   ├── significance.csv        # all paired-bootstrap tests
│   ├── significance_summary.csv
│   ├── baselines_summary.csv       # E-AURC, accuracy, enrichment of the baselines
│   ├── baseline_significance.csv   # tests against the deterministic confidence
│   ├── width_sweeps/           # validation NLL per width (Dialogue, Summarization)
│   ├── shift/                  # cross-domain results
│   ├── figs/rejection_curves.pdf
│   └── logs/                   # full run outputs per setting (see "Logs" below)
│       ├── logs_wikihades/
│       ├── logs_factchd/
│       ├── logs_dialogue/
│       ├── logs_general/
│       ├── logs_qa/
│       └── logs_summ/
├── requirements.txt
├── LICENSE
└── README.md
```

## Settings

| Setting | Benchmark | Encoder (frozen) | Feature |
|---|---|---|---|
| Wiki-Hades | Wiki-Hades | DeBERTa-v3-base | span max-pooling |
| FactCHD | FactCHD | BERT-base-uncased | [CLS] |
| Dialogue | HaluEval | BERT-base-uncased | [CLS] |
| General | HaluEval | DeBERTa-v3-base | [CLS] |
| QA | HaluEval | BERT-base-uncased | [CLS] |
| Summarization | HaluEval | RoBERTa-base | `<s>` |

The datasets are loaded inside each notebook. Splits, seeds, and preprocessing are described in Section 5 of the paper.

## Installation

```bash
git clone https://github.com/sourabh-Y/DEFER.git
cd DEFER
pip install -r requirements.txt
```

## Reproducing the results

**1. Train and evaluate all decision stages (one notebook per setting).**
Each notebook extracts encoder features and calls:

```python
from defer_exp import Config, run_all

cfg = Config(dataset="qa", encoder="bert-base-uncased", class_weights=False)
final = run_all(cfg, (train_embeds, train_labels), (val_embeds, val_labels), (test_embeds, test_labels))
```

`run_all` performs the full procedure of Section 4.6:
- hyperparameter selection on mean validation NLL over three seeds (width grid 64–1024, extended to 2048 and 3072 if the selected width lies at the upper edge);
- retraining of the selected configuration with five new seeds (15 for the deterministic classifier, from which three disjoint ensembles of five are formed);
- temperature scaling, uncertainty scores, and all metrics on the test set.

Class weights are enabled when the minority class makes up less than 45% of the training labels (Wiki-Hades and General).

Outputs are written to `runs/<dataset>/<encoder>/` (logs, selected configurations, per-seed predictions, and summary CSVs). A fingerprint check stops the run if saved results were produced with different settings or data.

**2. Cross-domain evaluation.**

```python
from shift_eval import shift_eval
shift_eval("runs/qa/bert-base-uncased", X_dialogue_test, y_dialogue_test, target_name="dialogue")
shift_eval("runs/dialogue/bert-base-uncased", X_qa_test, y_qa_test, target_name="qa")
```

**3. Tables, significance tests, and figures.**

```bash
python codes/significance.py     # paired bootstrap, 1000 resamples, Holm correction
python codes/make_tables.py
python codes/make_figures.py
```

**Baselines (after `run_all` for each setting).**

```python
from baselines import run_baselines, shift_baselines, collect
run_baselines(cfg, (train_embeds, train_labels), (val_embeds, val_labels), (test_embeds, test_labels))
shift_baselines("runs/qa/bert-base-uncased", X_dialogue_test, y_dialogue_test, target_name="dialogue")
collect()
```

**4. Numerical check of the analytical results (optional).**

```bash
python codes/check_props.py
```

## Logs

`results/logs/logs_<setting>/` contains the complete output of `run_all` for each setting, with the same structure as `runs/<dataset>/<encoder>/` (model weights are omitted):

| File | Content |
|---|---|
| `log.txt` | full training and selection log |
| `run_info.json` | configuration, environment, and data fingerprint |
| `tuning_summary.csv`, `width_sweep_val.csv` | validation NLL of every configuration and width |
| `selected_configs.json` | hyperparameters selected for each decision stage |
| `final_summary_test.csv`, `final_all_metrics_test.csv` | test metrics per decision stage and seed |
| `final_rejection_curves.csv` | accuracy at each rejection rate |
| `final/<method>/<config>/seed_<s>/history.json` | per-epoch training history, including the weight standard deviations of the variational classifier |
| `final/<method>/<config>/seed_<s>/pred.npz` | test predictions, from which all tables can be recomputed |
| `shift/` (QA and Dialogue only) | cross-domain results |

## Main findings

- The decision stage has almost no effect on accuracy: within each setting, all five stages lie within 1.1 points.
- The confidence of the averaged prediction ranks errors at least as well as the variance, and the variance better than mutual information, for every stochastic decision stage.
- Validation selection drives the variational classifier to a near-deterministic solution.
- Deferral removes errors rather than hallucinations on balanced data; on imbalanced data, the deferred inputs are about 1.7–1.8 times richer in hallucinations.
- Under a severe domain shift, every decision stage becomes confidently wrong, and uncertainty decreases rather than increases on the shifted inputs.

## Citation

```bibtex
@article{yadav2026defer,
  author  = {Yadav, Sourabh and Verma, Nishchal K.},
  title   = {{DEFER}: A Framework for Uncertainty-Based Selective Hallucination Detection},
  journal = {Under review},
  year    = {2026}
}
```

## License

See [LICENSE](LICENSE).
