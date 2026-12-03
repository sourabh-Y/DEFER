# =============================================================================
# Paste this as ONE new cell in each notebook, directly after the data-prep cell
# (the cell that creates train/val/test embeddings and labels).
# Put defer_exp.py in the same folder as the notebooks.
# =============================================================================
from defer_exp import Config, run_all

# ---- 1) optional 2-minute smoke test: run once, check outputs, then delete runs/<dataset>_smoke
# cfg = Config(dataset="wikihades_smoke", encoder="deberta-v3-base",
#              widths=[64, 256], kl_scales=[0.1], mcd_rates=[0.1],
#              tune_seeds=[0], final_seeds=[100], ens_size=2, ens_groups=1, max_epochs=2)
# run_all(cfg, (train_embeds, train_labels), (val_embeds, val_labels), (test_embeds, test_labels))

# ---- 2) full run (resumable: if it stops, just run the cell again)
cfg = Config(
    dataset="wikihades",          # wikihades | factchd | dialogue | general | qa | summ
    encoder="deberta-v3-base",    # must match the encoder loaded in the data-prep cell
    class_weights=False,          # set True only for HaluEval-General (82/18 class imbalance)
)
final = run_all(cfg,
                train=(train_embeds, train_labels),   # labels: 1 = hallucinated, 0 = faithful
                val=(val_embeds, val_labels),
                test=(test_embeds, test_labels))
final
