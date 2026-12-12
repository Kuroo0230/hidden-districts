"""Generate and execute the four stage notebooks (they read pipeline outputs; set RUN = True to recompute)."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)

SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "pipelines"))
import pandas as pd
from IPython.display import Image, display
RES, FIG = ROOT / "reports" / "results", ROOT / "reports" / "figures"
RUN = False  # set True to recompute this stage from data/processed (see README for timings)
def show(name, width=900): display(Image(filename=str(FIG / f"{name}.png"), width=width))
def load(name): return json.loads((RES / f"{name}.json").read_text())"""

BOOKS = {
    "01_unsupervised_clustering.ipynb": [
        ("md", "# Stage 1 - How many mobility types does New York actually have?\n"
               "Zone x hour Uber demand profiles (Jan-Jun 2015, 220 zones with >= 1000 pickups). "
               "Features: Hellinger coordinates (sqrt of the 48 weekday/weekend hourly shares) + weekend/weekday "
               "volume ratio, PCA to 8 components. Code: `src/hidden_districts/clustering.py`, "
               "`pipelines/stage1_clustering.py`."),
        ("code", SETUP),
        ("code", "if RUN:\n    import stage1_clustering; stage1_clustering.main()\nr = load('stage1')\n"
                 "print('zones:', r['n_zones'], ' pickups:', f\"{r['total_pickups']:,}\")\nr['eda']"),
        ("md", "## EDA"), ("code", "show('s1_eda')"),
        ("md", "## Choosing k with six criteria"),
        ("code", "show('s1_k_selection')\ndisplay(pd.DataFrame(r['k_table']).round(3))\nr['k_votes']"),
        ("md", "## Three methods, stability over 20 bootstrap samples (ARI)"),
        ("code", "show('s1_stability', 700)\n"
                 "pd.DataFrame({k: {'ARI mean': v['mean'], 'ARI sd': v['std']} "
                 "for k, v in r['stability_bootstrap_ari'].items()}).T.round(3)"),
        ("md", "## Dimensionality reduction: PCA vs t-SNE vs UMAP (trustworthiness, distance faithfulness)"),
        ("code", "show('s1_dimred')\nr['dim_reduction']['pairwise_distance_spearman']"),
        ("md", "## Plain-language profiles"),
        ("code", "show('s1_profiles_k5')\nshow('s1_map', 800)\n"
                 "pd.DataFrame(r['profiles_k5']).drop(columns=['boroughs'])"),
        ("md", "## The trap: clusters in pure noise"),
        ("code", "show('s1_null_model')\npd.DataFrame(r['null_model']['gaussian']).T.round(3)"),
        ("md", "## Thesis test: infrastructure vs income"),
        ("code", "r['thesis']"),
    ],
    "02_generative_models.ipynb": [
        ("md", "# Stage 2 - VAE and conditional WGAN-GP for daily demand curves\n"
               "Sample = one zone-day (88 busy zones): 24 sqrt-hourly shares + log(day total / zone median). "
               "Splits hold out whole days. Code: `src/hidden_districts/generative.py`, "
               "`pipelines/stage2_generative.py`."),
        ("code", SETUP),
        ("code", "if RUN:\n    import stage2_generative; stage2_generative.main()\n"
                 "r = load('stage2'); s = r['summary']\nr['n_curves'], r['class_counts']"),
        ("md", "## Latent space and interpolation"), ("code", "show('s2_latent_interp')"),
        ("md", "## Beta sweep"),
        ("code", "show('s2_beta_sweep')\npd.DataFrame([{**{'beta': b['beta']}, **{k: b[k]['mean'] "
                 "for k in ('recon_mse','kl','active_units','fd_vs_test')}} for b in r['beta_sweep']]).round(3)"),
        ("md", "## Sample quality (Frechet distance, C2ST) and rare-day generation"),
        ("code", "show('s2_gan_samples')\npd.DataFrame({k: v['mean'] for k, v in s['fd'].items()}, index=['FD']).T"),
        ("code", "{k: round(v['mean'], 3) for k, v in s['c2st_auc'].items()}"),
        ("md", "## Mode collapse and privacy"), ("code", "show('s2_modes_privacy')\ns['mode_collapse']"),
        ("code", "s['privacy_dcr']"),
        ("md", "## Train on synthetic, test on real"),
        ("code", "show('s2_tstr', 700)\n{k: {m: round(v[m]['mean'], 3) for m in v} for k, v in s['tstr'].items()}"),
        ("code", "s.get('gan_aug_gain_rare_f1')"),
    ],
    "03_fairness_bias.ipynb": [
        ("md", "# Stage 3 - Is demand predicted worse in low-income zones?\n"
               "Day-ahead hourly forecaster (gradient boosting on the ratio to a seasonal baseline), "
               "train Jan-Apr, test May-Jun 2015. Sensitive attribute: ACS median household income per zone "
               "(terciles). Code: `src/hidden_districts/fairness.py`, `pipelines/stage3_fairness.py`."),
        ("code", SETUP),
        ("code", "if RUN:\n    import stage3_fairness; stage3_fairness.main()\nr = load('stage3')\nr['accuracy']"),
        ("md", "## Two fairness metrics with 95% bootstrap CIs, and the noise-floor decomposition"),
        ("code", "show('s3_error_gap')\npd.DataFrame(r['fairness']).T"),
        ("code", "r['wape_regression']"),
        ("md", "## Intersectional subgroup: income x location"), ("code", "show('s3_intersectional', 800)"),
        ("md", "## Proxy feature"), ("code", "r['proxy']"),
        ("md", "## Mitigation and trade-off curve"),
        ("code", "show('s3_tradeoff', 800)\npd.DataFrame(r['tradeoff']).drop(columns=['bias_gap_ci'], "
                 "errors='ignore').round(4)"),
    ],
    "04_mlops_drift.ipynb": [
        ("md", "# Stage 4 - Deployment and monitoring\n"
               "Model: `models/mobility_model.joblib` (k-means k=5 on the Jan-Mar reference window). "
               "Service: `api/main.py` (FastAPI, `/predict`, `/predict/batch`, `/health`, `/model-info`). "
               "Drift: PSI + KS when a bus lane opens in a Bronx commuter corridor."),
        ("code", SETUP),
        ("code", "if RUN:\n    import stage4_train_model, stage4_drift\n    stage4_train_model.main(); "
                 "stage4_drift.main()\nload('stage4_model')"),
        ("md", "## Calling the API in-process"),
        ("code", "from fastapi.testclient import TestClient\nsys.path.insert(0, str(ROOT))\n"
                 "from api.main import app\nc = TestClient(app)\nprint(c.get('/health').json())\n"
                 "wd = [30,15,8,6,8,20,60,110,150,120,100,105,115,110,120,140,180,230,260,240,210,190,150,90]\n"
                 "we = [120,90,60,35,20,15,18,30,55,80,110,130,150,160,165,170,180,190,200,190,180,175,165,140]\n"
                 "c.post('/predict', json={'weekday_hourly': wd, 'weekend_hourly': we}).json()"),
        ("code", "c.post('/predict', json={'weekday_hourly': wd[:20], 'weekend_hourly': we}).status_code"),
        ("md", "## Drift simulation"),
        ("code", "show('s4_drift')\nd = load('stage4_drift')\nprint(d['corridor_zones'])\n"
                 "rows = [{'scenario': s.split(' (')[0], 'segment': seg, 'feature': f, 'PSI': v['psi'], "
                 "'KS p': v['ks_pvalue'], 'KS drift': v['ks_drift']}\n"
                 "        for s, segs in d['drift'].items() for seg, feats in segs.items() "
                 "for f, v in feats.items()]\npd.DataFrame(rows).round(4)"),
        ("code", "d['bus_lane_corridor_am_psi_over_seeds'], d['bus_lane_global_am_psi_over_seeds']"),
    ],
}

for name, cells in BOOKS.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
    nbf.write(nb, NB / name)
    print("executed", name)
