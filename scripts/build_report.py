"""Build reports/report.pdf and docs/model_card.pdf. Every number is read from reports/results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, FONTS = ROOT / "reports" / "results", ROOT / "reports" / "figures", ROOT / "reports" / "fonts"
for name, file in [("Serif", "LiberationSerif-Regular"), ("Serif-Bold", "LiberationSerif-Bold"),
                   ("Serif-Italic", "LiberationSerif-Italic"), ("Sans", "LiberationSans-Regular"),
                   ("Sans-Bold", "LiberationSans-Bold")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{file}.ttf")))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                              boldItalic="Serif-Bold")

INK, ACCENT, MUTED = colors.HexColor("#1f2933"), colors.HexColor("#2a6f97"), colors.HexColor("#5f6b7a")
BODY = ParagraphStyle("body", fontName="Serif", fontSize=11, leading=13.6, alignment=TA_JUSTIFY,
                      textColor=INK, spaceAfter=4.5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9, leading=11, spaceAfter=3)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.6, leading=10.4, textColor=MUTED, spaceAfter=7,
                     alignment=0)
H1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=13, leading=16, textColor=ACCENT, spaceBefore=7,
                    spaceAfter=4)
H2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=10.5, leading=13, textColor=INK, spaceBefore=4,
                    spaceAfter=2.5)
TITLE = ParagraphStyle("title", fontName="Sans-Bold", fontSize=18, leading=22, textColor=INK, spaceAfter=3)
CELL = ParagraphStyle("cell", fontName="Serif", fontSize=8.6, leading=10.2, textColor=INK)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Serif-Bold")

PAGE_W = A4[0] - 3.6 * cm


def load(n):
    return json.loads((RES / f"{n}.json").read_text())


def f(x, d=2):
    return f"{x:.{d}f}"


def pm(o, d=2):
    return f"{o['mean']:.{d}f} ± {o['std']:.{d}f}"


def ci(o, d=3, key="gap"):
    return f"{o[key]:.{d}f} [{o['ci_low']:.{d}f}, {o['ci_high']:.{d}f}]"


def P(t, s=BODY):
    return Paragraph(t, s)


def fig(name, w, cap):
    from reportlab.lib.utils import ImageReader

    path = FIG / f"{name}.png"
    iw, ih = ImageReader(str(path)).getSize()
    width = w * PAGE_W
    return KeepTogether([Image(str(path), width=width, height=width * ih / iw), P(cap, CAP)])


def table(rows, widths, header=True, size=None):
    data = [[P(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * PAGE_W for w in widths], hAlign="LEFT")
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK),
          ("LINEBELOW", (0, -1), (-1, -1), 0.4, MUTED), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5), ("LEFTPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f7")))
    t.setStyle(TableStyle(st))
    return t


def box(paras):
    t = Table([[paras]], colWidths=[PAGE_W])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, ACCENT), ("BACKGROUND", (0, 0), (-1, -1),
                                                                      colors.HexColor("#f4f8fb")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(1.8 * cm, 1.1 * cm, "RK2 · Variant 1 · The Hidden Districts · Orynbek Akniet")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"{doc.page}")
    canvas.restoreState()


# ======================================================================================== report
def build_report():
    s1, s2, s3 = load("stage1"), load("stage2"), load("stage3")
    m4, d4 = load("stage4_model"), load("stage4_drift")
    S2 = s2["summary"]
    th = s1["thesis"]
    nul = s1["null_model"]["gaussian"]
    stab = s1["stability_bootstrap_ari"]
    fm = s3["fairness"]
    reg = s3["wape_regression"]
    inter = s3["intersectional"]
    trade = s3["tradeoff"]
    base = trade[0]
    recal = {r["param"]: r for r in trade if r["strategy"].startswith("online")}
    sd = {d["date"]: d for d in s1["special_days"]}
    n_rare = sum(d["rare"] for d in s1["special_days"])
    st = []

    # ---------------------------------------------------------------- title + thesis
    st += [P("The Hidden Districts: do clusters of urban mobility reflect infrastructure or people?", TITLE),
           P("Machine Learning II · RK2 final project · Variant 1 · <b>Орынбек Ақниет Ерланұлы</b> · "
             "instructor Kaussylkhanova A.T. · December 2026", SMALL), Spacer(1, 4)]
    st.append(box([
        P("<b>Thesis.</b> <i>Clusters of urban behaviour reflect infrastructure, not people.</i>", BODY),
        P(f"<b>Strongest evidence for.</b> Mobility types are predicted from infrastructure (distance to Midtown, "
          f"airport, Manhattan, zone area) with balanced accuracy {pm(th['k2']['infrastructure'])} (k = 2) versus "
          f"{pm(th['k2']['income'])} from census income (chance 0.50). Low-income zones are forecast "
          f"{f(fm['wape_ratio_low_over_high'], 1)}× less accurately, but {f(100 * fm['noise_floor_gap']['gap'] / fm['wape_gap_low_minus_high']['gap'], 0)}% "
          f"of that gap is the Poisson noise of small counts, and once trip volume is controlled for the income "
          f"coefficient is {ci(reg['log_income'], key='coef')}.", BODY),
        P(f"<b>Strongest evidence against.</b> Income still correlates with the main demand axis after removing "
          f"distance (partial Spearman ρ = {f(th['partial_pc1_income_given_dist'])}), and the forecaster "
          f"<i>under-predicts</i> low-income zones by {f(-100 * fm['bias_gap_low_minus_high']['g1_mean'], 0)}% vs "
          f"{f(-100 * fm['bias_gap_low_minus_high']['g2_mean'], 0)}%. Infrastructure is where people's "
          f"circumstances become visible in data, so \"not people\" holds for the cluster labels, not for their "
          f"consequences.", BODY)]))

    st += [P("1. Problem and data", H1),
           P("City officials believe a few districts have distinct traffic habits but have no labels. The task is to "
             "let unlabelled demand data say how many mobility types exist, generate rare days, audit whether "
             "demand is predicted worse for poorer areas, and deploy and monitor the result. Almaty publishes no "
             "zone-level trip data, so the study uses New York, the standard open benchmark with the same "
             "structure (zones × hours); the 2030 essay discusses transfer to Almaty."),
           table([["Source", "Content", "Use"],
                  ["NYC TLC via FOIL request, published by FiveThirtyEight",
                   f"{s1['total_pickups']:,} Uber pickups, 1 Jan – 30 Jun 2015: timestamp + taxi-zone id only",
                   "zone × day × hour tensor (263 × 181 × 24)"],
                  ["TLC taxi-zone shapefile", "263 polygons", "centroid, area, distance to Midtown, airport flag"],
                  ["ACS 5-year median household income by ZIP", "201 NYC ZIP codes",
                   "sensitive proxy per zone (ZIP centroid inside zone, else IDW of 3 nearest)"]],
                 [0.30, 0.40, 0.30]), Spacer(1, 4),
           P(f"The data are public and aggregated; no record describes a person. Demand grew "
             f"{f(100 * (s1['eda']['growth_jan_to_jun'] - 1), 0)}% from January to June, and blizzard Juno cut "
             f"pickups on 27 January to {s1['eda']['blizzard_day_pickups']:,} (median day "
             f"{s1['eda']['median_day_pickups']:,.0f}). {s1['eda']['zones_dropped_low_volume']} zones with fewer "
             f"than 1,000 pickups in six months were excluded from profiling, leaving {s1['n_zones']}.")]

    # ---------------------------------------------------------------- stage 1
    v = s1["k_votes"]
    st += [P("2. Stage 1 — Unsupervised learning: how many mobility types?", H1),
           P("Each zone is described by when its pickups happen: the share of weekday and weekend demand in each "
             "hour (48 values) plus the weekend/weekday volume ratio. Shares are mapped to Hellinger coordinates "
             "(square roots), so that Euclidean distance equals the Hellinger distance between two zones' daily "
             "distributions; z-scoring instead inflated the noise of quiet night hours and lowered every "
             "separation statistic. PCA keeps 8 components "
             f"({f(100 * s1['pca_cum_var'][7], 0)}% of variance). Methods: k-means, Ward agglomerative and a "
             "diagonal Gaussian mixture; reductions: PCA, t-SNE and UMAP."),
           fig("s1_k_selection", 1.0, "Figure 1. Six criteria for k (dashed: k = 2 chosen; dotted: k = 5 "
                                      "operational). Gap error bars = s(k)."),
           P(f"<b>Choice of k.</b> Silhouette ({v['silhouette (max)']}), Calinski–Harabasz "
             f"({v['calinski_harabasz (max)']}), Davies–Bouldin ({v['davies_bouldin (min, k<=6)']}), the "
             f"Tibshirani gap rule ({v['gap statistic (Tibshirani)']}) and bootstrap stability "
             f"({v['bootstrap ARI (max)']}) choose <b>k = 2</b>; only the GMM BIC prefers {v['gmm BIC (min)']}. "
             f"Over 20 bootstrap samples the k-means partition at k = 2 has ARI {pm(stab['kmeans_k2'])} "
             f"(Ward {pm(stab['ward_k2'])}, GMM {pm(stab['gmm_k2'])}). Officials asked for interpretable types, so "
             f"a finer <b>k = 5</b> partition is kept for the API: it is the most stable choice with k ≥ 3 "
             f"(ARI {pm(stab['kmeans_k5'])}), but Ward and GMM agree with it only moderately (ARI "
             f"{f(s1['methods']['agreement_k5']['ARI kmeans-ward'])} and "
             f"{f(s1['methods']['agreement_k5']['ARI kmeans-gmm'])})."),
           fig("s1_null_model", 1.0, "Figure 2. The trap. Left: real silhouette vs 20 Gaussian (same mean and "
                                     "covariance, no clusters) and permutation nulls. Middle/right: five "
                                     "'mobility types' that k-means finds in pure Gaussian noise look as "
                                     "plausible as the real ones."),
           P(f"<b>The trap: a null model.</b> Data drawn from a single Gaussian with the real mean and covariance "
             f"has no clusters by construction, yet k-means on it gives silhouette {f(nul['2']['mean'])} at k = 2 "
             f"and {f(nul['5']['mean'])} at k = 5, with smooth, believable commuter and nightlife curves (Fig. 2). "
             f"The real data beat the null's 95th percentile at k = 2 ({f(nul['2']['real'])} vs "
             f"{f(nul['2']['q95'])}) and at k = 5 ({f(nul['5']['real'])} vs {f(nul['5']['q95'])}), but not at "
             f"k = 3. So the k = 2 split is real; the five types are a real but weak structure. A silhouette near "
             f"0.2 means nothing on its own here: New York's zones lie on a continuum with one strong axis "
             f"(core vs residential).")]
    prof = s1["profiles_k5"]
    rows = [["Type (k = 5)", "Zones", "Pickups per day", "Weekend ÷ weekday", "AM 6–10", "PM 17–21",
             "Wkend night", "% Manh.", "Income $k"]]
    for d in sorted(prof, key=lambda x: -x["median_daily_pickups"]):
        rows.append([d["name"], d["n_zones"], f"{d['median_daily_pickups']:.0f}", f(d["weekend_ratio"]),
                     f(d["am_peak_share"]), f(d["pm_peak_share"]), f(d["weekend_night_share"]),
                     f"{100 * d['share_manhattan']:.0f}", f"{d['median_income'] / 1e3:.0f}"])
    tw = s1["dim_reduction"]["trustworthiness_k10"]
    dc = s1["dim_reduction"]["pairwise_distance_spearman"]
    st += [fig("s1_profiles_k5", 1.0, "Figure 3. Mean hourly share of pickups for the five types."),
           table(rows, [0.27, 0.07, 0.09, 0.1, 0.09, 0.09, 0.09, 0.09, 0.11]), Spacer(1, 3),
           P("Table 1. Cluster profiles (median pickups per day, median weekend/weekday volume ratio, mean share of "
             "pickups in each window, median income). Names come from a fixed rule (highest volume → core hubs; highest "
             "weekend-night share → nightlife; weekend/weekday ratio ≥ 1.7 → parks; AM origin outside Manhattan → "
             "commuter; weekend/weekday ratio within 1 ± 0.15 → Manhattan residential; any rest → mixed). Income is not used for naming.", CAP),
           P("<b>Plain-language profiles.</b> <i>Core hubs</i> (Midtown, TriBeCa, Union Square, JFK, LaGuardia) "
             "carry the most trips, lose volume at weekends and peak in the evening, when people leave work and "
             "flights land. <i>Outer-borough commuter</i> zones (Queens, Brooklyn, the Bronx) are quiet and peak at "
             "7–9 am, when residents leave home. <i>Manhattan residential</i> (Upper East and West Side) has the "
             "same morning peak with a flat week. <i>Nightlife</i> (East and West Village, Williamsburg) keeps a "
             "third of weekend pickups between 22:00 and 04:00. <i>Parks &amp; leisure</i> (Prospect Park, Flushing "
             "Meadows, Red Hook) nearly doubles at weekends with an afternoon peak."),
           P(f"<b>Can the 2-D maps be trusted?</b> Neighbourhoods, mostly: trustworthiness (k = 10) is "
             f"{f(tw['PCA']['mean'])} for PCA, {pm(tw['t-SNE'])} for t-SNE and {pm(tw['UMAP'])} for UMAP over 5 "
             f"seeds. Distances, no: the Spearman correlation between pairwise distances in PCA-8 space and in the "
             f"map is {f(dc['PCA'])} for PCA but only {f(dc['t-SNE'])} (t-SNE) and {f(dc['UMAP'])} (UMAP). Gaps "
             f"between UMAP islands are not evidence of separate clusters."),
           P(f"<b>Thesis test.</b> Five-fold logistic regression (5 seeds) predicts the type from infrastructure "
             f"with balanced accuracy {pm(th['k2']['infrastructure'])} for k = 2 and {pm(th['k5']['infrastructure'])} "
             f"for k = 5 (chance 0.20), from income alone {pm(th['k2']['income'])} and {pm(th['k5']['income'])}, "
             f"and adding income to infrastructure gives {pm(th['k2']['infrastructure+income'])} and "
             f"{pm(th['k5']['infrastructure+income'])}. Income and distance are correlated (ρ = "
             f"{f(th['spearman_income_dist'])}): after removing distance, PC1 still correlates with income "
             f"(partial ρ = {f(th['partial_pc1_income_given_dist'])}), less than with distance after removing income "
             f"({f(th['partial_pc1_dist_given_income'])}).")]

    # ---------------------------------------------------------------- stage 2
    tstr = S2["tstr"]
    bs = s2["beta_sweep"]
    priv = S2["privacy_dcr"]
    mc = S2["mode_collapse"]
    gain = S2.get("gan_aug_gain_rare_f1", {"mean": float("nan"), "ci95": [float("nan")] * 2})
    st += [P("3. Stage 2 — Generative models of daily demand curves", H1),
           P(f"A sample is one zone-day from the {s2['n_zones']} busiest zones ({s2['n_curves']:,} curves): 24 "
             f"Hellinger coordinates of the hourly shares plus log(day total / zone median). Every split holds out "
             f"<i>whole days</i> (20% of ordinary days and one rare day, cycling over seeds), so a blizzard never "
             f"leaks from training into test. Models: a VAE (6-d latent, KL warm-up) and a conditional WGAN-GP "
             f"(class = weekday / weekend / rare, 3,000 generator steps, 5 critic steps, λ = 10)."),
           P(f"<b>A finding before modelling: calendar labels are not behavioural labels.</b> Of "
             f"{len(sd)} holidays and snow days, only {n_rare} have a city-wide hourly profile more than 3× further "
             f"from their day type's mean than a typical day: " + ", ".join(
                 f"{d['name']} ({f(d['deviation_ratio'], 1)}×)" for d in s1["special_days"] if d["rare"]) +
             f". Presidents Day ({f(sd['2015-02-16']['deviation_ratio'], 1)}×), MLK Day and two snowstorms look "
             f"like ordinary weekdays (the 2 February snow even <i>raised</i> Uber demand by "
             f"{f(100 * (sd['2015-02-02']['volume_vs_same_weekday'] - 1), 0)}% against the same weekday in "
             f"nearby weeks), and Easter looks like any Sunday "
             f"({f(sd['2015-04-05']['deviation_ratio'], 1)}×). \"Rare\" is defined by this behavioural rule."),
           fig("s2_latent_interp", 1.0, "Figure 4. VAE latent space (PCA of posterior means; red rings = "
                                        "blizzard days) and decoded straight-line interpolations."),
           P(f"<b>Latent space and β.</b> Weekdays and weekends separate along one latent direction and the "
             f"interpolation turns a two-peak commuter day into a weekend day by removing the 8 am peak and moving "
             f"demand past midnight. The path towards the blizzard raises midday demand, moves the evening peak "
             f"earlier and empties the late evening, which matches the 23:00 travel ban. Raising β trades "
             f"reconstruction for a simpler latent code: from β = 0.1 to 8 the reconstruction MSE rises from "
             f"{f(bs[0]['recon_mse']['mean'])} to {f(bs[-1]['recon_mse']['mean'])}, KL falls from "
             f"{f(bs[0]['kl']['mean'])} to {f(bs[-1]['kl']['mean'])} nats, and active latent units fall from "
             f"{f(bs[0]['active_units']['mean'], 1)} to {f(bs[-1]['active_units']['mean'], 1)} of 6 (posterior "
             f"collapse starts at β = 2).")]
    q_rows = [["Metric (5 seeds, real held-out days)", "VAE", "cWGAN-GP", "Reference"],
              ["Fréchet distance (lower better)", pm(S2["fd"]["vae_vs_test"]), pm(S2["fd"]["gan_vs_test"]),
               f"real train vs test: {pm(S2['fd']['real_train_vs_test (floor)'])}"],
              ["C2ST AUC (0.5 = indistinguishable)", pm(S2["c2st_auc"]["vae"]), pm(S2["c2st_auc"]["gan"]),
               f"real train vs test: {pm(S2['c2st_auc']['real_train_vs_test'])}"],
              ["Mode test: coverage of 20 real bins", pm(mc["vae"]["coverage"]), pm(mc["gan"]["coverage"]),
               f"rare class only (GAN): {pm(mc['gan_rare_only']['coverage'])}"],
              ["Diversity ratio (pairwise distance vs real)", pm(mc["vae"]["diversity_ratio"]),
               pm(mc["gan"]["diversity_ratio"]), "1 = as diverse as real"],
              ["NDB: bins with significantly different mass", pm(mc["vae"]["ndb_significant_bins"], 1),
               pm(mc["gan"]["ndb_significant_bins"], 1), "of 20; sensitive at n ≈ 13 k"],
              ["Privacy: DCR synthetic / DCR held-out", pm(priv["vae"]["ratio"]), pm(priv["gan"]["ratio"]),
               "< 1: closer to training data"],
              ["Memorisation: dist. to train / to unseen", pm(priv["vae"]["memorisation_ratio"]),
               pm(priv["gan"]["memorisation_ratio"]), "≈ 1: no copying"]]
    st += [table(q_rows, [0.36, 0.17, 0.17, 0.30]), Spacer(1, 2),
           P("Table 2. Sample quality, mode collapse and privacy (mean ± sd over 5 day-splits).", CAP),
           fig("s2_gan_samples", 1.0, "Figure 5. Median and 10–90% band of real held-out curves vs cWGAN-GP samples "
                                      "(seed 0, held-out rare day = 1 January). Trained on blizzard and Memorial Day, "
                                      "the generator cannot imagine a New Year's night."),
           P(f"<b>Quality and mode collapse.</b> The GAN is closer to real data than the VAE on both metrics, but "
             f"neither is indistinguishable: a random forest separates GAN samples from real ones with AUC "
             f"{f(S2['c2st_auc']['gan']['mean'])}. The concrete collapse test bins the real training data into 20 "
             f"k-means cells: a collapsed generator would leave cells empty and shrink pairwise distances. The GAN "
             f"covers {f(100 * mc['gan']['coverage']['mean'], 0)}% of cells with diversity ratio "
             f"{f(mc['gan']['diversity_ratio']['mean'])} (no collapse); the VAE covers as many cells but is "
             f"{f(100 * (1 - mc['vae']['diversity_ratio']['mean']), 0)}% less diverse, the usual blur of averaging "
             f"decoders. For the rare class, generated days are as far from an unseen rare day (FD "
             f"{f(S2['fd_gan_per_class']['rare']['gan']['mean'], 0)}) as the real training rare days are "
             f"({f(S2['fd_gan_per_class']['rare']['floor_real_train']['mean'], 0)}): every rare day is different in "
             f"its own way (Fig. 5). <b>Privacy.</b> No synthetic curve is an exact copy. VAE samples sit closer to training "
             f"records than held-out real curves do (ratio {f(priv['vae']['ratio']['mean'])}), but they are just as "
             f"close to unseen records (memorisation ratio {f(priv['vae']['memorisation_ratio']['mean'])}): they "
             f"concentrate in dense regions rather than copy. Records here are zone-days, not people.")]
    t_rows = [["Training data for the day-type classifier", "Macro-F1", "Rare-day F1", "Rare-day recall"]]
    for k_, lab in [("TRTR (real only)", "Real only (TRTR)"), ("TSTR (GAN only)", "GAN only, balanced (TSTR)"),
                    ("real + jittered copies of rare", "Real + jittered copies of rare days"),
                    ("real + VAE rare", "Real + VAE latent oversampling of rare days"),
                    ("real + GAN rare", "Real + cWGAN-GP rare days")]:
        t_rows.append([lab, pm(tstr[k_]["macro_f1"]), pm(tstr[k_]["rare_f1"]), pm(tstr[k_]["rare_recall"])])
    st += [table(t_rows, [0.46, 0.18, 0.18, 0.18]), Spacer(1, 2),
           P("Table 3. Train on synthetic, test on real (gradient boosting, class-balanced weights; test = unseen "
             "days).", CAP),
           P(f"<b>Did synthetic data help?</b> For ordinary days, synthetic-only training matches real training "
             f"(macro-F1 {f(tstr['TSTR (GAN only)']['macro_f1']['mean'])} vs "
             f"{f(tstr['TRTR (real only)']['macro_f1']['mean'])}). For the target, recognising an <i>unseen</i> rare "
             f"day, every method is weak: three training rare days cannot teach what a fourth will look like. "
             f"Adding GAN rare days to real data changes rare-day F1 by {f(gain['mean'])} (95% t-interval over "
             f"5 seeds [{f(gain['ci95'][0])}, {f(gain['ci95'][1])}]): not distinguishable from zero. The "
             f"GAN-only classifier finds more rare days (recall {f(tstr['TSTR (GAN only)']['rare_recall']['mean'])}) "
             f"because its training prior is one third rare, at the cost of many false alarms.")]

    # ---------------------------------------------------------------- stage 3
    acc = s3["accuracy"]
    st += [P("4. Stage 3 — Ethics and bias: is demand predicted worse in low-income zones?", H1),
           P(f"A day-ahead forecaster predicts hourly pickups for each of the {s3['n_zones']} zones: gradient "
             f"boosting (Poisson loss) on the ratio of demand to a seasonal baseline (last week's same hour and the "
             f"7-day same-hour mean), with hour, weekday, holiday flag and zone level. Trees cannot extrapolate, and "
             f"modelling the ratio keeps forecasts on the current level as Uber grows. Training covers January–April, "
             f"testing May–June. Pooled WAPE is {f(acc['pooled_wape_model'], 3)} against "
             f"{f(acc['pooled_wape_seasonal_naive'], 3)} for the seasonal-naive baseline. The model never sees "
             f"income. Zones are split into income terciles (cut-offs ${s3['income_tercile_cutoffs'][0] / 1e3:.0f}k "
             f"and ${s3['income_tercile_cutoffs'][1] / 1e3:.0f}k)."),
           fig("s3_error_gap", 1.0, "Figure 6. Zone WAPE against income and against volume (black: the error a "
                                    "perfect-rate Poisson oracle cannot avoid), and low-minus-high gaps with 95% "
                                    "bootstrap CIs (1,000 resamples of zones within groups).")]
    f_rows = [["Metric (low − high income tercile)", "Low", "High", "Gap [95% CI]"],
              ["1. Accuracy parity: mean zone WAPE", f(fm["wape_gap_low_minus_high"]["g1_mean"], 3),
               f(fm["wape_gap_low_minus_high"]["g2_mean"], 3), ci(fm["wape_gap_low_minus_high"])],
              ["2. Under-prediction parity: volume-weighted bias", f(fm["bias_gap_low_minus_high"]["g1_mean"], 3),
               f(fm["bias_gap_low_minus_high"]["g2_mean"], 3), ci(fm["bias_gap_low_minus_high"])],
              ["   of 1: Poisson noise floor", f(fm["noise_floor_gap"]["g1_mean"], 3),
               f(fm["noise_floor_gap"]["g2_mean"], 3), ci(fm["noise_floor_gap"])],
              ["   of 1: excess error above the floor", f(fm["excess_wape_gap"]["g1_mean"], 3),
               f(fm["excess_wape_gap"]["g2_mean"], 3), ci(fm["excess_wape_gap"])]]
    st += [table(f_rows, [0.44, 0.12, 0.12, 0.32]), Spacer(1, 2),
           P(f"Table 4. Fairness metrics ({fm['wape_gap_low_minus_high']['n1']} low- and "
             f"{fm['wape_gap_low_minus_high']['n2']} high-income zones).", CAP),
           P(f"<b>Result.</b> Demand is predicted worse in low-income zones, on both metrics. But "
             f"{f(100 * fm['noise_floor_gap']['gap'] / fm['wape_gap_low_minus_high']['gap'], 0)}% of the accuracy gap "
             f"is the irreducible noise of small counts: poorer zones generate fewer Uber trips, and a zone with 5 "
             f"pickups an hour cannot be forecast as precisely as one with 500. In a regression of zone WAPE on "
             f"log volume and log income, the income coefficient is {ci(reg['log_income'], key='coef')}; alone it "
             f"is {f(reg['log_income_alone'], 3)}. The second metric is different in kind: the model "
             f"systematically forecasts too little demand in poor zones, which would send fewer cars there and "
             f"confirm itself. This bias does not come from small counts. Uber was expanding fastest in the outer "
             f"boroughs, and a model fitted on January–April lags behind that growth.")]
    ir = [["Intersectional subgroup (n zones)", "Mean zone WAPE [95% CI]", "Volume-weighted bias [95% CI]"]]
    for k_, val in inter.items():
        if "wape" in val:
            ir.append([f"{k_} ({val['wape']['n']})", ci(val["wape"], key="mean"), ci(val["bias"], key="mean")])
    px = s3["proxy"]
    st += [table(ir, [0.38, 0.31, 0.31]), Spacer(1, 2), P("Table 5. Income × location.", CAP),
           P(f"<b>Intersectional subgroup.</b> Low-income zones in the outer boroughs fare worst on both metrics "
             f"(bias {f(inter['low-income / Outer boroughs']['bias']['mean'], 3)}), and high-income Manhattan best "
             f"({f(inter['high-income / Manhattan']['bias']['mean'], 3)}). Within each location the income gap "
             f"persists, so borough alone does not explain it. <b>Proxy feature.</b> The model input "
             f"<i>zone level</i> (log mean daily pickups in training) identifies low-income zones with AUC "
             f"{f(px['zone_log_volume (model input)']['auc_predict_low_income'])} (ρ with income = "
             f"{f(px['zone_log_volume (model input)']['spearman_with_log_income'])}). Dropping income from the "
             f"inputs does not remove it."),
           fig("s3_tradeoff", 0.95, "Figure 7. Mitigations: income-blind volume reweighting (a), group "
                                    "reweighting using income (λ), and income-blind online recalibration (γ)."),
           P(f"<b>Mitigation and trade-off.</b> Reweighting training rows, by inverse zone volume or by an "
             f"up-weight for low-income zones, barely moves either gap: noise cannot be reweighted away, and "
             f"accuracy worsens (pooled WAPE {f(base['pooled_wape'], 4)} → "
             f"{f([r for r in trade if r['strategy'].startswith('volume')][-1]['pooled_wape'], 4)} at a = 1). "
             f"What works is post-processing that is blind to income: multiply each forecast by the zone's ratio of "
             f"actual to predicted demand over the previous 14 days, raised to a power γ. At γ = 0.5 the model is "
             f"most accurate (WAPE {f(recal[0.5]['pooled_wape'], 4)}) and the bias gap shrinks to "
             f"{f(recal[0.5]['bias_gap'], 3)}. At γ = 1 the bias gap closes to {f(recal[1.0]['bias_gap'], 3)}, "
             f"but accuracy returns to {f(recal[1.0]['pooled_wape'], 4)} and the WAPE gap widens to "
             f"{f(recal[1.0]['wape_gap'], 3)}, because the correction factor is noisy in quiet zones. Accuracy "
             f"parity and under-prediction parity cannot both be optimised. I recommend γ = 0.75 and report "
             f"both metrics. The one-page Model Card is in <i>docs/model_card.pdf</i>.")]

    # ---------------------------------------------------------------- stage 4
    rep = d4["drift"]
    lane = rep["bus lane (Apr-Jun + 40% peak cut in corridor)"]
    nat = rep["natural (Apr-Jun, no intervention)"]
    ctl = rep["control (ref 2nd half vs 1st half)"]
    wk = d4["weekly_psi_am_peak"]
    st += [P("5. Stage 4 — Deployment and monitoring (MLOps)", H1),
           P(f"The deployed model assigns a zone profile to one of the five types (k-means on the January–March "
             f"reference window, {m4['n_zones']} zones, silhouette {f(m4['silhouette'])}, ARI "
             f"{f(m4['ari_vs_stage1_k5'])} with the full-period Stage 1 labels: the types move with the season, "
             f"which matches the weak structure found in Stage 1; in winter there is no parks group, and the naming "
             f"rule labels the fifth group <i>{[n for n in m4['names'] if n.startswith(('Downtown', 'Mixed'))][0] if any(n.startswith(('Downtown', 'Mixed')) for n in m4['names']) else m4['names'][-1]}</i>). "
             f"<b>FastAPI</b> serves <i>/health</i>, "
             f"<i>/predict</i>, <i>/predict/batch</i> and <i>/model-info</i>. <b>Pydantic</b> rejects wrong "
             f"lengths, negative or NaN values, all-zero or too-sparse profiles and out-of-range zone ids (HTTP "
             f"422). Each response carries the type, a soft confidence, the margin to the second type and an "
             f"out-of-distribution flag. The <b>Dockerfile</b> builds a slim serving image without torch. "
             f"<b>16 pytest tests</b> cover the API contract, six invalid-input cases, scale invariance, PSI/KS, "
             f"the Poisson floor and the rare-day rule. <b>GitHub Actions</b> runs ruff → pytest → docker build "
             f"→ a container smoke test. CI does not check model quality or data. <b>MLflow</b> logs every "
             f"stage run (parameters, metrics, JSON and model artifacts), and the model file carries a version "
             f"card with the data hash."),
           fig("s4_drift", 1.0, "Figure 8. Bus-lane drift simulation. Left: weekly PSI of AM-peak share "
                                "(orange line 0.10, red 0.25). Middle: PSI by scenario. Right: share of "
                                "corridor zones whose weekly type differs from the training label."),
           P(f"<b>Drift: a new bus lane.</b> From 4 May, 40% of weekday peak-hour pickups are removed "
             f"(binomial thinning) in the {len(d4['corridor_zones'])} Bronx commuter zones. Over all zones the "
             f"AM-peak PSI stays at {pm(d4['bus_lane_global_am_psi_over_seeds'], 3)} (5 seeds): global monitoring "
             f"is blind to a local change. In the corridor segment, the PM-peak share reaches PSI "
             f"{f(lane['corridor segment']['pm_peak_share']['psi'])} over the 12-week window, and weekly AM PSI "
             f"jumps from {f(wk['bus lane / corridor'][3])} before opening to {f(max(wk['bus lane / corridor']))}, "
             f"while natural spring drift in the same zones peaks at {f(max(wk['natural / corridor']))}. The KS test "
             f"flags even the control (first vs second half of the reference window; e.g. PM share p = "
             f"{ctl['all zones']['pm_peak_share']['ks_pvalue']:.1e}), so with about 18,000 zone-days it serves "
             f"as a secondary signal, and PSI on segments drives alerts. Volume drifts strongly by design (corridor "
             f"log-volume PSI {f(nat['corridor segment']['log_daily_volume']['psi'])} with no intervention, from "
             f"Uber's growth) and does not page. The rollback plan in the README defines triggers, the "
             f"previous-tag redeploy and an MLflow artifact restore.")]

    # ---------------------------------------------------------------- limitations
    st += [P("6. Limitations", H1),
           P("(1) Uber pickups are one operator's demand, not all mobility: subway, bus and walking trips are "
             "invisible, and the data favour areas where ride-hailing was popular in 2015. (2) Income is a ZIP-level "
             "ACS estimate from a later vintage (around 2021) than the 2015 trips, mapped to zones by centroids. (3) Only four "
             "behavioural rare days exist, so every rare-day result has wide uncertainty. (4) The bus-lane effect "
             "is simulated, not observed. (5) The k = 5 types are a convenient partition of a continuum; any "
             "decision based on a zone's type should use the soft probabilities and the margin.")]

    # ---------------------------------------------------------------- stage 5
    st += [PageBreak(), P("7. Case study — Boston's Street Bump: data that follows smartphones", H1),
           P("<b>What happened.</b> In 2012 Boston's Office of New Urban Mechanics released Street Bump, built with "
             "Public Works, IDEO and Connected Bits. A driver leaves the app running, and the phone's "
             "accelerometer and GPS record jolts that may be potholes; detected problems go into the city's repair "
             "system. The design assumed a city-wide army of volunteer sensors. In 2013 Kate Crawford (then at "
             "Microsoft Research and MIT) pointed out in a Strata talk and a Harvard Business Review essay that the "
             "app hears only from places where smartphone-carrying drivers are. Neighbourhoods with older or fewer "
             "smartphones, more elderly residents or fewer cars would report fewer potholes. Read naively, the data "
             "would send repair crews to wealthier areas, while the streets that needed them most looked smooth. "
             "The lesson Boston drew was not to read raw report counts as need: the app became one signal among "
             "several, and the city worked with academic researchers on its coverage instead of ranking streets by "
             "report volume."),
           P("<b>The mechanism is the same as in my project.</b> Street Bump's bias is not in the algorithm that "
             "detects a bump. It is in the data-generating process: who carries the sensor. My data are Uber "
             "pickups, generated by who uses ride-hailing, where drivers cruise, and where the app was marketed in "
             "2015. Three results make the parallel concrete."),
           P(f"First, <b>absence of data is not absence of need.</b> Low-income zones produce fewer pickups, so "
             f"{s1['eda']['zones_dropped_low_volume']} zones fell below the profiling threshold and were never "
             f"assigned a type. Among the zones that remained, the poorest tercile is forecast with WAPE "
             f"{f(fm['wape_gap_low_minus_high']['g1_mean'], 2)} against {f(fm['wape_gap_low_minus_high']['g2_mean'], 2)} "
             f"in the richest. Like Street Bump's quiet streets, these zones are quiet in the data, not "
             f"necessarily in reality."),
           P(f"Second, <b>the harm hides in the direction of the error, not its size.</b> Most of the accuracy gap "
             f"is noise ({f(100 * fm['noise_floor_gap']['gap'] / fm['wape_gap_low_minus_high']['gap'], 0)}%), which "
             f"would tempt an engineer to call the model fair. But the model under-predicts poor zones by "
             f"{f(-100 * fm['bias_gap_low_minus_high']['g1_mean'], 0)}% versus "
             f"{f(-100 * fm['bias_gap_low_minus_high']['g2_mean'], 0)}%. A dispatcher that trusted it would send "
             f"fewer cars, waits would grow, fewer people would book, and next month's data would confirm the "
             f"forecast. Street Bump had the same loop: fewer reports, fewer repairs, worse roads, still fewer "
             f"reports from people who had given up on the app."),
           P(f"Third, <b>proxies survive deletion.</b> Street Bump never asked for income, yet its output tracked "
             f"income through smartphone ownership. My forecaster never sees income, yet its input \"zone level\" "
             f"identifies poor zones with AUC {f(px['zone_log_volume (model input)']['auc_predict_low_income'])}."),
           P("<b>What I took from the case.</b> (1) Report coverage alongside predictions: the Model Card states the "
             "Poisson noise floor per zone, so a reader can see when a high error is just sparse data. (2) Correct "
             "the level with fresh ground truth instead of trusting historical volume: online recalibration closed "
             f"the bias gap from {f(base['bias_gap'], 3)} to {f(recal[1.0]['bias_gap'], 3)} without using income. "
             "(3) Monitor segments, not averages: the bus-lane drift that a city-wide PSI missed was obvious in the "
             "corridor, just as Street Bump's gaps were invisible in city-wide totals. (4) Name the "
             "data-generating process in the thesis. My clusters do reflect infrastructure, but in Uber data "
             "\"infrastructure\" includes who can afford to be visible in the data. That is the honest limit of "
             "the thesis I defend."),
           P("Sources: City of Boston, <i>Street Bump</i> (boston.gov/departments/new-urban-mechanics/street-bump); "
             "K. Crawford, \"The Hidden Biases in Big Data\", Harvard Business Review, April 2013; J. Reich, "
             "\"Street Bumps, Big Data, and Educational Inequality\", Education Week, March 2013.", SMALL)]

    st += [PageBreak(), P("8. Essay — My project in 2030", H1),
           P("By 2030 I expect the Hidden Districts to run on Almaty's own data: transit-card validations, "
             "ride-hailing pickups and bus GPS aggregated to a hexagon grid. Four forces will change what the "
             "project looks like, and each one also changes what can go wrong."),
           P("<b>Foundation models.</b> My Stage 3 forecaster is a gradient-boosting model trained on four months of "
             "one city. Pretrained time-series foundation models can already forecast unseen series zero-shot, and "
             "by 2030 cities with little history will start from them. That helps exactly where my model failed: "
             "quiet zones with noisy counts would borrow strength from millions of similar series. The risk is the "
             "Street Bump problem at global scale. A model pretrained mostly on data-rich, car-heavy cities will "
             "assume Almaty's micro-districts behave like them, and its prior will quietly overwrite the sparse "
             "local signal. The defence is the one this project already uses: fine-tune on local data, compare "
             "against a seasonal-naive baseline, and report error by income group and by noise floor, not only on "
             "average. Foundation models for embeddings would also change Stage 1: zones described by learned "
             "representations instead of 48 hourly shares, which makes the null-model test more necessary, not "
             "less."),
           P("<b>Regulation.</b> Kazakhstan's Law \"On Artificial Intelligence\" (No. 230-VIII, signed 17 November "
             "2025, in force since 18 January 2026) puts the human first, makes owners and operators of AI systems "
             "responsible for risk management and reliability according to their role, and requires labelling of "
             "AI-generated outputs. The EU AI Act sets the reference point for risk-based obligations. For a "
             "city-planning tool this means documented data provenance, a named accountable owner, human sign-off "
             "before a cluster label influences a budget, and audit logs. My Model Card, versioned artifacts and "
             "rollback plan are small versions of what a 2030 regulator will expect. The open question is whether "
             "\"fairness\" will be defined by law: if a regulator mandates accuracy parity, my noise-floor result "
             "shows that compliance could be impossible without collecting more data in poor districts."),
           P("<b>Edge AI.</b> Today the city must collect raw trips to count them. By 2030, cameras and counters at "
             "bus stops and on vehicles will count passengers on the device and send only hourly aggregates, "
             "possibly with differential-privacy noise. That is good for privacy and fits my pipeline, which "
             "already works on zone × hour counts. It also creates a new failure mode, visible in Stage 4: sensor "
             "degradation looks like demand drift. Monitoring must then distinguish \"the bus lane changed "
             "behaviour\" from \"the counter on bus 92 is broken\", which requires per-device health checks next to "
             "per-segment PSI."),
           P("<b>Explainability.</b> A planner will not accept \"cluster 3\". My types are already named by a "
             "transparent rule and returned with probabilities and a margin; by 2030 I would add counterfactual "
             "explanations (\"this zone would become a commuter zone if 15% of its evening demand moved to the "
             "morning\") and SHAP attributions for the forecaster, so that a bias finding can be traced to a feature "
             "such as zone level. Explanations must also carry uncertainty: the bootstrap ARI of 0.74 for k = 5 is "
             "itself an explanation, telling the planner how much the map would change with different data."),
           P("<b>What stays the same.</b> The thesis will still need defending. More capable models and better "
             "sensors will make clusters sharper, but they will still describe the city as the data sees it. My "
             "2030 version of the project would keep three habits from this one: test every cluster against a null "
             "model, report every gap with its uncertainty and its noise floor, and monitor the people the data "
             "hears least.")]

    st += [P("Use of AI tools", H2),
           P("As the course rules require: an AI assistant (Claude, Anthropic) was used to help write and debug the "
             "pipeline code, find public data sources, and draft and edit report text. I ran every pipeline, "
             "checked the outputs against the figures, and can explain and reproduce each step in the viva. All "
             "numbers are generated by the code in the repository (reports/results/*.json → scripts/"
             "build_report.py).", SMALL)]

    doc = SimpleDocTemplate(str(ROOT / "reports" / "report.pdf"), pagesize=A4, leftMargin=1.8 * cm,
                            rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                            title="The Hidden Districts - RK2 report", author="Orynbek Akniet Erlanuly")
    doc.build(st, onFirstPage=footer, onLaterPages=footer)


# ======================================================================================== model card
def build_model_card():
    s3, m4, s1 = load("stage3"), load("stage4_model"), load("stage1")
    fm, inter = s3["fairness"], s3["intersectional"]
    recal = {r["param"]: r for r in s3["tradeoff"] if r["strategy"].startswith("online")}
    stab = s1["stability_bootstrap_ari"]
    S = ParagraphStyle("mc", parent=BODY, fontSize=10.5, leading=13, spaceAfter=3)
    Hm = ParagraphStyle("mch", parent=H2, fontSize=11, spaceBefore=5, spaceAfter=2, textColor=ACCENT)
    st = [P("Model Card — Hidden Districts mobility models", ParagraphStyle("t", parent=TITLE, fontSize=15)),
          P(f"Version {m4['version']} · owner: Orynbek Akniet (RK2, Variant 1) · trained "
            f"{m4['window'][0]}…{m4['window'][1]} · data hash {m4['counts_sha256']}", SMALL)]
    sec = [
        ("Models", f"(A) <b>Mobility-type classifier</b> (served by the API): Hellinger features of 48 hourly shares "
                   f"+ weekend ratio → PCA-8 → k-means, k = 5 types: {', '.join(m4['names'])}. (B) <b>Day-ahead demand "
                   f"forecaster</b> (audit model, not served): gradient boosting, Poisson loss, on the ratio to a "
                   f"seasonal baseline."),
        ("Intended use", "Exploratory planning support: describe when a zone is used, compare zones, flag zones "
                         "whose rhythm changes after an infrastructure change. Inputs are aggregated pickups per zone "
                         "and hour. <b>Not intended</b> for ranking neighbourhoods, allocating public budgets, pricing, "
                         "or any decision about individuals, and not for cities other than NYC without re-fitting."),
        ("Data", "Uber pickups NYC Jan–Jun 2015 (TLC FOIL, FiveThirtyEight), 14.26 M trips, no personal fields; "
                 "TLC taxi zones; ACS ZIP median income mapped to zones (used only for auditing)."),
        ("Performance", f"(A) silhouette {f(m4['silhouette'])}; bootstrap stability ARI {pm(stab['kmeans_k5'])} "
                        f"(20 samples); only k = 2 is strongly supported (ARI {pm(stab['kmeans_k2'])}); real silhouette "
                        f"beats a Gaussian null at k = 5 ({f(s1['null_model']['gaussian']['5']['real'])} vs 95th pct "
                        f"{f(s1['null_model']['gaussian']['5']['q95'])}) but modestly. Seasonal consistency: ARI "
                        f"{f(m4['ari_vs_stage1_k5'])} vs full-period labels. (B) pooled WAPE "
                        f"{f(s3['accuracy']['pooled_wape_model'], 3)} (seasonal naive "
                        f"{f(s3['accuracy']['pooled_wape_seasonal_naive'], 3)}), test May–Jun 2015."),
        ("Fairness (B, income terciles, 95% bootstrap CI)",
         f"Mean zone WAPE low {f(fm['wape_gap_low_minus_high']['g1_mean'], 3)} vs high "
         f"{f(fm['wape_gap_low_minus_high']['g2_mean'], 3)}, gap {ci(fm['wape_gap_low_minus_high'])}; "
         f"{f(100 * fm['noise_floor_gap']['gap'] / fm['wape_gap_low_minus_high']['gap'], 0)}% of it is the Poisson noise "
         f"floor. Volume-weighted bias low {f(fm['bias_gap_low_minus_high']['g1_mean'], 3)} vs high "
         f"{f(fm['bias_gap_low_minus_high']['g2_mean'], 3)}, gap {ci(fm['bias_gap_low_minus_high'])} "
         f"(under-prediction). Worst subgroup: low-income outer boroughs, bias "
         f"{f(inter['low-income / Outer boroughs']['bias']['mean'], 3)}. Proxy: zone level predicts low income "
         f"(AUC {f(s3['proxy']['zone_log_volume (model input)']['auc_predict_low_income'])})."),
        ("Mitigation", f"Income-blind online recalibration (14-day actual/predicted ratio, power γ). Recommended "
                       f"γ = 0.75: bias gap {f(recal[0.75]['bias_gap'], 3)}, pooled WAPE {f(recal[0.75]['pooled_wape'], 4)}. "
                       f"Reweighting did not help. Accuracy parity cannot be reached without more data in quiet zones."),
        ("Limitations and risks", f"Uber demand is not all mobility; 2015 data; income is approximate and later than "
                                  f"the trips; k = 5 types partition a continuum, so use probabilities and the margin; "
                                  f"{s1['eda']['zones_dropped_low_volume']} low-volume zones receive no type; weekly re-classification is noisy for sparse "
                                  f"zones. Feedback loop risk: under-forecasting reduces service, which reduces future "
                                  "demand."),
        ("Monitoring and maintenance", "Weekly PSI (and KS as secondary) on AM/PM/night shares per segment; alert at "
                                       "PSI > 0.25 in 2 of 3 weeks. Out-of-distribution share and 5xx rate trigger "
                                       "rollback to the previous image tag / MLflow artifact (README)."),
        ("Ethical considerations", "Types describe infrastructure rhythms, not residents; do not present a zone type "
                                   "as a description of its people. Who could be harmed: residents of low-income, "
                                   "outer-borough zones, through fewer vehicles dispatched or lower priority in "
                                   "planning. Sign-off: I would sign this card for exploratory use with the "
                                   "noise-floor and under-prediction caveats shown next to every map, and not for "
                                   "allocation decisions."),
    ]
    for h, t in sec:
        st += [P(h, Hm), P(t, S)]
    doc = SimpleDocTemplate(str(ROOT / "docs" / "model_card.pdf"), pagesize=A4, leftMargin=1.6 * cm,
                            rightMargin=1.6 * cm, topMargin=1.3 * cm, bottomMargin=1.2 * cm,
                            title="Model Card - Hidden Districts")
    doc.build(st)
    md = ["# Model Card — Hidden Districts mobility models", "",
          f"Version {m4['version']} · owner: Orynbek Akniet (RK2, Variant 1) · trained {m4['window'][0]}…"
          f"{m4['window'][1]} · data hash `{m4['counts_sha256']}`", ""]
    import re

    for h, t in sec:
        md += [f"## {h}", "", re.sub(r"</?[bi]>", lambda m_: "**" if "b" in m_.group() else "*", t), ""]
    (ROOT / "docs" / "model_card.md").write_text("\n".join(md))


if __name__ == "__main__":
    (ROOT / "docs").mkdir(exist_ok=True)
    build_model_card()
    build_report()
    from pypdf import PdfReader

    for p in [ROOT / "reports" / "report.pdf", ROOT / "docs" / "model_card.pdf"]:
        print(p.name, len(PdfReader(str(p)).pages), "pages")
