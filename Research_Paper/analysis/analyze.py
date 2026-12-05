"""Statistical analysis + 400-DPI figures for the paper.

Uses ONLY measured predictions already produced by the two training runs:
  base  = base-paper replication: Whisper large-v3 + QLoRA on real clips (run 1)
  ext   = extended model: Whisper large-v3-urdu + QLoRA + Urdu code-mixed labels
          + multi-speaker TTS augmentation + FLEURS replay, + catalogue snapping (run 2)
Run:  .venv/Scripts/python Research_Paper/analysis/analyze.py
Outputs: Research_Paper/analysis/out/*.csv|json  and  Research_Paper/latex/figures/*.png
"""
import json, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, jiwer
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from medtext import norm, text_norm, load_catalogue, Snapper  # noqa: E402

R1 = ROOT / "training/outputs/run1_large-v3_english-names/results"
R2 = ROOT / "training/outputs/run2_large-v3-urdu_medicine-in-urdu/results"
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
FIG = ROOT / "Research_Paper/latex/figures"; FIG.mkdir(parents=True, exist_ok=True)
DB = ROOT / "MedVoice_Annotations_2026-11-16_1253/MedVoice_Annotations_2026-11-16_1253/annotations.db"
RNG = np.random.default_rng(2026); B = 5000; DPI = 400
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 100})
C_BASE, C_EXT, C_ZS = "#4C72B0", "#C44E52", "#8C8C8C"

catalogue = load_catalogue(DB)
snappers = {t: Snapper(catalogue, threshold=t) for t in (60, 65, 70, 75, 80, 85, 90, 95)}
res = {"catalogue_names": len(catalogue)}


# ---------------------------------------------------------------- helpers
def em(p, r): return np.array([norm(str(a)) == norm(str(b)) for a, b in zip(p, r)], float)
def clip_cer(p, r): return np.array([jiwer.cer(text_norm(str(b)) or " ", text_norm(str(a)) or "") for a, b in zip(p, r)])
def corpus(fn, p, r):
    R = [text_norm(str(x)) or "<empty>" for x in r]; P = [text_norm(str(x)) for x in p]
    return fn(R, P)
def boot_ci(x, f=np.mean):
    x = np.asarray(x); idx = RNG.integers(0, len(x), (B, len(x)))
    v = np.array([f(x[i]) for i in idx]); return np.percentile(v, [2.5, 97.5])
def boot_corpus(fn, p, r):
    p, r = np.asarray(p, object), np.asarray(r, object); n = len(p)
    v = [corpus(fn, p[i], r[i]) for i in RNG.integers(0, n, (1000, n))]
    return np.percentile(v, [2.5, 97.5])
def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); n01 = int((~a & b).sum()); n10 = int((a & ~b).sum())
    p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)
def paired_boot_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); idx = RNG.integers(0, len(a), (B, len(a)))
    d = (b[idx] - a[idx]).mean(1); return float((b - a).mean()), np.percentile(d, [2.5, 97.5])
def snap(t, thr=80): return snappers[thr].snap_text(str(t))


# ---------------------------------------------------------------- load predictions
p1 = {"test": pd.read_csv(R1 / "predictions_finetuned_test.csv"), "val": pd.read_csv(R1 / "predictions_finetuned_validation.csv")}
p1zs = pd.read_csv(R1 / "predictions_baseline_test.csv")
p2 = {"test": pd.read_csv(R2 / "predictions_finetuned_real_test.csv"), "val": pd.read_csv(R2 / "predictions_finetuned_real_val.csv")}
p2zs = {"test": pd.read_csv(R2 / "predictions_baseline_real_test.csv"), "val": pd.read_csv(R2 / "predictions_baseline_real_val.csv")}
syn = {k: pd.read_csv(R2 / f"predictions_finetuned_synth_test_{k}.csv") for k in ("name", "sentence")}
synzs = {k: pd.read_csv(R2 / f"predictions_baseline_synth_test_{k}.csv") for k in ("name", "sentence")}
fl, flzs = pd.read_csv(R2 / "predictions_finetuned_fleurs_test.csv"), pd.read_csv(R2 / "predictions_baseline_fleurs_test.csv")
for s in ("test", "val"):   # align base-replication rows to the same clips/order
    p1[s] = p1[s].set_index("file_name").loc[p2[s].file_name].reset_index()
    assert (p1[s].transcription.values == p2[s].transcription.values).all()
p1zs = p1zs.set_index("file_name").loc[p2["test"].file_name].reset_index()

# ---------------------------------------------------------------- audio quality covariates
qa = pd.read_csv(ROOT / "work/audio_qa.csv").set_index("file")
sc = pd.read_csv(ROOT / "work/scored.csv").set_index("file")
def covars(df):
    q = qa.reindex(df.source_file); s = sc.reindex(df.source_file)
    iss = df.audio_issues.fillna("").astype(str)
    return pd.DataFrame({"snr_db": q.snr_db.values, "dur": df.duration.values,
                         "narrowband": iss.str.contains("narrow").values.astype(int),
                         "saturated": iss.str.contains("satur|clip").values.astype(int),
                         "gated": iss.str.contains("gat").values.astype(int),
                         "name_len": df.transcription.map(lambda t: len(norm(t))).values,
                         "verified": (df.verdict == "verified").values.astype(int),
                         "speaker": df.speaker.values})


# ---------------------------------------------------------------- 1. measurement model (annotation reliability)
sc_all = pd.read_csv(ROOT / "work/scored.csv")
v1 = (sc_all.sim >= 0.8).astype(int); v2 = (sc_all.sim_large_v3.fillna(0) >= 0.8).astype(int)
po = float((v1 == v2).mean()); pe = float(v1.mean() * v2.mean() + (1 - v1.mean()) * (1 - v2.mean()))
kappa = (po - pe) / (1 - pe)
rho, rho_p = stats.spearmanr(sc_all.sim, sc_all.label_lp, nan_policy="omit")
rho2, rho2_p = stats.spearmanr(sc_all.sim, sc_all.sim_large_v3, nan_policy="omit")
res["measurement"] = {"clips_scored": len(sc_all), "verdicts": sc_all.verdict.value_counts().to_dict(),
                      "agreement_turbo_vs_large": po, "cohen_kappa": kappa,
                      "spearman_sim_vs_label_logprob": [float(rho), float(rho_p)],
                      "spearman_sim_turbo_vs_large": [float(rho2), float(rho2_p)],
                      "snr_median": float(qa.snr_db.median()), "snr_iqr": qa.snr_db.quantile([.25, .75]).tolist()}

# ---------------------------------------------------------------- 2. sample profile
prof = []
for split in ("train", "validation", "test", "review"):
    d = pd.read_csv(ROOT / f"dataset/{split}/metadata.csv"); c = covars(d)
    prof.append({"sample": f"Real-{split}", "clips": len(d), "hours": d.duration.sum() / 3600, "speakers": d.speaker.nunique(),
                 "names": d.brand_name.nunique(), "dur_mean": d.duration.mean(), "dur_sd": d.duration.std(),
                 "snr_median": np.nanmedian(c.snr_db), "degraded_pct": 100 * ((c.narrowband + c.saturated + c.gated) > 0).mean(),
                 "verified_pct": 100 * c.verified.mean()})
sm = pd.read_csv(ROOT / "training/outputs/run2_large-v3-urdu_medicine-in-urdu/synth_metadata/train/metadata.csv")
st = pd.read_csv(ROOT / "training/outputs/run2_large-v3-urdu_medicine-in-urdu/synth_metadata/test/metadata.csv")
for nm, d in (("Synth-train", sm), ("Synth-test", st)):
    prof.append({"sample": nm, "clips": len(d), "hours": d.duration.sum() / 3600, "speakers": d.voice.nunique(),
                 "names": d.name.nunique(), "dur_mean": d.duration.mean(), "dur_sd": d.duration.std(),
                 "snr_median": np.nan, "degraded_pct": np.nan, "verified_pct": np.nan})
prof = pd.DataFrame(prof); prof.to_csv(OUT / "sample_profile.csv", index=False)
res["overlap_test_train_names"] = int(len(set(pd.read_csv(ROOT / "dataset/test/metadata.csv").brand_name) & set(pd.read_csv(ROOT / "dataset/train/metadata.csv").brand_name)))
st_voices = set(st.voice); res["synth_test_voices_unseen"] = int(len(st_voices - set(sm.voice))); res["synth_test_voices"] = len(st_voices)
res["synth_test_names_unseen"] = int(len(set(st.name) - set(sm.name))); res["synth_test_names"] = int(st.name.nunique())

# screening: normality of paired CER differences, outliers
scr = {}
for s in ("test", "val"):
    d = clip_cer(p2[s].prediction, p2[s].transcription) - clip_cer(p1[s].prediction, p1[s].transcription)
    scr[s] = {"shapiro_W": float(stats.shapiro(d).statistic), "shapiro_p": float(stats.shapiro(d).pvalue),
              "missing_predictions": int(p1[s].prediction.isna().sum() + p2[s].prediction.isna().sum()),
              "cer_gt_1_base": int((clip_cer(p1[s].prediction, p1[s].transcription) > 1).sum()),
              "cer_gt_1_ext": int((clip_cer(p2[s].prediction, p2[s].transcription) > 1).sum())}
res["screening"] = scr

# ---------------------------------------------------------------- 3. main results (base vs extended, every sample)
rows, hyp = [], []
def add(sample, model, n, emv, emci, cer, cerci, wer, werci, ems=None, emsci=None):
    rows.append({"sample": sample, "model": model, "n": n, "exact": emv, "exact_lo": emci[0], "exact_hi": emci[1],
                 "cer": cer, "cer_lo": cerci[0], "cer_hi": cerci[1], "wer": wer, "wer_lo": werci[0], "wer_hi": werci[1],
                 "exact_snap": ems, "exact_snap_lo": None if emsci is None else emsci[0], "exact_snap_hi": None if emsci is None else emsci[1]})
clip = {}
for s, lab in (("test", "S1 Real-test"), ("val", "S2 Real-val")):
    for model, df in (("Base (replication)", p1[s]), ("Extended", p2[s])):
        P, Rf = df.prediction.fillna(""), df.transcription
        e = em(P, Rf); es = em([snap(x) for x in P], Rf)
        clip[(s, model)] = {"em": e, "ems": es, "cer": clip_cer(P, Rf)}
        add(lab, model, len(df), e.mean(), boot_ci(e), corpus(jiwer.cer, P, Rf), boot_corpus(jiwer.cer, P, Rf),
            corpus(jiwer.wer, P, Rf), boot_corpus(jiwer.wer, P, Rf), es.mean(), boot_ci(es))
    zs = p1zs if s == "test" else None
    if zs is not None:
        P = zs.prediction.fillna(""); e = em(P, zs.transcription); es = em([snap(x) for x in P], zs.transcription)
        clip[(s, "ZS large-v3")] = {"em": e, "ems": es}
        add(lab, "Zero-shot large-v3", len(zs), e.mean(), boot_ci(e), corpus(jiwer.cer, P, zs.transcription), boot_corpus(jiwer.cer, P, zs.transcription),
            corpus(jiwer.wer, P, zs.transcription), boot_corpus(jiwer.wer, P, zs.transcription), es.mean(), boot_ci(es))
    zs = p2zs[s]; P = zs.prediction.fillna(""); e = em(P, zs.transcription)
    add(lab, "Zero-shot large-v3-urdu", len(zs), e.mean(), boot_ci(e), corpus(jiwer.cer, P, zs.transcription), boot_corpus(jiwer.cer, P, zs.transcription),
        corpus(jiwer.wer, P, zs.transcription), boot_corpus(jiwer.wer, P, zs.transcription))
for k, lab in (("name", "S3 Synth-name (unseen voices)"), ("sentence", "S4 Synth-sentence (Urdu context)")):
    for model, df in (("Zero-shot large-v3-urdu", synzs[k]), ("Extended", syn[k])):
        P, Rf = df.prediction.fillna(""), df.transcription
        if k == "name":
            e = em(P, Rf); es = em([snap(x) for x in P], Rf)
        else:
            e = np.array([norm(n) in norm(str(p)) for n, p in zip(df["name"], P)], float)
            es = np.array([norm(n) in norm(snap(p)) for n, p in zip(df["name"], P)], float)
        clip[(k, model)] = {"em": e, "ems": es}
        add(lab, model, len(df), e.mean(), boot_ci(e), corpus(jiwer.cer, P, Rf), boot_corpus(jiwer.cer, P, Rf),
            corpus(jiwer.wer, P, Rf), boot_corpus(jiwer.wer, P, Rf), es.mean(), boot_ci(es))
for model, df in (("Zero-shot large-v3-urdu", flzs), ("Extended", fl)):
    P, Rf = df.prediction.fillna(""), df.transcription
    add("S5 FLEURS-ur (general Urdu)", model, len(df), np.nan, (np.nan, np.nan), corpus(jiwer.cer, P, Rf), boot_corpus(jiwer.cer, P, Rf),
        corpus(jiwer.wer, P, Rf), boot_corpus(jiwer.wer, P, Rf))
main = pd.DataFrame(rows); main.to_csv(OUT / "main_results.csv", index=False)

# ---------------------------------------------------------------- 4. hypothesis tests
def H(hid, text, test, stat, p, effect, ci, supported):
    hyp.append({"H": hid, "hypothesis": text, "test": test, "statistic": stat, "p": p, "effect": effect, "ci": ci, "supported": supported})
a, b = clip[("test", "ZS large-v3")]["em"], clip[("test", "Base (replication)")]["em"]
n01, n10, p = mcnemar(a, b); d, ci = paired_boot_diff(a, b)
H("H1", "QLoRA adaptation (base-paper method) improves exact name accuracy over zero-shot Whisper", "McNemar exact (S1)", f"{n01}/{n10}", p, d, ci, p < .05 and d > 0)
for s, lab in (("test", "S1"), ("val", "S2")):
    a, b = clip[(s, "Base (replication)")]["em"], clip[(s, "Extended")]["em"]
    n01, n10, p = mcnemar(a, b); d, ci = paired_boot_diff(a, b)
    H(f"H2{'a' if s=='test' else 'b'}", f"Extended > base replication, raw exact match ({lab})", f"McNemar exact ({lab})", f"{n01}/{n10}", p, d, ci, p < .05 and d > 0)
    a, b = clip[(s, "Base (replication)")]["cer"], clip[(s, "Extended")]["cer"]
    w = stats.wilcoxon(a, b, zero_method="zsplit"); d, ci = paired_boot_diff(a, b)
    H(f"H2{'c' if s=='test' else 'd'}", f"Extended has lower per-clip CER than base replication ({lab})", f"Wilcoxon signed-rank ({lab})", f"W={w.statistic:.0f}", float(w.pvalue), d, ci, w.pvalue < .05 and d < 0)
for s, lab in (("test", "S1"), ("val", "S2")):
    for model in ("Base (replication)", "Extended"):
        a, b = clip[(s, model)]["em"], clip[(s, model)]["ems"]
        n01, n10, p = mcnemar(a, b); d, ci = paired_boot_diff(a, b)
        H(f"H3-{lab}-{'base' if model.startswith('Base') else 'ext'}", f"Catalogue snapping raises exact match ({model}, {lab})", f"McNemar exact ({lab})", f"{n01}/{n10}", p, d, ci, p < .05 and d > 0)
for s, lab in (("test", "S1"), ("val", "S2")):
    a, b = clip[(s, "Base (replication)")]["ems"], clip[(s, "Extended")]["ems"]
    n01, n10, p = mcnemar(a, b); d, ci = paired_boot_diff(a, b)
    H(f"H2{'e' if s=='test' else 'f'}", f"Extended+snap > base replication+snap ({lab})", f"McNemar exact ({lab})", f"{n01}/{n10}", p, d, ci, p < .05 and d > 0)
for k, lab in (("name", "S3"), ("sentence", "S4")):
    a, b = clip[(k, "Zero-shot large-v3-urdu")]["em"], clip[(k, "Extended")]["em"]
    n01, n10, p = mcnemar(a, b); d, ci = paired_boot_diff(a, b)
    H(f"H4{'a' if k=='name' else 'b'}", f"Extended recognises unseen names from unseen voices ({lab}) better than zero-shot", f"McNemar exact ({lab})", f"{n01}/{n10}", p, d, ci, p < .05 and d > 0)
# H5 non-inferiority on FLEURS: paired bootstrap of corpus WER difference, margin +1.0 WER point
fz, ff = flzs.set_index("transcription"), fl.set_index("transcription")
P0, P1, Rf = flzs.prediction.fillna("").values, fl.prediction.fillna("").values, flzs.transcription.values
assert (fl.transcription.values == Rf).all()
diffs = []
for i in RNG.integers(0, len(Rf), (1000, len(Rf))):
    diffs.append(corpus(jiwer.wer, P1[i], Rf[i]) - corpus(jiwer.wer, P0[i], Rf[i]))
dw = corpus(jiwer.wer, P1, Rf) - corpus(jiwer.wer, P0, Rf); ci = np.percentile(diffs, [2.5, 97.5])
H("H5", "Replay preserves general Urdu: extended WER not worse than zero-shot by >1 point (FLEURS)", "Paired bootstrap non-inferiority (S5)",
  f"dWER={dw*100:.2f}pt", float(np.mean(np.array(diffs) >= 0.01)), dw, ci, ci[1] < 0.01)

# ---------------------------------------------------------------- 5. structural model (GEE logistic, clustered by speaker)
import statsmodels.api as sm_
import statsmodels.formula.api as smf
long = []
for s in ("test", "val"):
    cv = covars(p2[s])
    for model, flag in (("Base (replication)", 0), ("Extended", 1)):
        d = cv.copy(); d["correct"] = clip[(s, model)]["em"]; d["correct_snap"] = clip[(s, model)]["ems"]
        d["extended"] = flag; d["clip"] = s + p2[s].file_name.values; long.append(d)
long = pd.concat(long, ignore_index=True)
long["degraded"] = ((long.narrowband + long.saturated + long.gated) > 0).astype(int)
long["snr_z"] = (long.snr_db - long.snr_db.mean()) / long.snr_db.std()
long["dur_z"] = (long.dur - long.dur.mean()) / long.dur.std()
long["len_z"] = (long.name_len - long.name_len.mean()) / long.name_len.std()
long["snr_z"] = long.snr_z.fillna(0)
struct = {}
for dv in ("correct", "correct_snap"):
    m = smf.gee(f"{dv} ~ extended + degraded + extended:degraded + snr_z + dur_z + len_z", "speaker", long,
                family=sm_.families.Binomial(), cov_struct=sm_.cov_struct.Exchangeable()).fit()
    tab = pd.DataFrame({"coef": m.params, "se": m.bse, "z": m.tvalues, "p": m.pvalues,
                        "OR": np.exp(m.params), "OR_lo": np.exp(m.conf_int()[0]), "OR_hi": np.exp(m.conf_int()[1])})
    tab.to_csv(OUT / f"structural_{dv}.csv"); struct[dv] = tab
    pr = m.predict(long); struct[dv + "_acc"] = float(((pr > 0.5) == long[dv]).mean())
res["structural_n_obs"] = len(long); res["structural_n_speakers"] = int(long.speaker.nunique())
res["degraded_share_S1S2"] = float(long[long.extended == 0].degraded.mean())
q = struct["correct_snap"]
H("H6", "Degraded recordings (narrowband/saturated/gated) lower recognition odds", "GEE logistic, degraded coef (snapped DV)",
  f"OR={q.loc['degraded','OR']:.2f}", float(q.loc["degraded", "p"]), float(q.loc["degraded", "coef"]),
  [float(q.loc["degraded", "OR_lo"]), float(q.loc["degraded", "OR_hi"])], q.loc["degraded", "p"] < .05 and q.loc["degraded", "coef"] < 0)
hyp = pd.DataFrame(hyp); hyp.to_csv(OUT / "hypotheses.csv", index=False)

# a-priori style power for McNemar at n=210 paired clips (S1+S2), Connor (1987) approximation
def mcnemar_power(n, p10, p01, alpha=.05):
    pd_ = p10 + p01; delta = abs(p10 - p01); za = stats.norm.ppf(1 - alpha / 2)
    z = (delta * np.sqrt(n) - za * np.sqrt(pd_)) / np.sqrt(pd_ - delta ** 2); return float(stats.norm.cdf(z))
res["power"] = {f"n{n}_diff{int(dd*100)}": mcnemar_power(n, 0.05, 0.05 + dd) for n in (105, 210) for dd in (0.10, 0.15, 0.20)}

# ---------------------------------------------------------------- 6. robustness
rob = []
def rob_add(variant, comp, s, e, n): rob.append({"variant": variant, "component_changed": comp, "sample": s, "exact": float(np.mean(e)), "lo": boot_ci(e)[0], "hi": boot_ci(e)[1], "n": n})
for s, lab in (("test", "S1"), ("val", "S2")):
    E, Bm = p2[s], p1[s]
    rob_add("V0 Extended full (snap@80)", "-", lab, clip[(s, "Extended")]["ems"], len(E))
    rob_add("V1 -snapping", "snapping removed", lab, clip[(s, "Extended")]["em"], len(E))
    rob_add("V2 -Urdu base/labels/TTS/replay (= base +snap)", "training recipe removed", lab, clip[(s, "Base (replication)")]["ems"], len(E))
    rob_add("V3 -all extensions (= base replication)", "all removed", lab, clip[(s, "Base (replication)")]["em"], len(E))
    cv = covars(E); keep = cv.verified.values == 1
    rob_add("V4 verified-label subsample", "subsample", lab, clip[(s, "Extended")]["ems"][keep], int(keep.sum()))
    keep = ((cv.narrowband + cv.saturated + cv.gated) == 0).values
    rob_add("V5 clean-audio subsample", "subsample", lab, clip[(s, "Extended")]["ems"][keep], int(keep.sum()))
    rob_add("V5b clean-audio subsample (base)", "subsample", lab, clip[(s, "Base (replication)")]["ems"][keep], int(keep.sum()))
rob = pd.DataFrame(rob); rob.to_csv(OUT / "robustness.csv", index=False)

sweep = []
for thr, sn in snappers.items():
    for s, lab in (("test", "S1"), ("val", "S2")):
        for model, df in (("Base (replication)", p1[s]), ("Extended", p2[s])):
            P = df.prediction.fillna(""); raw = em(P, df.transcription); sp = np.array([sn.snap_text(str(x)) for x in P])
            es = em(sp, df.transcription)
            sweep.append({"threshold": thr, "sample": lab, "model": model, "exact": es.mean(),
                          "missnap": float(((raw == 1) & (es == 0)).mean()), "rescued": float(((raw == 0) & (es == 1)).mean())})
    P = syn["name"].prediction.fillna(""); raw = em(P, syn["name"].transcription); es = em([sn.snap_text(str(x)) for x in P], syn["name"].transcription)
    sweep.append({"threshold": thr, "sample": "S3", "model": "Extended", "exact": es.mean(), "missnap": float(((raw == 1) & (es == 0)).mean()), "rescued": float(((raw == 0) & (es == 1)).mean())})
sweep = pd.DataFrame(sweep); sweep.to_csv(OUT / "snap_threshold_sweep.csv", index=False)

# leave-one-speaker-out (S1+S2 pooled, snapped): range of the extended-minus-base gain
pool = long.copy()
loso = []
for spk in pool.speaker.unique():
    d = pool[pool.speaker != spk]
    loso.append(d[d.extended == 1].correct_snap.mean() - d[d.extended == 0].correct_snap.mean())
res["loso_gain_snapped"] = {"min": float(np.min(loso)), "max": float(np.max(loso)), "mean": float(np.mean(loso))}
# alternative specification: case-sensitive exact match
cs = {f"{s}_{m}": float(np.mean([str(a).strip(" ۔.") == str(b).strip() for a, b in zip(df.prediction.fillna(""), df.transcription)]))
      for s in ("test", "val") for m, df in (("base", p1[s]), ("ext", p2[s]))}
res["case_sensitive_exact"] = cs

# per-speaker (pseudonymised)
ps = []
for s in ("test", "val"):
    for model in ("Base (replication)", "Extended"):
        d = pd.DataFrame({"speaker": p2[s].speaker, "em": clip[(s, model)]["em"], "ems": clip[(s, model)]["ems"]}); d["model"] = model; ps.append(d)
ps = pd.concat(ps); order = ps[ps.model == "Extended"].groupby("speaker").size().sort_values(ascending=False).index
pseudo = {spk: f"S{i+1:02d}" for i, spk in enumerate(order)}
ps["sid"] = ps.speaker.map(pseudo)
pst = ps.groupby(["sid", "model"]).agg(n=("em", "size"), exact=("em", "mean"), exact_snap=("ems", "mean")).reset_index()
pst.to_csv(OUT / "per_speaker.csv", index=False)
deg_spk = {}
for spk in order:
    c = long[(long.speaker == spk) & (long.extended == 0)]; deg_spk[pseudo[spk]] = float(c.degraded.mean())
res["speaker_degraded_share"] = deg_spk

# training curves
lh1, lh2 = pd.read_csv(R1 / "log_history.csv"), pd.read_csv(R2 / "log_history.csv")
e1, e2 = lh1.dropna(subset=["eval_cer"]), lh2.dropna(subset=["eval_cer"])
res["train_curve"] = {"base": e1[["step", "eval_cer", "eval_exact_match"]].to_dict("list"), "ext": e2[["step", "eval_cer", "eval_exact_match"]].to_dict("list")}

json.dump(res, open(OUT / "summary.json", "w"), indent=2, default=float)

# ================================================================= FIGURES (400 DPI)
def save(fig, name): fig.tight_layout(); fig.savefig(FIG / name, dpi=DPI, bbox_inches="tight"); plt.close(fig)

# Fig: S1/S2 exact match raw & snapped, base vs extended (+zero-shot)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, lab in zip(axs, ("S1 Real-test", "S2 Real-val")):
    m = main[main["sample"] == lab].set_index("model")
    models = [x for x in ("Zero-shot large-v3", "Zero-shot large-v3-urdu", "Base (replication)", "Extended") if x in m.index]
    x = np.arange(len(models)); w = 0.38
    for j, (col, lo, hi, nm, hatch) in enumerate((("exact", "exact_lo", "exact_hi", "raw", ""), ("exact_snap", "exact_snap_lo", "exact_snap_hi", "+ catalogue snapping", "//"))):
        v = m.loc[models, col].astype(float).values; l = m.loc[models, lo].astype(float).values; h = m.loc[models, hi].astype(float).values
        cols = [C_ZS if mm.startswith("Zero") else (C_BASE if mm.startswith("Base") else C_EXT) for mm in models]
        ax.bar(x + (j - .5) * w, np.nan_to_num(v) * 100, w, color=cols, alpha=1 if j == 0 else .55, hatch=hatch, edgecolor="k", lw=.4,
               yerr=[np.nan_to_num(v - l) * 100, np.nan_to_num(h - v) * 100], capsize=2, error_kw={"lw": .6}, label=nm)
        for xi, vi in zip(x + (j - .5) * w, v):
            if not np.isnan(vi): ax.text(xi, vi * 100 + 6, f"{vi*100:.0f}", ha="center", fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels([mm.replace("Zero-shot ", "ZS\n").replace(" (replication)", "\n(replication)") for mm in models])
    ax.set_title(lab); ax.set_ylim(0, 100); ax.grid(axis="y", lw=.3)
axs[0].set_ylabel("Exact name match (%)"); axs[1].legend(loc="upper left", frameon=False)
save(fig, "fig_real_exact.png")

# Fig: extended vs zero-shot on S3/S4/S5
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
for ax, lab, col, yl in ((axs[0], "S3 Synth-name (unseen voices)", "exact", "Exact / name acc. (%)"),
                         (axs[1], "S4 Synth-sentence (Urdu context)", "exact", "Name accuracy (%)"),
                         (axs[2], "S5 FLEURS-ur (general Urdu)", "wer", "WER (%)")):
    m = main[main["sample"] == lab].set_index("model")
    cats = ["Zero-shot large-v3-urdu", "Extended"]
    vals = [m.loc[c, col] * 100 for c in cats]; lo = [m.loc[c, col + "_lo"] * 100 for c in cats]; hi = [m.loc[c, col + "_hi"] * 100 for c in cats]
    bars = [vals[0], vals[1]]; labels = ["Zero-shot", "Extended"]; colors = [C_ZS, C_EXT]
    if col == "exact":
        bars.append(m.loc["Extended", "exact_snap"] * 100); labels.append("Ext.+snap"); colors.append(C_EXT)
        lo.append(m.loc["Extended", "exact_snap_lo"] * 100); hi.append(m.loc["Extended", "exact_snap_hi"] * 100)
    ax.bar(range(len(bars)), bars, color=colors, edgecolor="k", lw=.4, alpha=.9,
           yerr=[np.array(bars) - np.array(lo), np.array(hi) - np.array(bars)], capsize=2, error_kw={"lw": .6})
    for i, v in enumerate(bars): ax.text(i, v + 2, f"{v:.1f}", ha="center", fontsize=6)
    ax.set_xticks(range(len(bars))); ax.set_xticklabels(labels); ax.set_title(lab.split(" (")[0] + "\n(" + lab.split(" (")[1], fontsize=7)
    ax.set_ylabel(yl); ax.grid(axis="y", lw=.3); ax.set_ylim(0, max(bars) * 1.25 + 5)
save(fig, "fig_synth_fleurs.png")

# Fig: per-speaker
fig, ax = plt.subplots(figsize=(7.0, 2.3))
sids = sorted(pst.sid.unique()); x = np.arange(len(sids))
for j, (model, c) in enumerate((("Base (replication)", C_BASE), ("Extended", C_EXT))):
    d = pst[pst.model == model].set_index("sid").reindex(sids)
    ax.bar(x + (j - .5) * .38, d.exact_snap * 100, .38, color=c, edgecolor="k", lw=.4, label=f"{model} + snap")
    ax.scatter(x + (j - .5) * .38, d.exact * 100, marker="_", color="k", s=40, lw=1, zorder=3, label="raw" if j == 0 else None)
n = pst[pst.model == "Extended"].set_index("sid").reindex(sids).n
ax.set_xticks(x); ax.set_xticklabels([f"{s}\n(n={k})" + ("*" if deg_spk.get(s, 0) > .5 else "") for s, k in zip(sids, n)], fontsize=6)
ax.set_ylabel("Exact match, S1+S2 (%)"); ax.legend(frameon=False, ncol=3, loc="upper right"); ax.grid(axis="y", lw=.3); ax.set_ylim(0, 115)
save(fig, "fig_per_speaker.png")

# Fig: training curves
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
axs[0].plot(e1.step, e1.eval_cer * 100, "o-", ms=3, color=C_BASE, label="Base replication (val CER)")
axs[0].plot(e2.step, e2.eval_cer * 100, "s-", ms=3, color=C_EXT, label="Extended (val CER)")
axs[0].set_xlabel("Optimiser step"); axs[0].set_ylabel("Validation CER (%)"); axs[0].legend(frameon=False); axs[0].grid(lw=.3)
axs[1].plot(e1.step, e1.eval_exact_match * 100, "o-", ms=3, color=C_BASE, label="Base replication")
axs[1].plot(e2.step, e2.eval_exact_match * 100, "s-", ms=3, color=C_EXT, label="Extended")
axs[1].set_xlabel("Optimiser step"); axs[1].set_ylabel("Validation exact match (%)"); axs[1].legend(frameon=False); axs[1].grid(lw=.3)
save(fig, "fig_training_curves.png")

# Fig: robustness (variants) + threshold sweep
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
rv = rob[rob["sample"] == "S1"].reset_index(drop=True); rv2 = rob[rob["sample"] == "S2"].reset_index(drop=True)
y = np.arange(len(rv))
for off, d, c, nm in ((-.18, rv, C_EXT, "S1"), (.18, rv2, C_BASE, "S2")):
    axs[0].errorbar(d.exact * 100, y + off, xerr=[(d.exact - d.lo) * 100, (d.hi - d.exact) * 100], fmt="o", ms=3, color=c, capsize=2, lw=.7, label=nm)
axs[0].set_yticks(y); axs[0].set_yticklabels([v.split(" ", 1)[0] + " " + v.split(" ", 1)[1][:34] for v in rv.variant], fontsize=6)
axs[0].invert_yaxis(); axs[0].set_xlabel("Exact name match (%) with 95% CI"); axs[0].grid(axis="x", lw=.3); axs[0].legend(frameon=False, loc="lower right")
for (model, smp), c, ls in ((("Extended", "S1"), C_EXT, "-"), (("Base (replication)", "S1"), C_BASE, "-"), (("Extended", "S3"), C_EXT, ":")):
    d = sweep[(sweep.model == model) & (sweep["sample"] == smp)]
    axs[1].plot(d.threshold, d.exact * 100, ls, marker="o", ms=3, color=c, label=f"{model.split(' ')[0]} {smp} exact")
    axs[1].plot(d.threshold, d.missnap * 100, ls, marker="x", ms=3, color=c, alpha=.5, label=f"{model.split(' ')[0]} {smp} mis-snap")
axs[1].axvline(80, color="k", lw=.5, ls="--"); axs[1].set_xlabel("Snapping similarity threshold"); axs[1].set_ylabel("%")
axs[1].legend(frameon=False, fontsize=5.5, ncol=2); axs[1].grid(lw=.3)
save(fig, "fig_robustness.png")

# Fig: accuracy by audio condition
fig, ax = plt.subplots(figsize=(3.4, 2.2))
g = long.groupby(["degraded", "extended"]).correct_snap.agg(["mean", "size"]).reset_index()
for j, (flag, c, nm) in enumerate(((0, C_BASE, "Base + snap"), (1, C_EXT, "Extended + snap"))):
    d = g[g.extended == flag]
    ax.bar(np.arange(2) + (j - .5) * .38, d["mean"] * 100, .38, color=c, edgecolor="k", lw=.4, label=nm)
    for xi, (mv, nn) in zip(np.arange(2) + (j - .5) * .38, zip(d["mean"], d["size"])): ax.text(xi, mv * 100 + 2, f"{mv*100:.0f}", ha="center", fontsize=6)
ax.set_xticks([0, 1]); ax.set_xticklabels([f"Clean audio (n={int(g[(g.degraded==0)&(g.extended==0)]['size'].iloc[0])})", f"Degraded audio (n={int(g[(g.degraded==1)&(g.extended==0)]['size'].iloc[0])})"])
ax.set_ylabel("Exact match, S1+S2 (%)"); ax.legend(frameon=False); ax.grid(axis="y", lw=.3); ax.set_ylim(0, 100)
save(fig, "fig_audio_condition.png")

print(main.round(3).to_string()); print(hyp.round(4).to_string()); print(rob.round(3).to_string())
for k, v in struct.items(): print(k, v if not isinstance(v, pd.DataFrame) else "\n" + v.round(3).to_string())
print(json.dumps({k: res[k] for k in ("measurement", "screening", "power", "loso_gain_snapped", "case_sensitive_exact", "overlap_test_train_names",
                                      "synth_test_voices_unseen", "synth_test_voices", "synth_test_names_unseen", "synth_test_names", "degraded_share_S1S2", "speaker_degraded_share")}, indent=1, default=float))
print(prof.round(2).to_string())
print(sweep[sweep["sample"] != "S2"].round(3).to_string())
