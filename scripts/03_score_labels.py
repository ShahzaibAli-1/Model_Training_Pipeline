"""Step 3 - decide, for every clip, whether the audio really says its label,
and build the spoken-form transcript.

Inputs : work/asr_raw.jsonl (step 2), work/audio_qa.csv (step 1), manifest.csv
Output : work/scored.csv

Per window, the free Whisper hypothesis is split into words and assigned to the
window's clips with a monotonic DP that maximises fuzzy similarity (order is
preserved, so a clip can only take words between its neighbours').
"""
import csv, json, re, unicodedata
from pathlib import Path
from collections import defaultdict
import numpy as np, jellyfish
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "MedVoice_Annotations_2026-11-16_1253" / "MedVoice_Annotations_2026-11-16_1253"
WORK = ROOT / "work"

FORM_WORDS = r"(Tablets?|Capsules?|Caps|Syrup|Injection|Suspension|Drops|Cream|Gel)"
KEEP_UPPER = {"DS", "XR", "SR", "XL", "LA", "MR", "IV", "ORS", "HCL", "CR", "ER", "OD", "MAX", "ODT", "MG", "ML", "BMT", "WFI", "DPCA", "CAPD", "RL", "D3"}


# ---------------------------------------------------------------- text helpers
def clean_label(s: str) -> str:
    """DB brand string -> spoken/written transcript form."""
    s = unicodedata.normalize("NFKC", s).replace("�", " ")
    s = re.sub(r"\([^)]*\)", " ", s)          # balanced parentheticals: (NUKIK), (WHO Formulation)
    s = re.sub(r"\(.*$", " ", s)              # unbalanced '(' -> scraping junk to end of string
    s = re.sub(r"[*\"]+", " ", s)
    s = re.sub(r"\s*[+&/,]\s*$", " ", s.strip())     # dangling + & / ,
    s = re.sub(r"\s+for$", "", s.strip(), flags=re.I)  # 'Acetaget for' (… for injection)
    s = re.sub(r"(?<=[a-z])(?=" + FORM_WORDS + r"\b)", " ", s)   # BlicorTablet -> Blicor Tablet
    s = re.sub(r"(?<=\d)(?=" + FORM_WORDS + r"\b)", " ", s)       # 2Tablet -> 2 Tablet
    s = re.sub(r"(?<=[a-z])(?=\d)", " ", s)                       # Abaxil5mg -> Abaxil 5mg
    s = re.sub(r"(?<=[A-Za-z])(?=\d+(mg|ml|g)\b)", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -.,")
    out = []
    for w in s.split(" "):
        parts = re.split(r"([-.])", w)
        fixed = []
        for p in parts:
            if p.isalpha() and p.isupper() and len(p) >= 4 and p not in KEEP_UPPER:
                p = p.capitalize()
            fixed.append(p)
        out.append("".join(fixed))
    return " ".join(out)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def phon(s):
    ws = re.findall(r"[a-z]+|\d+", s.lower())
    return "".join(jellyfish.metaphone(w) if w.isalpha() else w for w in ws)


def sim(a, b):
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    r = fuzz.ratio(na, nb) / 100
    pa, pb = phon(a), phon(b)
    p = fuzz.ratio(pa, pb) / 100 if pa and pb else 0
    return max(r, 0.9 * p)


WORDRE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'%./-]*")


def assign_words(win_hyp, labels, maxw=6):
    words = WORDRE.findall(win_hyp)
    W, L = len(words), len(labels)
    NEG = -1e9
    dp = np.full((W + 1, L + 1), NEG); dp[0, 0] = 0
    bp = {}
    for i in range(W + 1):
        for c in range(L + 1):
            if dp[i, c] == NEG:
                continue
            if i < W and dp[i + 1, c] < dp[i, c] - 0.05:          # skip a word (hallucination / filler)
                dp[i + 1, c] = dp[i, c] - 0.05; bp[(i + 1, c)] = (i, c, None)
            if c < L:
                if dp[i, c + 1] < dp[i, c]:                          # clip gets no words
                    dp[i, c + 1] = dp[i, c]; bp[(i, c + 1)] = (i, c, (i, i))
                for j in range(i + 1, min(W, i + maxw) + 1):
                    v = dp[i, c] + sim(" ".join(words[i:j]), labels[c])
                    if v > dp[j, c + 1]:
                        dp[j, c + 1] = v; bp[(j, c + 1)] = (i, c, (i, j))
    out = [""] * L
    i, c = W, L
    while (i, c) != (0, 0):
        pi, pc, rng = bp[(i, c)]
        if rng is not None and pc != c:
            out[pc] = " ".join(words[rng[0]:rng[1]])
        i, c = pi, pc
    return out


def best_prefix(clean, hyp):
    """Keep only as many label words as the speaker evidently said."""
    ws = clean.split(" ")
    if not hyp or len(ws) == 1:
        return clean, (sim(hyp, clean) if hyp else 0.0)
    best, bs = clean, -1
    for k in range(1, len(ws) + 1):
        cand = " ".join(ws[:k]); s = sim(hyp, cand)
        if s >= bs - 1e-9:
            best, bs = cand, s
    return best, bs


# ---------------------------------------------------------------- main
def main():
    man = {r["file"]: r for r in csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8-sig"))}
    qa = {r["file"]: r for r in csv.DictReader(open(WORK / "audio_qa.csv", encoding="utf-8"))}
    def load(name):
        p = WORK / name
        recs = [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []
        byw = defaultdict(list)
        for r in recs:
            byw[r["window"]].append(r)
        for w, rs in byw.items():
            hy = assign_words(rs[0]["win_hyp"], [clean_label(r["brand"]) for r in rs])
            for r, h in zip(rs, hy):
                r["hyp_dp"] = h
        return recs

    recs = load("asr_raw.jsonl")
    p2 = {r["file"]: r for r in load("asr_pass2.jsonl")}   # sparser re-check of non-verified clips

    def evidence(r, clean):
        text, s_text = best_prefix(clean, r["hyp_dp"])
        s_core = sim(r["hyp_dp"], clean.split(" ")[0]) if r["hyp_dp"] else 0.0
        return text, max(s_text, s_core * 0.95)

    big_hyps = defaultdict(list)   # from work/remote/stt_check.py run on the GPU box
    for fn in ("stt_large_v3.jsonl", "stt_large_v3_prompted.jsonl"):
        if (WORK / fn).exists():
            for l in open(WORK / fn, encoding="utf-8"):
                j = json.loads(l)
                big_hyps[j["file"]].append(re.sub(r"[۔.?!,]+$", "", (j.get("text") or "").strip()))

    rows = []
    for r in recs:
        m, q = man[r["file"]], qa[r["file"]]
        clean = clean_label(r["brand"])
        text, s = evidence(r, clean)
        lp, hyp = r["label_lp"], r["hyp_dp"]
        gen_text, said_generic = "", False
        r2 = p2.get(r["file"])
        if r2:
            t2, s2 = evidence(r2, clean)
            if s2 > s: text, s, hyp = t2, s2, r2["hyp_dp"]
            elif not hyp: hyp = r2["hyp_dp"]
            lp = max(lp, r2["label_lp"])
            # did the speaker read the GENERIC name instead of the brand?
            g = clean_label(m["generic_name"]) if m["generic_name"].strip() else ""
            if g and norm(g) != norm(clean):
                sg = max(sim(r2["hyp_dp"], g), sim(r["hyp_dp"], g)) if (r2["hyp_dp"] or r["hyp_dp"]) else 0.0
                glp = r2["generic_lp"]
                if (glp > lp + 1.0 and glp >= -2.5 and sg >= 0.65) or (sg >= 0.75 and sg > s + 0.15 and glp > lp):
                    said_generic, gen_text = True, g
        # ---- label verdict
        if said_generic:
            verdict, text = "said_generic", gen_text
        elif (s >= 0.80 and lp >= -5.0) or lp >= -1.0 or (s >= 0.60 and lp >= -2.5):
            verdict = "verified"
        elif (s >= 0.60 and lp >= -4.5) or lp >= -2.5:
            verdict = "probable"
        else:
            verdict = "mismatch"
        # ---- cross-check with full large-v3 on the GPU server (each clip transcribed alone,
        #      plain + neutral-context prompt, original + cleaned audio)
        big = [h for h in big_hyps.get(r["file"], []) if h]
        s_big = max([max(best_prefix(clean, h)[1], sim(h, clean.split(" ")[0]) * 0.95) for h in big], default=0.0)
        if big_hyps:
            if verdict == "mismatch" and s_big >= 0.75 and s >= 0.55:
                verdict = "probable"            # two independent models hear the label
            elif verdict in ("verified", "probable") and s < 0.6 and s_big < 0.5:
                verdict = "probable" if verdict == "verified" and lp >= -1.0 else "mismatch"
        r["hyp_dp"] = hyp
        r["s_big"], r["big"] = s_big, " | ".join(dict.fromkeys(h.strip() for h in big))
        # ---- audio verdict
        issues = []
        if float(q["speech_dur"] or 0) < 0.15: issues.append("no_speech")
        if int(q["truncated"] or 0): issues.append("truncated_at_5s")
        if float(q["snr_db"] or 0) < 10: issues.append("low_snr")
        if float(q["speech_rms_db"] or -200) < -55: issues.append("very_quiet")
        if float(q["noise_db"] or 0) <= -150: issues.append("noise_gated")
        if float(q["peak_db"] or -200) > -0.3: issues.append("saturated")
        rows.append(dict(file=r["file"], doctor=m["doctor"], brand_name=r["brand"], clean_label=clean,
                         text=text if verdict != "mismatch" else clean,
                         asr_hyp=r["hyp_dp"], sim=round(s, 3), label_lp=round(lp, 3),
                         large_v3_hyp=r["big"], sim_large_v3=round(r["s_big"], 3),
                         label_minp=round(r["label_minp"], 4), verdict=verdict,
                         audio_issues=";".join(issues), dur=q["dur"], snr_db=q["snr_db"],
                         generic_name=m["generic_name"], strength=m["strength"], dosage_form=m["dosage_form"],
                         manufacturer=m["manufacturer"], annotation_id=m["annotation_id"]))
    with open(WORK / "scored.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(Counter(r["verdict"] for r in rows))


if __name__ == "__main__":
    main()
