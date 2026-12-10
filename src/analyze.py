"""Turn results/raw/*.jsonl into tables and charts.

Outputs:
  results/summary.csv          WER, CER, real-time factor per model/condition/arm
  results/denoise_effect.csv   paired effect of the denoiser, with 95% CI and p
  results/wer_by_condition.png WER per condition for each model (raw audio)
  results/denoise_effect.png   WER change from denoising, per condition
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from metrics import normalize_hi, paired_bootstrap  # noqa: E402

import jiwer  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
ORDER = ["clean", "white_20db", "white_10db", "white_0db", "babble_5db",
         "telephone_8k", "reverb_0.6s", "speed_1.25x"]


def load():
    runs = {}
    for p in glob.glob(os.path.join(ROOT, "raw", "*.jsonl")):
        m, c, a = os.path.basename(p)[:-6].split("__")
        with open(p, encoding="utf-8") as fh:
            runs[(m, c, a)] = [json.loads(line) for line in fh]
    return runs


def main():
    runs = load()
    rows = []
    for (m, c, a), rs in runs.items():
        refs = [normalize_hi(r["ref"]) for r in rs]
        hyps = [normalize_hi(r["hyp"]) for r in rs]
        rows.append({
            "model": m, "condition": c, "arm": a, "n": len(rs),
            "wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps),
            "rtf": sum(r["infer_s"] for r in rs) / sum(r["audio_s"] for r in rs),
            "empty_outputs": sum(1 for h in hyps if not h),
        })
    df = pd.DataFrame(rows)
    df["condition"] = pd.Categorical(df["condition"], ORDER, ordered=True)
    df = df.sort_values(["model", "arm", "condition"])
    df.to_csv(os.path.join(ROOT, "summary.csv"), index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Paired effect of the denoiser on the same utterances.
    eff = []
    for (m, c, a), rs in runs.items():
        if a != "raw" or (m, c, "denoise") not in runs:
            continue
        dn = {r["id"]: r for r in runs[(m, c, "denoise")]}
        pairs = [(r, dn[r["id"]]) for r in rs if r["id"] in dn]
        ea = [p[0]["errs"] for p in pairs]
        eb = [p[1]["errs"] for p in pairs]
        nw = [p[0]["n_words"] for p in pairs]
        lo, hi, p = paired_bootstrap(ea, eb, nw)
        w_raw, w_dn = sum(ea) / sum(nw), sum(eb) / sum(nw)
        eff.append({"model": m, "condition": c, "wer_raw": w_raw, "wer_denoise": w_dn,
                    "delta": w_dn - w_raw, "ci_lo": lo, "ci_hi": hi, "p_wilcoxon": p})
    if eff:
        ef = pd.DataFrame(eff)
        ef["condition"] = pd.Categorical(ef["condition"], ORDER, ordered=True)
        ef = ef.sort_values(["model", "condition"])
        ef.to_csv(os.path.join(ROOT, "denoise_effect.csv"), index=False, float_format="%.4f")
        print("\nDenoiser effect (negative delta = fewer errors):")
        print(ef.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Chart 1: WER by condition, one line per model, raw audio.
    raw = df[df["arm"] == "raw"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for m, g in raw.groupby("model"):
        g = g.sort_values("condition")
        ax.plot(g["condition"].astype(str), g["wer"] * 100, marker="o", label=f"whisper-{m}")
    ax.set_ylabel("Word error rate (%)")
    ax.set_title("Whisper on FLEURS Hindi: WER under each perturbation")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "wer_by_condition.png"), dpi=150)

    # Chart 2: denoiser delta per condition.
    if eff:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        models = sorted(ef["model"].unique())
        width = 0.8 / len(models)
        conds = [c for c in ORDER if c in set(ef["condition"].astype(str))]
        for k, m in enumerate(models):
            g = ef[ef["model"] == m].set_index(ef[ef["model"] == m]["condition"].astype(str))
            xs = [i + k * width for i in range(len(conds))]
            ys = [g.loc[c, "delta"] * 100 if c in g.index else 0 for c in conds]
            lo = [ys[j] - g.loc[c, "ci_lo"] * 100 for j, c in enumerate(conds)]
            hi = [g.loc[c, "ci_hi"] * 100 - ys[j] for j, c in enumerate(conds)]
            ax.bar(xs, ys, width=width, yerr=[lo, hi], capsize=4,
                   label=f"whisper-{m} (95% bootstrap CI)")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks([i + width * (len(models) - 1) / 2 for i in range(len(conds))])
        ax.set_xticklabels(conds, rotation=30, ha="right")
        ax.set_ylabel("WER change from denoising (pts)")
        ax.set_title("Spectral-gating denoiser: below zero helps, above zero hurts")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "denoise_effect.png"), dpi=150)


if __name__ == "__main__":
    main()
