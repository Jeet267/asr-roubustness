"""Break WER into substitutions / deletions / insertions, and flag two failure
modes seen in the outputs: wrong script (non-Devanagari text) and runaway
outputs (hypothesis more than twice as long as the reference).

Writes results/error_breakdown.csv.
"""
import glob
import json
import os
import re
import sys

import jiwer
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from metrics import normalize_hi  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "raw", "*.jsonl"))):
        m, c, a = os.path.basename(p)[:-6].split("__")
        rs = [json.loads(line) for line in open(p, encoding="utf-8")]
        s = d = i = n = dev = letters = runaway = 0
        for r in rs:
            ref, hyp = normalize_hi(r["ref"]), normalize_hi(r["hyp"])
            o = jiwer.process_words(ref, hyp)
            s, d, i = s + o.substitutions, d + o.deletions, i + o.insertions
            n += len(ref.split())
            ls = re.findall(r"[^\W\d_]", r["hyp"])
            letters += len(ls)
            dev += sum(1 for ch in ls if "ऀ" <= ch <= "ॿ")
            runaway += len(hyp.split()) > 2 * len(ref.split())
        rows.append({"model": m, "condition": c, "arm": a,
                     "sub_rate": s / n, "del_rate": d / n, "ins_rate": i / n,
                     "devanagari_share": dev / max(letters, 1),
                     "runaway_outputs": runaway, "n": len(rs)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "error_breakdown.csv"), index=False, float_format="%.3f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
