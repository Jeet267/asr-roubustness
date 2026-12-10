"""Hindi text normalisation, WER/CER, and paired significance tests."""
import re
import unicodedata

import jiwer
import numpy as np
from scipy import stats

_PUNCT = re.compile(r"[।॥.,!?;:\"'“”‘’()\[\]{}<>/\\\-–—_|…]")


def normalize_hi(text):
    """NFC-normalise, drop punctuation (incl. danda), lowercase Latin, squash spaces."""
    t = unicodedata.normalize("NFC", text or "")
    t = _PUNCT.sub(" ", t).lower()
    return re.sub(r"\s+", " ", t).strip()


def corpus_wer(refs, hyps):
    refs = [normalize_hi(r) for r in refs]
    hyps = [normalize_hi(h) for h in hyps]
    return jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)


def utt_errors(ref, hyp):
    """Word edit count and reference length for one utterance."""
    r, h = normalize_hi(ref), normalize_hi(hyp)
    out = jiwer.process_words(r, h)
    errs = out.substitutions + out.deletions + out.insertions
    return errs, len(r.split())


def paired_bootstrap(err_a, err_b, n_words, iters=5000, seed=0):
    """95% CI for WER(b) - WER(a) by resampling utterances; plus Wilcoxon p."""
    rng = np.random.default_rng(seed)
    err_a, err_b, n_words = map(np.asarray, (err_a, err_b, n_words))
    idx = np.arange(len(n_words))
    diffs = []
    for _ in range(iters):
        s = rng.choice(idx, size=len(idx), replace=True)
        w = n_words[s].sum()
        diffs.append((err_b[s].sum() - err_a[s].sum()) / w)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    d = err_b - err_a
    p = stats.wilcoxon(d[d != 0]).pvalue if np.any(d != 0) else 1.0
    return float(lo), float(hi), float(p)
