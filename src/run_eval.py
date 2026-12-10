"""Run Whisper (via faster-whisper, int8 on CPU) on FLEURS-Hindi under each
perturbation, with and without a spectral-gating denoiser in front.

Writes one JSONL per (model, condition, arm) into results/raw/, and skips any
file that already exists, so the run can be stopped and resumed.

Example:
    python src/run_eval.py --models tiny base --n 300
    python src/run_eval.py --models small --n 300 --conditions clean white_10db babble_5db telephone_8k
"""
import argparse
import json
import os
import sys
import time

import noisereduce as nr
from faster_whisper import WhisperModel

sys.path.insert(0, os.path.dirname(__file__))
from data import load_fleurs_hindi  # noqa: E402
from metrics import utt_errors  # noqa: E402
from perturb import SR, build_conditions  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "raw")


def denoise(x):
    return nr.reduce_noise(y=x, sr=SR, stationary=False, prop_decrease=0.9).astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["tiny", "base"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--arms", nargs="+", default=["raw", "denoise"])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    data = load_fleurs_hindi(n=args.n)
    print(f"loaded {len(data)} utterances, "
          f"{sum(d['seconds'] for d in data) / 60:.1f} min of audio", flush=True)
    pool = [d["audio"] for d in data]
    conds = build_conditions(pool)
    names = args.conditions or list(conds)

    for m in args.models:
        model = WhisperModel(m, device="cpu", compute_type="int8", cpu_threads=args.threads)
        for c in names:
            for arm in args.arms:
                path = os.path.join(OUT, f"{m}__{c}__{arm}.jsonl")
                if os.path.exists(path):
                    print("skip", path, flush=True)
                    continue
                t0 = time.time()
                rows = []
                for i, d in enumerate(data):
                    # babble uses other speakers, never the utterance itself
                    x = conds[c](d["audio"], i) if c != "babble_5db" else \
                        conds[c](d["audio"], i + 1)
                    if arm == "denoise":
                        x = denoise(x)
                    s = time.time()
                    segs, _ = model.transcribe(
                        x, language="hi", task="transcribe", beam_size=1,
                        temperature=0.0, condition_on_previous_text=False,
                        vad_filter=False)
                    hyp = " ".join(seg.text.strip() for seg in segs)
                    dt = time.time() - s
                    errs, nw = utt_errors(d["text"], hyp)
                    rows.append({"id": d["id"], "ref": d["text"], "hyp": hyp,
                                 "errs": errs, "n_words": nw,
                                 "audio_s": len(x) / SR, "infer_s": dt})
                with open(path + ".tmp", "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                os.replace(path + ".tmp", path)
                wer = sum(r["errs"] for r in rows) / sum(r["n_words"] for r in rows)
                print(f"{m:6s} {c:14s} {arm:8s} WER={wer:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
