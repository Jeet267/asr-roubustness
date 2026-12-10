"""Load the FLEURS Hindi (hi_in) test split as 16 kHz mono float32 arrays.

FLEURS: Conneau et al., 2022 - read speech, ~12 s per utterance, CC-BY-4.0.
We read the parquet export of the dataset so no dataset script is needed.
"""
import io
import json
import os

import numpy as np
import soundfile as sf
from scipy import signal

CACHE = os.path.join(os.path.dirname(__file__), "..", "data")
SR = 16000


def _to_16k_mono(wav, sr):
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        wav = signal.resample_poly(wav, SR // g, sr // g)
    return wav.astype(np.float32)


def load_fleurs_hindi(n=None, seed=0):
    """Returns a list of dicts: {id, audio (np.float32 @16k), text, seconds}."""
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    os.makedirs(CACHE, exist_ok=True)
    api = HfApi()
    files = [
        f for f in api.list_repo_files("google/fleurs", repo_type="dataset",
                                       revision="refs/convert/parquet")
        if f.startswith("hi_in/") and "test" in f and f.endswith(".parquet")
    ]
    if not files:
        raise RuntimeError("No hi_in test parquet files found in google/fleurs")
    frames = []
    for f in sorted(files):
        p = hf_hub_download("google/fleurs", f, repo_type="dataset",
                            revision="refs/convert/parquet", cache_dir=CACHE)
        frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True)

    # FLEURS repeats the same sentence with different speakers; keep one
    # recording per sentence so the test set has no duplicate texts.
    df = df.drop_duplicates(subset="transcription").reset_index(drop=True)
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)

    rows = []
    for _, r in df.iterrows():
        a = r["audio"]
        wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        wav = _to_16k_mono(wav, sr)
        rows.append({"id": str(r["id"]), "audio": wav,
                     "text": r["transcription"], "seconds": len(wav) / SR})
    meta = [{"id": x["id"], "text": x["text"], "seconds": round(x["seconds"], 2)}
            for x in rows]
    with open(os.path.join(CACHE, "subset.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    return rows
