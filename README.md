# How robust is Whisper on Hindi speech?

A small, reproducible study of how OpenAI's Whisper handles **Hindi** speech when
the audio is not clean: background noise, crowd chatter, phone-line audio, room
echo and fast speech. It also tests whether putting a standard **denoiser in front
of Whisper** helps.

Everything runs on a laptop CPU (2 cores, int8) with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper).

## Setup

| | |
|---|---|
| Data | FLEURS Hindi (`hi_in`) test split, read speech. 80 utterances (one recording per unique sentence, fixed seed), 14.9 min of audio, ~12 s each |
| Models | Whisper tiny, base, small (faster-whisper, int8, CPU, greedy decoding, `language="hi"`) |
| Metrics | WER and CER after Hindi text normalisation (NFC, punctuation and danda removed); real-time factor (RTF) = compute time / audio length |
| Stats | Paired comparisons on the same utterances: 95% bootstrap CI (5,000 resamples) and Wilcoxon signed-rank test |

### Perturbations (`src/perturb.py`, all seeded)

| Condition | What it simulates |
|---|---|
| `white_10db`, `white_0db` | Steady background hiss at 10 dB and 0 dB signal-to-noise |
| `babble_5db` | 4 other speakers talking underneath, at 5 dB |
| `telephone_8k` | Phone call: 300–3400 Hz band, 8 kHz sampling, 8-bit mu-law |
| `reverb_0.6s` | Echoey room (RT60 = 0.6 s) |
| `speed_1.25x` | Sped-up voice note |

Denoiser arm: spectral gating (`noisereduce`, non-stationary mode) applied before Whisper.

## Results

### 1. Model size: tiny and base cannot do Hindi

| Model | WER | CER | Devanagari share of output | RTF (2 CPU cores) |
|---|---|---|---|---|
| tiny | 159.2% | 125.3% | 2% | 0.07 |
| base | 140.9% | 116.5% | 4% | 0.14 |
| **small** | **68.5%** | **34.7%** | **100%** | 0.45 |

tiny and base mostly answer in the **wrong script** (Urdu or romanised text) and
often loop on repeated tokens, so their WER is above 100%. small is the smallest
model that writes Hindi, at about 3× the compute of base. Character error rate
(34.7%) is the fairer headline for Hindi: many word "errors" are spelling variants
and English loanwords written in Latin in the reference (e.g. `ph`).

### 2. What breaks Whisper-small (raw audio)

| Condition | WER | Δ vs clean | CER |
|---|---|---|---|
| clean | 68.5% | — | 34.7% |
| telephone_8k | 70.0% | +1.5 | 37.0% |
| speed_1.25x | 75.5% | +7.0 | 39.8% |
| reverb_0.6s | 79.2% | +10.7 | 48.5% |
| babble_5db | 92.5% | +24.0 | 65.9% |
| white_10db | 93.7% | +25.2 | 57.3% |
| white_0db | 115.0% | +46.5 | 83.6% |

![WER by condition](results/wer_by_condition.png)

- **Phone-quality audio barely matters** (+1.5 pts): a narrow 8 kHz band keeps
  enough of the speech for Whisper.
- **Additive noise is the main failure.** As noise rises, the model starts
  **dropping words**: the deletion rate goes from 7.4% (clean) to 25.2% (0 dB),
  and runaway outputs (more than 2× the reference length) go from 3 to 7 of 80.

### 3. Does a denoiser help? No.

| Condition | WER raw | WER denoised | Δ (pts) | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|
| clean | 68.5% | 70.3% | +1.8 | −9.8 to +13.0 | 0.71 |
| white_10db | 93.7% | 97.8% | +4.1 | −12.6 to +20.8 | 0.052 |
| white_0db | 115.0% | 111.1% | −3.9 | −23.6 to +16.7 | 0.50 |
| babble_5db | 92.5% | 102.2% | +9.8 | −3.9 to +25.4 | 0.13 |

![Denoiser effect](results/denoise_effect.png)

The denoiser **does not significantly improve WER in any condition**, and the
point estimates are worse in three of four. On babble noise it doubles runaway
outputs (4 → 8) and raises the insertion rate from 14.1% to 23.5%: removing
"noise" that is actually other people's speech leaves artefacts that Whisper
turns into extra words. Whisper was trained on noisy web audio, so classical
denoising before it mostly removes information it could have used.

## Limitations

- 80 utterances is small; confidence intervals are wide (±10–20 pts).
- FLEURS is clean read speech; real call-centre or street audio is harder.
- Greedy decoding only; beam search and temperature fallback may change absolute numbers.
- Larger models (medium, large-v3) were not run because of CPU time.

## Next steps

1. Fine-tune Whisper-small on Hindi with **noise augmentation** (GPU) and check it
   on both clean and noisy audio, so clean accuracy doesn't drop.
2. Compare against Hindi-specific ASR (e.g. IndicWhisper / IndicConformer).
3. Add beam search and VAD, and measure the latency cost of each for real-time use.

## Run it

```bash
pip install -r requirements.txt
python src/run_eval.py --models tiny base --n 80 --conditions clean --arms raw
python src/run_eval.py --models small --n 80 --arms raw
python src/run_eval.py --models small --n 80 --conditions clean white_10db white_0db babble_5db --arms denoise
python src/analyze.py          # tables + charts
python src/error_breakdown.py  # substitutions / deletions / insertions, wrong-script, runaway outputs
```

Runs are resumable: each (model, condition, arm) is saved to `results/raw/` and skipped if present.
The exact 80 utterances used are listed in `results/subset.json`.

## Project layout

```
src/perturb.py          audio perturbations
src/data.py             FLEURS Hindi loader (parquet export)
src/metrics.py          Hindi normalisation, WER/CER, paired bootstrap + Wilcoxon
src/run_eval.py         runs every model × condition × arm
src/analyze.py          summary tables and charts
src/error_breakdown.py  error types and failure modes
results/                CSVs, charts and per-utterance outputs
```

Data: FLEURS (Conneau et al., 2022), CC-BY-4.0.
