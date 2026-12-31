# Test G Notes — Phase 7: Hindi Dubbed Audio Generation (`dubbing/`)

## Objective

Consume Phase 6 combined pipeline JSON (`pipeline/output/*_dubverse.json`) and generate one continuous Hindi dubbed WAV track (`dubbed_audio.wav`, `24 kHz`, mono, `PCM_16`), along with a structured manifest (`dubbing_manifest.json`) and human-readable summary (`dubbing_summary.txt`), using the existing Phase 1 `mithi-v1-edge` model on CPU with zero new dependencies or model downloads.

## Environment & Configuration

- **Python environment:** `.venv/` (Python 3.11.9, CPU-only; no packages installed or upgraded)
- **TTS model:** `Oomni/mithi-v1-edge` (local folder `mithi-v1-edge/`, reused unchanged from Phase 1)
- **New packages installed:** None (uses existing `torch`, `numpy`, `soundfile`, plus Python stdlib)
- **CPU threads:** `4` (`torch.set_num_threads(4)`)
- **Output format:** `24000 Hz`, mono (`1` channel), `PCM_16` WAV
- **Default voice mapping (heuristic, no gender/identity inference):**
  - `SPEAKER_00` → `charvi`
  - `SPEAKER_01` → `satvik`
  - `UNKNOWN` / `null` → `charvi` (`unknown_speaker_fallback`)
  - Additional speakers (`SPEAKER_02+`) → deterministic assignment from remaining preset voices (`auto_pool_assignment`)
  - Configurable via `--voice-map` (JSON path or `SPEAKER_ID=voice,...`) and `--default-voice`
- **Time-stretch configuration:**
  - Default mode: `--time-stretch none` (natural TTS speed preserved)
  - Experimental mode: `--time-stretch wsola` (pure-NumPy pitch-preserving WSOLA), capped at `--max-speed-ratio 1.35`
  - Strategy: measure natural TTS duration first → fit original slot → use available gap before next active dialogue → optional WSOLA (if enabled) → never truncate mid-word; remaining overflow shifts later dialogue forward with `--min-gap-sec 0.05` and records exact overflow/shift values in the manifest.
- **Emotion control:** Not supported by `mithi-v1-edge`. Phase 5 emotion metadata (`emotion`, `raw_emotion`, `emotion_confidence`, `emotion_status`, `emotion_scores`, `emotion_windows`, etc.) is preserved in `dubbing_manifest.json` with `emotion_applied_to_tts: false`.

## Files Created / Modified

- Created `dubbing/timeline.py` — voice-map parsing & speaker resolution, pure-NumPy WSOLA time-stretching, gap-first timeline placement, and WAV buffer assembly.
- Created `dubbing/generate_dub.py` — CLI and runner reading Phase 6 JSON, synthesizing Hindi speech safely per segment, measuring Windows in-process `PeakWorkingSetSize` (`peak_rss_mb`), writing `dubbed_audio.wav`, `dubbing_manifest.json`, and `dubbing_summary.txt`.
- Created `experiments/test_g_notes.md` — this experiment report.
- Modified `.gitignore` — added `dubbing/input/` and `dubbing/output/` so generated audio and temporary inputs stay out of Git.
- Phases 1–6 files: **Unchanged.**

## Unit Tests (`scratch/test_phase7_timeline.py`)

Command:

```bash
./.venv/Scripts/python.exe C:/Users/HIMANSHU/.gemini/antigravity/brain/f51af326-0c5f-4c9a-8ee5-c93f0aba0df6/scratch/test_phase7_timeline.py
```

Result: **11 / 11 passed in 0.918 s**, covering:

- Default, CLI-string, JSON-file, and invalid voice-map parsing.
- Consistent per-speaker voice assignment, auto-pool selection for `SPEAKER_02`, and `UNKNOWN`/`null` fallback.
- Leading silence and mid-gap silence preservation for short segments.
- Gap utilization before shifting subsequent segments.
- Natural overflow shifting later segments without truncation.
- WSOLA stretch ratio accuracy (`1.25x`), cap enforcement (`1.35x` with remaining overflow recorded), and fit-to-gap behavior.
- Empty/no-speech exact-length silence and skipped-segment handling.

## Integration & Edge-Case Test Results

Shared-model suite (`scratch/run_phase7_tests.py`, `threads=4`, `seed=42`, `Mithi` loaded once in `7.809 s` on first run):

| Test | Input | Mode | Dubbing Status | Source → Final (s) | Segs (synth/skip/fail) | TTS Gen (s) | Timeline Outcome | WAV Check (`24kHz`, mono, `PCM_16`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. One speaker | `pipeline/output/test1_jfk_wav_dubverse.json` | `none` | `completed` | `11.000 → 11.550` | `2 / 0 / 0` | `41.169`* | seg 0 fit (`5.125s`/`8.0s`), seg 1 extended end by `0.550s` | `277,200` frames, RMS `0.04295`, peak `0.25244` |
| 2. Two speakers | `pipeline/output/test3_two_speaker_dubverse.json` | `none` | `completed` | `8.674 → 8.674` | `3 / 0 / 0` | `1.505` | 3/3 fit in original slot, shift `0`, overflow `0` | `208,176` frames, RMS `0.03417`, peak `0.30383` |
| 3. Multi-speaker (5 segs, 3 spk + `UNKNOWN`) | synthetic JSON | `none` | `completed` | `22.000 → 22.000` | `5 / 0 / 0` | `6.226` | 4 fit, 1 used gap (`0.525s`), shift `0`, overflow `0` | `528,000` frames, RMS `0.03956`, peak `0.33267` |
| 4. Mixed durations (`1.5s`, `4.0s`, `8.0s`) | synthetic JSON | `none` | `completed` | `16.000 → 16.000` | `3 / 0 / 0` | `6.110` | 3/3 fit in original slot (`0.75s`, `3.60s`, `7.225s`) | `384,000` frames, RMS `0.04313`, peak `0.28000` |
| 5a. Long Hindi (natural) | synthetic JSON (`2.0s` slot) | `none` | `completed` | `6.000 → 9.125` | `2 / 0 / 0` | `4.812` | seg 0 (`7.375s`) shifted seg 1 by `4.925s`; end extended `3.125s` | `219,000` frames, RMS `0.04668`, peak `0.24341` |
| 5b. Long Hindi (WSOLA `1.35x`) | synthetic JSON (`2.0s` slot) | `wsola` | `completed` | `6.000 → 7.213` | `2 / 0 / 0` | `4.734` | seg 0 stretched `7.375→5.463s` (`1.35x`), shift `3.013s`; end extended `1.213s` | `173,112` frames, RMS `0.04627`, peak `0.24283` |
| 6a. Pure silence | `pipeline/output/test4_silence_dubverse.json` | `none` | `no_speech_detected` | `2.000 → 2.000` | `0 / 0 / 0` | `0.000` | model not loaded; exact silence WAV | `48,000` frames, RMS `0.0`, peak `0.0` |
| 6b. Multi-gap silence | synthetic JSON (`12.0s`) | `none` | `completed` | `12.000 → 12.000` | `2 / 0 / 0` | `0.885` | leading (`0–1.45s`) & mid-gap silence asserted exact zero | `288,000` frames, RMS `0.01711`, peak `0.23172` |
| 7. Missing translations | `pipeline/output/verify_trans_fail.json` | `none` | `no_translations_available` | `11.000 → 11.000` | `0 / 2 / 0` | `0.000` | model not loaded; exact silence WAV | `264,000` frames, RMS `0.0`, peak `0.0` |
| 8. Simulated TTS failure | synthetic JSON (error on seg 1) | `none` | `partial_success` | `10.000 → 10.000` | `2 / 0 / 1` | `2.108` | seg 0 & 2 fit; seg 1 recorded `tts_failed` with error message | `240,000` frames, RMS `0.03497`, peak `0.29102` |

*\*Note on first-call latency:* Seg 0 of Test 1 was the very first `tts.synthesize()` call in the Python process and took `39.718 s` due to one-time PyTorch/decoder warmup; seg 1 took `1.450 s`, and subsequent sentences of similar length took `~0.5–2.0 s` (`~2x` faster than real-time).

*Note on `Peak RSS` bug found & fixed during testing:* In the initial shared-model test run, `get_peak_rss_mb()` returned `None` because `psapi.GetProcessMemoryInfo` lacked explicit ctypes `argtypes`/`restype` for the 64-bit `GetCurrentProcess()` handle (`0xFFFFFFFFFFFFFFFF`). It was fixed to use `kernel32.K32GetProcessMemoryInfo` with explicit `argtypes` and verified in the cold CLI runs below.

## Cold CLI End-to-End Verification (after `peak_rss_mb` fix)

| Command / Case | Exit Code | Model Load (s) | First-Seg / Next-Seg TTS (s) | Total Elapsed (s) | Peak RSS (MiB) | Output Check |
| --- | --- | --- | --- | --- | --- | --- |
| Default `dubbed_audio.wav` (`test3_two_speaker_dubverse.json`) | `0` | `1.254` | `8.206` / `0.578` / `0.569` | `25.62` | `915.71` | `8.674 s`, `24 kHz`, mono, `PCM_16` |
| Custom `--voice-map "SPEAKER_00=anirban,SPEAKER_01=vaidehi"` | `0` | `1.657` | `9.467` / `0.659` / `0.641` | `28.43` | `916.72` | `SPEAKER_00→anirban`, `SPEAKER_01→vaidehi` |
| Invalid `--default-voice badvoice` | `1` | — | — | — | — | Clear `ValueError` listing 10 valid voices |
| Missing `--input` JSON | `1` | — | — | — | — | Clear `FileNotFoundError` |

*Note:* PyTorch emits a harmless `FutureWarning` about `torch.jit.script` deprecation inside `mithi-v1-edge` on startup.

## All 10 Mithi Preset Voices Test

Sentence: `"आज मौसम कितना अच्छा है! चलो शाम को बाहर घूमने चलते हैं।"` (`seed=42`, `lang="hi"`, `threads=4`):

| Voice | Group | Audio Dur (s) | Gen Time (s) | RMS | Peak | File Size (bytes) |
| --- | --- | --- | --- | --- | --- | --- |
| `satvik` | male | `3.950` | `1.920` | `0.0472` | `0.3416` | `189,644` |
| `anirban` | male | `4.075` | `1.931` | `0.0462` | `0.3358` | `195,644` |
| `nakul` | male | `3.900` | `1.957` | `0.0473` | `0.2301` | `187,244` |
| `vasant` | male | `3.750` | `1.867` | `0.0442` | `0.3173` | `180,044` |
| `siddhant` | male | `4.025` | `1.918` | `0.0493` | `0.2519` | `193,244` |
| `charvi` | female | `4.225` | `1.952` | `0.0435` | `0.2368` | `202,844` |
| `ahana` | female | `4.075` | `1.717` | `0.0485` | `0.2533` | `195,644` |
| `vaidehi` | female | `4.350` | `1.903` | `0.0446` | `0.2361` | `208,844` |
| `malini` | female | `4.200` | `1.942` | `0.0468` | `0.2883` | `201,644` |
| `jahnavi` | female | `4.175` | `1.844` | `0.0478` | `0.3141` | `200,444` |

## Natural TTS vs WSOLA Comparison

Isolated sentence (`charvi`, `seed=42`): `"मुझे नहीं लगता कि हमें यहाँ रुकना चाहिए। हमें अभी निकलना होगा।"`

| Clip | Ratio | Duration (s) | RMS | Peak | Audio Quality Observation |
| --- | --- | --- | --- | --- | --- |
| `compare_natural_1.00x.wav` | `1.000x` | `4.175` | `0.0493` | `0.2622` | Clear Hindi articulation, natural cadence and pause between sentences. |
| `compare_wsola_1.20x.wav` | `1.200x` | `3.479` | `0.0497` | `0.2530` | Pitch well preserved; smooth pacing with no dropped syllables or obvious clipping. |
| `compare_wsola_1.35x.wav` | `1.350x` | `3.093` | `0.0493` | `0.2553` | Pitch remains intact and words stay intelligible, but delivery feels noticeably rushed/brisk. Subtle phasing/overlap-add artifacts should be checked by human ear on headphones before enabling by default. |

**Decision:** Keep `--time-stretch none` (natural TTS) as the default and `--time-stretch wsola` as an opt-in experimental mode capped at `1.35x`.

## Audio Quality Observations (Inspected Clips)

- **Test 1 (`test1_one_speaker_jfk.wav`):** Both Hindi sentences are clearly intelligible in `charvi` with natural pause between `~5.1s` and `8.0s`; no words clipped despite `0.55 s` tail extension.
- **Test 2 (`test2_two_speakers.wav`):** Distinct voice alternation (`charvi` → `satvik` → `charvi`) matching `SPEAKER_00` / `SPEAKER_01` / `SPEAKER_00`; exact `8.674 s` duration preserved.
- **Test 3 (`test3_multi_speaker_5segs.wav`):** All 5 lines clear and well spaced; `SPEAKER_00` consistently uses `charvi` in segments 0 and 4. Because auto-pool picks `ahana` (also female) for `SPEAKER_02`, `SPEAKER_02` is less acoustically distinct from `SPEAKER_00` than from `SPEAKER_01` (`satvik`). Manual `--voice-map` override solves this when desired.
- **All 10 preset voices:** Every voice produced clean, intelligible Hindi speech with balanced RMS (`0.0435–0.0493`) and zero clipping or silence.
- **Human listening caveat:** Automated verification and model audio inspection were performed, and the clips sound clean; final subjective preference (especially for WSOLA `1.20x`/`1.35x` phasing artifacts and voice selection) should still be confirmed by human ear on speakers/headphones.

## Known Limitations

1. **No emotion control:** `mithi-v1-edge` has no API for emotion, tone, pitch, or speaking rate. Phase 5 emotions are recorded in the manifest only.
2. **Cold-start synthesis latency:** First synthesis call inside a fresh process takes `~8–40 s` depending on sentence length/CPU warmup before settling to `~0.5–2.0 s` per line.
3. **Speaker gender/identity not inferred:** `SPEAKER_00` → `charvi` and `SPEAKER_01` → `satvik` are arbitrary defaults; `UNKNOWN` falls back to `charvi`.
4. **Long Hindi translations:** Hindi translations can run longer than English source slots (e.g., Test 5a: `7.375 s` in a `2.0 s` slot). Even at `1.35x` WSOLA, extreme length mismatches still shift subsequent dialogue and extend the total WAV duration rather than truncating words.
5. **No original background audio/music preservation or video muxing:** Phase 7 outputs a clean speech-only `24 kHz` mono WAV track. Mixing with background audio and muxing back into video are out of scope for Phase 7.
6. **Test 8 error injection:** The TTS failure path was exercised via a `FailingTTSWrapper` monkeypatch simulating a `RuntimeError` during synthesis (since Mithi handles most valid text inputs without crashing).

## Reproducing in Git Bash

```bash
# Default run (natural TTS, SPEAKER_00=charvi, SPEAKER_01=satvik)
./.venv/Scripts/python.exe ./dubbing/generate_dub.py \
  --input ./pipeline/output/test3_two_speaker_dubverse.json \
  --out ./dubbing/output/dubbed_audio.wav \
  --seed 42

# Custom speaker-to-voice mapping
./.venv/Scripts/python.exe ./dubbing/generate_dub.py \
  --input ./pipeline/output/test3_two_speaker_dubverse.json \
  --out ./dubbing/output/dubbed_custom.wav \
  --voice-map "SPEAKER_00=anirban,SPEAKER_01=vaidehi" \
  --seed 42

# Experimental WSOLA time-stretch (max 1.35x)
./.venv/Scripts/python.exe ./dubbing/generate_dub.py \
  --input ./pipeline/output/test1_jfk_wav_dubverse.json \
  --out ./dubbing/output/dubbed_wsola.wav \
  --time-stretch wsola \
  --max-speed-ratio 1.35 \
  --seed 42
```
