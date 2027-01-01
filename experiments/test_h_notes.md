# Test H Notes — Phase 8: Audio Separation & Background Music/SFX Preservation (`separation/`)

## Objective

Separate original English dialogue from background music and sound effects (SFX) on CPU, discard the original English speech, and mix the preserved stereo background track with Phase 7's Hindi dubbed audio (`dubbing/output/dubbed_audio.wav`) with smooth ducking, clipping protection, and safe duration handling.

## Environment & Selected Model

- **Environment reused:** `.venv_diarization/` (`sherpa-onnx==2.0.4`, `sherpa-onnx-core==2.0.4`, `av==18.1.1`, `numpy==2.4.6` — CPU-only, `num_threads=4`; **zero new packages installed**).
- **Selected model:** `UVR-MDX-NET-Inst_HQ_3.onnx` (`66,759,522` bytes = `63.67 MiB`).
  - **Source:** Official `k2-fsa/sherpa-onnx` release `source-separation-models`.
  - **SHA-256:** `C207B845D51DC1303C543503F6F5A8B596DA5D7DE97BEAD77B3E16EC38E8D5B3`
  - **Stems:** `stem[0]` = background/instrumental (`44.1 kHz` stereo), `stem[1]` = vocals/speech (`44.1 kHz` stereo).
  - **Attribution / License note:** Core UVR GUI codebase (`Anjok07/ultimatevocalremovergui`) is MIT; official UVR-team MDX-Net weights are governed separately with attribution requested to UVR (`Anjok07`, `aufr33`) and MDX-Net (`Kuielab & Woosung Choi`).
- **Final mix format:** `44,100 Hz`, stereo (`2` ch), `PCM_16` WAV (Phase 7's `24 kHz` mono Hindi dub is resampled *up* to `44.1 kHz` centered L/R so stereo background quality is preserved).

## Files Created / Modified

- Created `separation/separate.py` — PyAV decoding (WAV/MP3/FLAC/video containers), exact-silence passthrough, chunked overlap-add inference (`--chunk-sec 10.0 --overlap-sec 1.0`), `background_preserved.wav` + optional `extracted_speech.wav` + `separation_manifest.json`.
- Created `separation/mix_dub.py` — resamples Hindi dub up to background sample rate, preserves stereo width, applies timestamp-guided smooth cosine ducking from Phase 7 `dubbing_manifest.json`, handles extended dub duration (tail fade + silence pad, zero word truncation), enforces uniform peak guard (`--peak-ceiling-db -1.0`), writes `final_dubbed_mix.wav` + `mix_manifest.json` + `mix_summary.txt`.
- Created `experiments/test_h_notes.md` — this experiment report.
- Modified `.gitignore` — added `.venv_separation/`, `separation/input/`, `separation/models/`, `separation/output/`.
- Phases 1–7 files: **Unchanged.**

## Model Evaluation Summary (Stages 1 & 2)

### Why Bandit v2 was stopped before benchmarking
- Official Zenodo `checkpoint-multi.ckpt` (record `12701995`, CC BY-SA 4.0) was **`446,680,129` bytes (`425.99 MiB`)** — too heavy alongside a new venv on this laptop. Download was stopped at `306.6 MB` and the partial file was deleted.

### UVR `Inst_HQ_3` vs `MVSEP-CDX23` Demucs HT 4 (`97d170e1-dbb4db15.th`, `51.42 MiB`, MIT)

Tested on the exact same clips (`44.1 kHz` stereo, CPU, `4` threads). Note: Tests 2–4 mixed real speech with **synthetic** stereo music and SFX (door knocks, bell chime, whoosh, footsteps, pitch-modulated `880±260 Hz` `siren_beep`) for ground-truth measurement; real movie/YouTube mixes with singing and real Foley SFX are still unverified.

**A. Stage 1 clips (`test1_single_jfk.wav`, vintage 1961 PA speech + synthetic music/SFX):**

| Case | Metric | UVR `Inst_HQ_3` | CDX23 (`s=0, ov=0.25`) |
| --- | --- | ---: | ---: |
| `01_speech_only` | BG attenuation vs input | **`-23.46 dB`** | `-1.95 dB` *(speech leaked into `music.wav`)* |
| `02_speech_plus_music` | BG SI-SDR / Speech leak | **`+18.31 dB`** / **`-39.99 dB`** | `-4.33 dB` / `-2.18 dB` |
| `03_speech_plus_sfx` | BG SI-SDR / `siren_beep` ret. | **`+2.89 dB`** / `-23.62 dB` | `-7.01 dB` / **`+1.25 dB`** |
| `04_speech_plus_music_sfx` | BG SI-SDR / Speech leak | **`+10.29 dB`** / **`-38.33 dB`** | `-2.93 dB` / `-1.57 dB` (`-3.09 dB` @ `s=1, ov=0.8`) |
| `04_speech_plus_music_sfx` | `siren_beep` retention | `-3.95 dB` (corr `0.642`) | **`+1.12 dB` (corr `0.772`)** |
| `05_silence` | Residual floor | `-69.94 dBFS` | **`-120.00 dBFS`** |
| Speed / Peak RSS (`11 s`) | RTF / MiB | `0.61–0.70` / `4,953 MiB` | `0.55–0.69` (`2.45` @ `s=1, ov=0.8`) / **`1,058 MiB`** |

**B. Modern clean emotional English dialogue (`pipeline/input/test_two_speakers_en.wav` + synthetic music/SFX):**

| Case | Metric | UVR `Inst_HQ_3` | CDX23 (`s=0, ov=0.25`) |
| --- | --- | ---: | ---: |
| `m1_speech_only` | BG attenuation | **`-15.30 dB`** *(no intelligible words)* | `-5.22 dB` *(`"It's 11 o'clock"` audible)* |
| `m2_speech_sfx` | BG SI-SDR / Speech leak | `+0.91 dB` / **`-28.13 dB`** | **`+3.38 dB`** / `-15.60 dB` |
| `m2_speech_sfx` | `siren_beep` retention | `-14.23 dB` (corr `0.000`) | **`+0.15 dB` (corr `0.982`)** |
| `m3_speech_music_sfx` | BG SI-SDR / Speech leak | **`+8.03 dB`** / **`-27.18 dB`** | `+4.14 dB` / `-14.34 dB` |
| `m3_speech_music_sfx` | `siren_beep` retention | `-4.22 dB` (corr `0.584`) | **`-0.17 dB` (corr `0.948`)** |
| `m3_speech_music_sfx` | Peak RSS | `4,930 MiB` | **`1,073 MiB`** |

*(CDX23 did suppress clean synthetic TTS speech `-40.66 dB` on `test_outputs/test_female.wav`, but failed to suppress vintage JFK and emotional CREMA-D English dialogue reliably.)*

**Selection decision:** Kept **`UVR-MDX-NET-Inst_HQ_3.onnx`** because English speech bleeding under Hindi dialogue ruins dubbing far more than occasional tonal-SFX attenuation, UVR uses zero extra Python packages, and runs at `RTF 0.61–0.74`.

## Stage 3 End-to-End Integration Test Results (`scratch/run_phase8_tests.py`)

All **8 / 8** tests passed:

| Test | What Was Verified | Result |
| --- | --- | --- |
| 1. `separate.py` on `m3_speech_music_sfx.wav` | `44.1 kHz`, stereo, `PCM_16`, `8.674 s`, `1` chunk | **PASS** (`RTF=0.656`, `bg_atten=-3.76 dB`, `Peak RSS=2,536.97 MiB`) |
| 2. `mix_dub.py` with real Phase 7 `dubbed_audio.wav` | Stereo preserved, ducking active (`3` spans), no clipping | **PASS** (`8.674 s`, `peak=-2.22 dBFS`, `stereo_side=-31.55 dBFS`, `elapsed=0.086 s`) |
| 3. Extended-dub test (`9.125 s` dub > `8.674 s` BG) | Background tail fade + silence pad, zero Hindi cut off | **PASS** (`final=9.125 s`, `pad=+0.451 s`, `tail_fade=True`, `peak=-5.72 dBFS`) |
| 4. Clipping guard stress test (`+12 dB` BG & dub) | Uniform scaling enforces `-1.0 dBFS` ceiling | **PASS** (`pre=+11.78 dBFS` → `post=-1.00 dBFS`, `scale=0.22968`) |
| 5. Synchronization & pan check (silence BG + Phase 7 dub) | Lead silence preserved, speech onset at `>=0.590 s`, centered mono | **PASS** (`lead_max=0.0`, `onset=0.6089 s`, `L-R diff=0.0`) |
| 6. Chunked separation (`22.0 s`, `chunk=10 s`, `overlap=1 s`) | `3` chunks, exact duration, overlap-add edge smoothness | **PASS** (`22.000 s`, `RTF=0.676`, `Peak RSS=4,945.79 MiB`; fade edges `0.010–0.031`) |
| 7. Silence passthrough (`05_silence.wav`, `2.0 s`) | Skips ONNX inference, exact `-120.0 dBFS` silence | **PASS** (`model_loaded=False`, `54.08 MiB` RSS) |
| 8. Error handling (missing, 0-byte, corrupt, missing mix BG) | Clean error message and exit code `1` | **PASS** (`exit=1` on all 4) |

*(Note on `t2` tail pad: `24 kHz → 44.1 kHz` resampling added `0.000249 s` (~11 samples) to `dub_sec`, triggering a harmless `0.25 ms` background pad.)*

## Known Limitations

1. **Vocal/instrumental model limitation:** `UVR-MDX-NET-Inst_HQ_3.onnx` is not a 3-stem CASS model; mid-range tonal SFX (like our pitch-modulated `siren_beep`) and singing inside background music can be attenuated or routed into the discarded speech stem.
2. **High Peak RAM (~4.84 GiB):** Even with `10 s` chunking, ONNX Runtime's CPU arena allocates up to `~4,946 MiB` RSS across chunks. Safe on 16 GB RAM when running sequentially, though still substantial if other heavy apps are open.
3. **Synthetic background caveat:** Evaluation used synthetic music/SFX mixed with real speech; real commercial songs, ambient crowd beds, and Foley soundtracks still need real-clip validation.
4. **Extended Hindi dub tail:** When Hindi dub runs longer than original background audio, the background fades out and pads with silence (no automatic ambience looping).
5. **Human listening confirmation:** Automated checks and tool audio inspection were run; final subjective verification of `separation/output/final_dubbed_mix.wav` on speakers/headphones is up to the user.
6. **Out of scope for Phase 8:** Video demuxing/remuxing and subtitle overlay belong in Phase 9.

## Reproducing in Git Bash

```bash
# 1. Separate original audio (44.1 kHz stereo, chunked)
./.venv_diarization/Scripts/python.exe ./separation/separate.py \
  --input ./separation/input/stage1/m3_speech_music_sfx.wav \
  --out-dir ./separation/output

# 2. Mix preserved stereo background + Phase 7 Hindi dub with ducking
./.venv_diarization/Scripts/python.exe ./separation/mix_dub.py \
  --background ./separation/output/background_preserved.wav \
  --dub ./dubbing/output/dubbed_audio.wav \
  --dub-manifest ./dubbing/output/dubbing_manifest.json \
  --out ./separation/output/final_dubbed_mix.wav
```
