# DubVerse AI — Test D: Local Speaker Diarization (Phase 4)

## 1. Objective & Scope

Validate local, ₹0-cost, CPU-only speaker diarization ("who spoke when") using **`sherpa-onnx`**, kept strictly isolated from Phase 1 (TTS), Phase 2 (STT), and Phase 3 (Translation).

- **Included in Test D:** Decode WAV/MP3 (and PyAV-supported audio) to mono 16 kHz `float32`, run `sherpa-onnx` offline speaker diarization on CPU, support both automatic (`-1`) and known (`>0`) speaker counts, export structured JSON + readable TXT with millisecond timestamps, and benchmark processing time + Windows Peak RSS memory.
- **Deferred (not implemented):** Merging diarization with STT/translation transcripts, voice cloning, or Git commits (waiting for user review).

---

## 2. Environment & Dependencies (`requirements_diarization.txt`)

- **Virtual environment:** `.venv_diarization/` (`Python 3.11.9`, `208.54 MiB` on disk, separate from `.venv/`, `.venv_stt/`, and `.venv_translate/`)
- **Cleanup note prior to install:** During initial setup, an interrupted `pip install` left orphan `av/` and `av.libs/` directories without `.dist-info` metadata. Those two incomplete folders were verified and removed cleanly without touching `sherpa-onnx` or `numpy`, and `av==18.1.1` was then reinstalled and verified (`No broken requirements found.`).
- **Installed packages:**
  - `sherpa-onnx==2.0.4`
  - `sherpa-onnx-core==2.0.4`
  - `av==18.1.1` (PyAV — bundles FFmpeg codecs; no system FFmpeg install required)
  - `numpy==2.4.6`

---

## 3. Models & Configuration

- **Segmentation model:** `sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx` (`1,540,506` bytes / `1.47 MiB`; MIT upstream `pyannote/segmentation-3.0`, Apache-2.0 wrapper; `model.onnx` `5,992,913` bytes / `5.72 MiB` is also in the downloaded archive).
- **Speaker embedding model:** `3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx` (`26,485,264` bytes / `25.26 MiB`; Apache-2.0, trained on VoxCeleb English data).
- **Clustering:** `FastClusteringConfig(num_clusters=-1, threshold=0.5)` by default (override with `--num-speakers N` and `--threshold`).
- **CPU settings:** `provider="cpu"`, `num_threads=4` for both segmentation and embedding ONNX Runtime sessions, `min_duration_on=0.3`, `min_duration_off=0.5`.

---

## 4. Test Results & Observed Resource Usage

| Test | Input | Duration | Config | Speakers Detected | Segments | Diarize Time | RTF | Peak RSS |
|---|---|---|---|---:|---:|---:|---:|---:|
| **Test 1a (Single English WAV)** | `test1_single_jfk.wav` | `11.000 s` | `auto (-1)` | `1` (`SPEAKER_00`) | `4` | `0.514 s` | `0.047` | `183.70 MiB` |
| **Test 1b (Single English MP3)** | `test1_single_jfk.mp3` | `11.000 s` | `auto (-1)` | `1` (`SPEAKER_00`) | `4` | `5.078 s` *(parallel contention; `0.334–0.345 s` sequential)* | `0.462` | `181.63 MiB` |
| **Test 2a (2-speaker alternating, Hindi)** | `test2_two_speakers.wav` | `15.950 s` | `auto (-1)` | `2` (`SPEAKER_00`, `SPEAKER_01`) | `6` | `1.626 s` | `0.102` | `195.03 MiB` |
| **Test 2b (2-speaker alternating, Hindi)** | `test2_two_speakers.wav` | `15.950 s` | `fixed (2)` | `2` (`SPEAKER_00`, `SPEAKER_01`) | `6` | `1.620 s` | `0.102` | `194.18 MiB` |
| **Test 3 (English with 2.5 s pause)** | `test3_pauses_en.wav` | `13.500 s` | `auto (-1)` | `1` (`SPEAKER_00`) | `4` | `0.783 s` | `0.058` | `181.23 MiB` |
| **Test 4 (Synthetic 2-speaker overlap)** | `test4_overlap.wav` | `4.975 s` | `auto (-1)` | `2` (`SPEAKER_00`, `SPEAKER_01`) | `2` | `0.209 s` | `0.042` | `122.33 MiB` |
| **Test 5 (Single Hindi exploratory)** | `test5_hindi_single.wav` | `3.600 s` | `auto (-1)` | `1` (`SPEAKER_00`) | `1` | `0.249 s` | `0.069` | `122.09 MiB` |
| **Validation (0-byte file)** | `empty.wav` | — | — | Error caught | `0` | Exit code `1` | — | — |

---

## 5. Honest Quality & Behavior Observations

1. **Single-speaker & silence stability (Tests 1 & 3):**
   - `test1_single_jfk` (both WAV and MP3) and `test3_pauses_en` (with an inserted `2.5 s` silence gap) cleanly detected **1 consistent speaker** (`SPEAKER_00`) across all 4 spoken phrases without false speaker splits.
2. **Two-speaker alternating turns (Test 2 — `charvi` & `satvik` Hindi turns):**
   - Ground-truth layout: female `0.00–3.60 s`, male `4.20–7.68 s`, female `8.28–11.88 s`, male `12.48–15.95 s`.
   - Both `auto (-1)` and `fixed (2)` identified `2` speakers and mapped turns 1 (`0.031 -> 3.558s`) and 3 (`8.283 -> 11.827s`) accurately, **but** produced:
     - A short false overlap (`SPEAKER_00: 4.688 -> 5.498s`) inside turn 2 (`SPEAKER_01: 4.250 -> 7.625s`), and
     - A mid-turn speaker flip in turn 4 (`SPEAKER_00: 12.485 -> 13.801s` switching to `SPEAKER_01: 13.801 -> 15.893s`).
   - *Takeaway:* Works well as a fast MVP baseline, though `3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx` + `model.int8.onnx` is not 100% error-free on non-English alternating turns or short turns.
3. **Overlapping speech (Test 4):**
   - On `test4_overlap.wav` (ground truth: female `0.00–3.60 s`, male `1.50–4.98 s`), `sherpa-onnx` emitted both overlapping turns cleanly: `SPEAKER_00: 0.031 -> 3.490s` and `SPEAKER_01: 1.516 -> 4.908s`.
   - *Honest boundary:* This was a clean 2-speaker studio-synthetic overlap (`4.975 s`); multi-minute noisy real-world video overlaps and >2 simultaneous speakers remain untested.
4. **Speaker ID normalization fix:**
   - Raw `sherpa-onnx` cluster IDs were non-contiguous in short clips (e.g., `1`/`2` instead of `0`/`1`). `diarize.py` maps raw IDs sequentially in order of first appearance so labels always start consistently at `SPEAKER_00`, `SPEAKER_01`, etc.
5. **Hindi & long-video unknowns:**
   - Single-speaker Hindi (`test5_hindi_single.wav`) passed cleanly (`1` speaker), while multi-speaker Hindi (`test2`) showed one false overlap and one mid-turn label flip. Real-world noisy Hindi dialogue, Indian English accents, and multi-minute videos (RAM/speed scaling over 10–60 min clips) are not yet benchmarked.
6. **Peak RSS measurement & disk footprint:**
   - Measured directly via Windows `psapi.GetProcessMemoryInfo` inside `diarize.py`: observed **122–195 MiB** across `3.6 s–15.95 s` test clips (well within 16 GB RAM).
   - Total `diarization/models/` size: `32.47 MiB` (`34,052,076` bytes).
   - Verified with `git check-ignore -v` that `.venv_diarization/`, `diarization/models/`, and `diarization/input/` are excluded by `.gitignore`.
7. **MP3 diarization timing (`5.078 s` vs `0.334–0.345 s`):**
   - In the initial `test1_mp3` CLI output (`test1_mp3.json`), `diarize_sec` recorded `5.078 s` and `model_load_sec` jumped to `2.542 s` (while `decode_sec` remained `0.116 s`, matching WAV's `0.117 s`). That spike happened because `test1_mp3`, `test4_overlap`, and `test5_hindi_single` ran simultaneously in parallel (3 concurrent processes × 4 threads = 12 threads contending on CPU and concurrent ONNX model loading on disk; an earlier pre-edit standalone CLI run had taken `0.569 s`).
   - An isolated sequential benchmark (3 interleaved WAV/MP3 iterations after model load) measured **`0.012–0.013 s` decode** and **`0.334–0.345 s` diarization** for `test1_single_jfk.mp3`, virtually identical to `test1_single_jfk.wav` (`0.011–0.019 s` decode, `0.332–0.380 s` diarization).
