# DubVerse AI — Test F: Integrated CPU Pipeline (Phase 6)

## 1. Objective & Scope

Connect existing **Phase 2 (STT)**, **Phase 4 (Diarization)**, **Phase 3 (Translation)**, and **Phase 5 (Emotion)** into a single sequential CPU pipeline using **pure Python 3.11 stdlib + subprocess isolation**, without modifying Phases 1–5, merging virtual environments, or installing new dependencies.

- **Pipeline flow:** `Audio Input -> PyAV Pre-Check -> STT (.venv_stt) -> Diarization (.venv_diarization) -> Speaker Overlap Alignment -> Translation (.venv_translate) -> Emotion (.venv_emotion) -> Combined JSON & TXT`
- **Files created / updated:**
  - `pipeline/align.py` — strict STT segment parser (`--- Timestamped Segments ---` only), merged per-speaker overlap aligner, emotion segment JSON builder, output merger, and readable TXT formatter.
  - `pipeline/run_pipeline.py` — subprocess orchestrator CLI with audio pre-validation, independent stage failure isolation, and automatic cleanup of `pipeline/work/` unless `--keep-intermediates` is passed.
  - `.gitignore` — excludes `pipeline/input/`, `pipeline/work/`, and non-reference `pipeline/output/*` files while keeping the 4 reference `.json`/`.txt` pairs visible.
- **Phases 1–5 modified:** None.

---

## 2. Design Decisions (Interview-Ready Summary)

1. **Process isolation over one merged virtual environment:**
   - `.venv` (Phase 1) pins `torch==2.15.0+cpu` and `huggingface_hub==2.8.0`, whereas `.venv_emotion` (Phase 5) uses `torch==2.16.0+cpu` and `huggingface_hub==2.9.0`.
   - Running each existing script in its own `.venv_*/Scripts/python.exe` via `subprocess.Popen()` eliminates dependency/DLL conflicts and releases each model's RAM immediately when its process exits.
2. **STT segments as master timeline & configurable speaker-overlap heuristics:**
   - Translation (`en_text -> hi_text`) needs complete phrases, so Whisper STT segments (`id = 0, 1, ...`) serve as the master timeline.
   - Overlapping or touching diarization intervals belonging to the **same speaker** are merged per speaker (`_merge_intervals`) before computing overlap durations inside `[s_start, s_end]`, preventing double-counting and capping each speaker's unique overlap at the STT segment duration. Intervals belonging to **different speakers** are never merged, preserving genuine cross-speaker overlap.
   - `speaker_top_share` and `speaker_stt_coverage` are computed from unrounded floats and rounded only when writing JSON.
   - Both defaults — `--speaker-overlap-threshold 0.55` (`55%` share) and `--min-speaker-coverage 0.20` (`20%` segment coverage) — are **initial configurable heuristics, not validated accuracy thresholds**. When overlap is missing (`no_diarization_overlap`), tiny (`< 0.1 s`, `insufficient_overlap`), low-coverage (`< 0.20`, `insufficient_coverage`), or split too evenly (`top_share < 0.55`, `ambiguous_multi_speaker`), the pipeline assigns **`UNKNOWN`** instead of guessing.
3. **Independent stage failure handling:**
   - Fatal exit (`1`): missing, 0-byte, unsupported, or corrupt audio, or STT failure (no master timeline).
   - No speech (`0`): 0 spoken STT segments -> short-circuits before calling Diarization, Gemini Translation, or HuBERT Emotion (`pipeline_status="no_speech_detected"`).
   - Partial success (`2`): if Diarization, Translation, or Emotion fails, remaining independent stages still run and the combined JSON/TXT is saved with `null` / explicit failure statuses (never fabricating fake speakers, Hindi text, or `"neutral"` emotion).
4. **Emotion alignment transparency:**
   - Whisper sentence bounds and HuBERT `5.0 s` / `1.0 s` overlapping windows can cover different intervals. Each segment preserves `emotion_alignment_note`, `emotion_window_status_counts`, `emotion_confidence`, `emotion_status` (`confident`/`uncertain`), and every original window inside `emotion_windows[]` (with `owned_start`, `owned_end`, and `effective_duration`).
5. **Honest Peak RSS reporting:**
   - Windows `.venv_*/Scripts/python.exe` is a tiny (`~4.5 MiB`) redirector stub process, so measuring the stub handle from the parent orchestrator would be misleading. Therefore, `peak_rss_mb` is populated **only** from stages that measure `PeakWorkingSetSize` inside the actual worker interpreter (**Diarization** and **Emotion**); **STT** and **Translation** store `null` until those modules self-report RSS.

---

## 3. Verification & Integration Test Results (`threads=4`, `overlap_threshold=0.55`, `min_coverage=0.20`, `confidence_threshold=0.55`)

| Test | Input | Duration | Exit | Pipeline Status | STT Time | Diar Time (Peak RSS) | Trans Time | Emo Time (Peak RSS) | Total Time |
|---|---|---:|---:|---|---:|---|---:|---|---:|
| **Test 1 (Single WAV)** | `diarization/input/test1_single_jfk.wav` | `11.000 s` | `0` | `completed` (`2` segs) | `5.28 s` | `1.95 s` (`184.53 MiB`) | `7.09 s` | `16.60 s` (`796.58 MiB`) | `31.31 s` |
| **Test 2 (Single MP3)** | `diarization/input/test1_single_jfk.mp3` | `11.000 s` | `0` | `completed` (`1` seg) | `6.75 s` | `1.40 s` (`181.49 MiB`) | `4.55 s` | `12.69 s` (`821.12 MiB`) | `25.99 s` |
| **Test 3 (2-speaker expressive EN)** | `pipeline/input/test_two_speakers_en.wav` (`crema_f_ang` + `crema_m_neu` + `crema_f_sad`) | `8.674 s` | `0` | `completed` (`3` segs, `2` speakers) | `18.59 s` | `4.48 s` (`122.30 MiB`) | `12.97 s` | `37.61 s` (`765.89 MiB`) | `74.31 s` |
| **Test 4 (Pure silence)** | `pipeline/input/test_silence.wav` | `2.000 s` | `0` | `no_speech_detected` (`0` segs) | `4.01 s` | `skipped` | `skipped` | `skipped` | `4.60 s` |
| **Failure test: Translation offline** | `test1_single_jfk.wav` *(earlier run prior to coverage tweak)* | `11.000 s` | `2` | `partial_success` (`hi_text=null`, STT+Diar+Emo preserved) | `4.59 s` | `3.37 s` (`183.38 MiB`) | `failed` (`APIConnectionError`) | `65.77 s` (`796.58 MiB`) | `78.37 s` |
| **Failure test: Emotion missing model** | `test1_single_jfk.wav` *(earlier run prior to coverage tweak)* | `11.000 s` | `2` | `partial_success` (`emotion=null`, STT+Diar+Trans preserved) | `4.40 s` | `1.18 s` (`183.29 MiB`) | `3.55 s` | `failed` (`model directory not found`) | `16.59 s` |
| **Invalid inputs & args** | `empty.wav`, `does_not_exist.wav`, `corrupt.mp3`, `--min-speaker-coverage 1.5` | — | `1` | Rejected cleanly before loading models | — | — | — | — | — |
| **Unit tests (`test_phase6_align.py`)** | `13` cases (8 original + `0.15s/10s` low coverage -> `UNKNOWN`, sufficient coverage -> `confident`, same-speaker overlap/touching merge, cross-speaker overlap preserved, unrounded `top_share`) | — | `0` | `13/13` passed | — | — | — | — | — |

### Notable Observed Details
- In **Test 3 (`test_two_speakers_en.wav`)**, the pipeline separated both speakers across 3 turns: `[00] SPEAKER_00` (`angry`, `0.912`, `confident`), `[01] SPEAKER_01` (`neutral`, `0.544`, `uncertain`), and `[02] SPEAKER_00` (`dominant_with_overlap`: `SPEAKER_00=0.793s, SPEAKER_01=0.115s` due to STT starting slightly early at `4.59s`; raw `sad`, `0.466`, `uncertain` fallback to `neutral`), with clean Hindi translations for all three.
- In **Test 1 (`test1_single_jfk.wav`)**, segment `[00]` (`0.00 -> 8.00 s`) split into two emotion windows (`0–5 s` `owned=4.5 s` uncertain, `4–8 s` `owned=3.5 s` `ANGRY confident 0.615`), while segment `[01]` (`8.00 -> 11.00 s`) stayed single-window (`uncertain 0.402`).

---

## 4. Known Limitations & Unresolved Issues

1. **One speaker per STT segment:** If two speakers talk rapidly inside a single Whisper sentence, `align.py` either assigns the dominant speaker (`dominant_with_overlap` with a note) or `UNKNOWN` (`ambiguous_multi_speaker`) rather than splitting the translated English text.
2. **Heuristic thresholds (`0.55` share, `0.20` coverage):** Both values are initial configurable engineering heuristics, not validated against a large labeled multi-speaker dataset.
3. **Whisper sentence timestamps are approximate (`0.01 s` grid):** As seen in Test 3 segment `[02]`, Whisper's segment start can include brief trailing bleed from a previous turn, which can pull small secondary speaker overlaps or shift emotion confidence.
4. **Emotion recognition is English-only (4 classes) & conservative at `0.55`:** As documented in `test_e_notes.md`, HuBERT misses `fearful`/`surprised`/`disgusted`, can confuse emphatic speech with `angry` (e.g., JFK `win[01]`), and is unvalidated on Hindi audio.
5. **STT & Translation Peak RSS not reported:** Because Phase 2 (`transcribe.py`) and Phase 3 (`translate.py`) remain unmodified and Windows venv launchers spawn child processes behind a tiny stub, exact Peak RSS is currently recorded for Diarization (`122–185 MiB`) and Emotion (`766–821 MiB`) only.
6. **Subprocess startup overhead & Gemini dependency:** Running 4 sequential Python processes adds startup latency (`~15–31 s` typical on short clips, up to `74 s` under disk/network variance). Translation requires internet access and a valid `.env` `GEMINI_API_KEY`.
7. **Hindi TTS synthesis not connected yet:** Phase 6 outputs combined structured metadata (`JSON` + `TXT`); automated Hindi audio synthesis (`Mithi v1 Edge`) and final video/audio muxing belong to a future phase.
