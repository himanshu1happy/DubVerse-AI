# DubVerse AI — Test E: Local Speech Emotion Recognition (Phase 5)

## 1. Objective & Scope

Build and evaluate an isolated, ₹0-cost, CPU-only Speech Emotion Recognition (SER) module using **`superb/hubert-base-superb-er`**, following the Phase 5 selection evaluation between `SenseVoice-Small` int8 ONNX and `HuBERT`.

- **Included in Test E:**
  - Decode WAV/MP3 (and other PyAV-supported audio) to mono 16 kHz `float32`.
  - Classify whole clips or optional timestamped `--segments-json` slices on CPU (`threads=4` default).
  - Validate segment bounds cleanly (`end > start`, finite bounds, and non-empty clamp inside audio duration).
  - Keep segments `<= 5.0 s` intact as a single window, and split segments `> 5.0 s` into `5.0 s` overlapping windows (`1.0 s` overlap, `4.0 s` stride) while preserving original diarization/segment boundaries (`start`, `end`, `duration`) and speaker IDs.
  - Aggregate overlapping windows using **non-overlapping midpoint ownership** (`[owned_start, owned_end]`, `effective_duration`) so total owned duration equals the original segment duration with zero double-counting; skipped windows (`skipped_short_or_silent`) contribute zero scores and their owned span is never redistributed to neighboring windows.
  - Preserve **explicit status transparency** (`status: "confident" | "uncertain" | "skipped_short_or_silent"`, `window_status_counts`, `note="partial_windows_skipped"` on partially skipped segments, and top-level `status_counts`).
  - Measure inference time, RTF, and Windows Peak RSS (`psapi.GetProcessMemoryInfo`), and export structured JSON + readable TXT.
- **Deferred (not implemented yet):** Connecting emotion tags automatically to Phase 3 (`translate/`) or Phase 1 (`Mithi v1 Edge`, which has no `--emotion` flag), or creating Git commits (waiting for user review).

---

## 2. Model Selection Summary (SenseVoice vs HuBERT)

Before finalizing this module, we benchmarked both candidates sequentially on CPU (`4` threads) across **18 clips** (15 CREMA-D clips from 3 unseen actors `1001`/`1002`/`1003`, SenseVoice `en.wav`, `test1_single_jfk.wav`, and `test5_hindi_single.wav`):

- **`SenseVoice-Small` int8 ONNX (`sherpa-onnx 2.0.4`):** Fast and lightweight (`RTF 0.036–0.076`, `Peak RSS 404.74 MiB`), and transcribed CREMA-D English accurately (`"It's 11 o'clock."`), **but emitted `<|EMO_UNKNOWN|>` on 15/15 CREMA-D clips, `jfk_11s`, and `hindi_tts_3s`** (even with `language="en"`), giving `0%` usable emotion detection on CREMA-D. Unused SenseVoice assets were removed after the comparison.
- **`superb/hubert-base-superb-er` (`torch 2.16.0+cpu` + `transformers`):** Achieved **`10/13` (`76.9%`)** on 4-class CREMA-D (`4/4` neutral, `3/3` angry, `2/3` sad, `1/3` happy) at `RTF 0.087–0.170` with calibrated softmax probabilities, and was selected as the Phase 5 starting model.

---

## 3. Environment & Model (`requirements_emotion.txt`)

- **Virtual environment:** `.venv_emotion/` (`Python 3.11.9`, `1,016.24 MiB` on disk, isolated from Phases 1–4)
- **Model:** `superb/hubert-base-superb-er` (`Apache-2.0`, `~94.6M` parameters; `pytorch_model.bin` `378,360,273` bytes / `360.83 MiB`; `emotion/models/` total `360.84 MiB`).
- **Pinned dependencies (`requirements_emotion.txt`):**
  - `--extra-index-url https://download.pytorch.org/whl/cpu`
  - `torch==2.16.0+cpu`
  - `transformers==5.27.1`
  - `huggingface_hub==2.9.0`
  - `av==18.1.1`
  - `numpy==2.4.6`
- **Health check:** `pip check` -> `No broken requirements found.`

---

## 4. `detect_emotion.py` Test Results (`threshold=0.55`, `window=5.0s`, `overlap=1.0s`, `threads=4`)

| Test | Input | Duration | Windows / Owned Spans | Output (`emotion` / `status`) | Raw Emotion (Conf) | Infer Time | RTF | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| **Test 1a (Formal WAV)** | `test1_single_jfk.wav` | `11.000 s` | `3` wins (`4.5s + 4.0s + 2.5s = 11.0s`) | `neutral` / `uncertain` (`c=1, u=2, s=0`) | `angry` (`0.509`) | `1.212 s` | `0.110` | `819.82 MiB` |
| **Test 1b (Formal MP3)** | `test1_single_jfk.mp3` | `11.000 s` | `3` wins (`4.5s + 4.0s + 2.5s = 11.0s`) | `neutral` / `uncertain` (`c=1, u=2, s=0`) | `angry` (`0.449`) | `1.087 s` | `0.099` | `835.59 MiB` |
| **Test 2 (Female angry)** | `crema_f_ang.wav` | `2.736 s` | `1` win (`2.736 s`) | `angry` / `confident` (`c=1, u=0, s=0`) | `angry` (`0.956`) | `0.618 s` | `0.226` | `722.25 MiB` |
| **Test 3 (Female sad)** | `crema_f_sad.wav` | `2.736 s` | `1` win (`2.736 s`) | `sad` / `confident` (`c=1, u=0, s=0`) | `sad` (`0.675`) | `0.550 s` | `0.201` | `722.64 MiB` |
| **Test 4 (Male neutral)** | `crema_m_neu.wav` | `1.602 s` | `1` win (`1.602 s`) | `neutral` / `confident` (`c=1, u=0, s=0`) | `neutral` (`0.608`) | `0.436 s` | `0.272` | `731.52 MiB` |
| **Test 5 (Female happy)** | `crema_f_hap.wav` | `2.502 s` | `1` win (`2.502 s`) | `neutral` / `uncertain` (`c=0, u=1, s=0`) | `happy` (`0.499`) | `0.497 s` | `0.199` | `738.31 MiB` |
| **Test 6 (Diarized short turns)** | `test2_two_speakers.wav` + `test2_auto.json` | `15.950 s` | `6` segs, all `<= 5s` (`1` win each) | `6x neutral` (`1 confident`, `5 uncertain`) | `0.452–0.603` | `2.767 s` | `0.173` | `777.57 MiB` |
| **Test 7 (Mixed long + short turns)** | `test1_single_jfk.wav` + 2-turn JSON (`0–8.5s`, `8.5–11s`) | `11.000 s` | `[00]`: `2` wins (`4.5s + 4.0s = 8.5s`); `[01]`: `1` win (`2.5s`) | `[00]` `neutral`/`uncertain` (`c=1, u=1, s=0`); `[01]` `neutral`/`uncertain` | `0.518`, `0.338` | `2.045 s` | `0.186` | `810.08 MiB` |
| **Test 8 (Partial-silent window)** | `partial_silent.wav` (`2.74s` angry + silence to `9.0s`) | `9.000 s` | `2` wins (`4.5s` active + `4.5s` skipped = `9.0s`) | `angry` / `confident` (`c=1, u=0, s=1`, `note="partial_windows_skipped"`) | `angry` (`0.905`) | `0.895 s` | `0.099` | `739.13 MiB` |
| **Validation (bad inputs & args)** | `empty.wav`, corrupt MP3, `bad_seg_equal.json` (`2==2`), `bad_seg_inverted.json` (`5>2`), `bad_seg_oob.json` (`[25,30]`), `--confidence-threshold 1.5`, `--threads 0`, `--window-sec 0`, `--window-overlap 5`, `--window-overlap -1` | — | Clean error messages; zero-weight edge unit test passed (`zero_weight_fallback_equal_avg`) | — | Exit `1` | — | — |

---

## 5. Understood Limitations (Critical Before Pipeline Integration)

1. **4-class vocabulary only (`neutral`, `happy`, `angry`, `sad`):**
   - `fearful`, `surprised`, and `disgusted` do not exist in HuBERT-SUPERB-ER. During evaluation, `crema_m_fea` (`fearful`) scored `angry (0.881)` and `crema_m_dis` (`disgusted`) scored `angry (0.475)`.
2. **Uncertainty vs genuine `neutral` (`status` + `window_status_counts`):**
   - Because `--confidence-threshold 0.55` defaults uncertain predictions (`confidence < 0.55`) to `emotion="neutral"`, downstream code **must check `status == "confident"`** rather than assuming `emotion == "neutral"` means confirmed neutral speech.
   - Raising the threshold catches low-confidence false positives on formal speech (`test1_jfk_wav`: `angry 0.509 -> uncertain`), **at the cost of marking moderate-confidence `happy` as `uncertain` (`test5_crema_happy`: `0.499`)**.
3. **Overlap-aware sliding windows (`5.0 s` window, `1.0 s` overlap):**
   - Segments `<= 5.0 s` remain single-window predictions; segments `> 5.0 s` split into `5.0 s` windows stepping every `4.0 s` (`1.0 s` overlap) without changing original segment/diarization boundaries or speaker IDs.
   - Midpoint ownership assigns each chronological window a disjoint `[owned_start, owned_end]` span (`sum(effective_duration) == segment_duration`), eliminating overlap double-counting and excluding skipped windows without redistributing silent audio to neighboring windows.
   - High-energy/emphatic speech can still cause false `angry` spikes in individual windows (`crema_m_hap` `0.919`, `test1_jfk_wav win[01]` `0.636`).
4. **English-only training domain (Hindi predictions are unvalidated):**
   - `superb/hubert-base-superb-er` is fine-tuned exclusively on **English** speech (**IEMOCAP**).
   - **Test 6 (`test2_two_speakers.wav`, Hindi TTS) verifies only timestamp preservation, windowing mechanics, and JSON execution — NOT Hindi emotion accuracy.** HuBERT's predictions on Hindi or other non-English speech must not be treated as validated. Real-world noisy English videos and Indian English accents also remain untested.
5. **Memory & dependency footprint:**
   - Standalone CLI Peak RSS is **722–836 MiB** (`1,016.24 MiB` venv + `360.84 MiB` weights), comfortable on 16 GB RAM individually, **but should run sequentially (not resident alongside Mithi TTS + `faster-whisper`)** during full pipeline execution.
6. **Downstream Phase 1/Phase 3 design guidance:**
   - Since `Mithi v1 Edge` has no `--emotion` control flag, emotion metadata passed to Phase 3 Gemini translation should act as a **soft context hint only when `status == "confident"`**, paired with transcript text rather than overriding dialogue meaning.
