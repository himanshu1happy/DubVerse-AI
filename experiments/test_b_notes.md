# DubVerse AI — Test B: Local Speech-to-Text (Phase 2 STT)

## 1. Objective & Scope

Validate local, zero-cost, CPU-only English speech-to-text transcription with segment timestamps using `faster-whisper`, kept strictly isolated from Phase 1 (Mithi TTS).

- **Included in Test B:** English audio input → English text + segment timestamps → readable `.txt` transcript output.
- **Deferred (not implemented):** Translation, emotion detection, speaker diarization, video dubbing, or `large-v3-turbo` benchmarking.

---

## 2. Environment & Isolation

- **Virtual environment:** `.venv_stt/` (separate from Phase 1 `.venv/`, which was not modified)
- **Virtual environment size:** `333,374,994` bytes (~317.92 MiB)
- **Python version:** `Python 3.11.9`
- **Hardware:** Intel Core i5-13420H (13th Gen, 12 logical processors), 16 GB RAM, CPU-only (no CUDA/GPU packages)

---

## 3. Model & CPU Configuration

- **Engine:** `faster-whisper==1.2.1` + `ctranslate2==4.9.5` + `onnxruntime==1.32.0` + `av==18.1.1`
- **Model:** `Systran/faster-whisper-small` (`model_size="small"`)
- **Model cache location:** `stt/models/` (ignored in `.gitignore`)
- **Model disk size:** `486,213,474` bytes (~463.69 MiB / ~486.2 MB decimal)
- **CPU settings:**
  - `device="cpu"`
  - `compute_type="int8"`
  - `cpu_threads=4`
  - `vad_filter=True` (Silero VAD via `onnxruntime` skips non-speech segments)
  - `language="en"`, `task="transcribe"`, `beam_size=5`

---

## 4. Installed Dependencies (`requirements_stt.txt`)

| Package | Version | Purpose |
|---|---|---|
| `faster-whisper` | `1.2.1` | Whisper inference API over CTranslate2 |
| `ctranslate2` | `4.9.5` | C++ CPU inference engine supporting `int8` quantization |
| `onnxruntime` | `1.32.0` | CPU execution for Silero VAD (`vad_filter=True`) |
| `av` | `18.1.1` | PyAV audio/media decoding (bundles FFmpeg libraries on Windows) |
| `huggingface-hub` | `2.8.0` | Downloading `Systran/faster-whisper-small` |
| `tokenizers` | `0.23.3` | Whisper tokenizer loading |
| `numpy` | `2.4.6` | Numerical array handling |
| `tqdm` | `4.70.2` | Download progress bars |

Verified with `.\.venv_stt\Scripts\python.exe -m pip check` → `No broken requirements found.`

---

## 5. Commands Used

1. **Create isolated Python 3.11 `.venv_stt` and folders:**
   ```powershell
   & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv_stt
   New-Item -ItemType Directory -Path "stt", "stt\input", "stt\output" -Force
   ```
2. **Install `faster-whisper` CPU dependencies:**
   ```powershell
   .\.venv_stt\Scripts\python.exe -m pip install faster-whisper
   .\.venv_stt\Scripts\python.exe -m pip check
   ```
3. **Download real English test clip (`jfk.flac` from `SYSTRAN/faster-whisper` test fixtures):**
   ```powershell
   .\.venv_stt\Scripts\python.exe -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/tests/data/jfk.flac', r'stt\input\jfk.flac')"
   ```
4. **Run STT transcription:**
   ```powershell
   .\.venv_stt\Scripts\python.exe .\stt\transcribe.py
   ```

---

## 6. Test Results & Timings

### Test 1: Short Reference Clip (`stt/input/jfk.flac`)
- **Test audio:** `stt/input/jfk.flac` (`11.00 s`, `1,152,693` bytes)
- **Output transcript:** `stt/output/transcript_en.txt`
- **Detected language:** `en` (`prob=1.00`)

| Run | Model Ready Time | Transcription Time | Speed vs Real-Time |
|---|---|---|---|
| **Run 1 (cold + initial Hugging Face download)** | `479.87 s` | `2.13 s` | ~5.16× real-time |
| **Run 2 (offline from local cache `stt/models/`)** | `1.37 s` | `1.84 s` | ~5.98× real-time |

**Transcribed output:**
```text
[00:00.00 -> 00:11.00] And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

### Test 2: Real-World MP3 Clip (`29.02 s`, two spoken sentences + applause gap)
- **Test audio:** `29.02 s` 128 kbps MP3 (`vidssave.com John F. Kennedy_ _Ask not what your country can do for you._ 128KBPS.mp3`)
- **Command run:** `./.venv_stt/Scripts/python.exe ./stt/transcribe.py --audio ... --out ./stt/output/jfk_29s.txt`
- **Detected language:** `en` (`prob=1.00`)
- **Model load time:** `1.64 s`
- **Transcription time:** **`2.02 s`** (~14.37× real-time on CPU `int8` with 4 threads)
- **Transcribed output:**
```text
[00:00.18 -> 00:10.18] And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
[00:10.18 -> 00:28.32] My fellow citizens of the world, ask not what America will do for you, but what together we can do for the freedom of man.
```
- **Observation for future dubbing alignment:** Both sentences were transcribed accurately, and PyAV (`av`) decoded `.mp3` directly without system FFmpeg. Note that segment 2 started at `00:10.18` (including the `~00:11–00:16` applause before speech resumed at `00:16`); enabling `word_timestamps=True` or tuning VAD thresholds can tighten speech-onset boundaries when dubbing video later.

---

## 7. Warnings & Notes

1. **Windows symlink warning on first download:** `huggingface_hub` emitted a non-fatal warning (`caching files will still work...`) because Windows Developer Mode is not enabled for symlinks. Subsequent offline runs loaded `stt/models/` in `1.37 s` with no warnings.
2. **No system FFmpeg needed:** Even without `ffmpeg` on `PATH`, `av` (`18.1.1`) decoded both `.flac` and `.mp3` directly.
3. **What is not tested yet:** Multi-minute recordings, multi-speaker overlapping conversations, heavy background noise, Indian English accents, Hindi transcription, and `large-v3-turbo` benchmarking.
