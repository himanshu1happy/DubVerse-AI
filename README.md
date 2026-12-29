# DubVerse AI — Test A (Local Hindi Text-to-Speech)

Isolated CPU-only experiment testing natural Hindi speech generation locally using the open-source **Mithi v1 Edge** (`Oomni/mithi-v1-edge`) text-to-speech model on Windows (₹0 cost, no GPU required).

## Project Structure

```text
DubVerse AI/
├── .venv/                  # Python 3.11.9 CPU-only virtual environment (ignored in Git)
├── mithi-v1-edge/          # Official Oomni/mithi-v1-edge model & run.py (ignored in Git; downloaded locally)
├── test_outputs/           # Generated Hindi WAV samples (future outputs ignored in Git)
│   ├── test_female.wav     # Test A reference female voice: charvi (tracked)
│   └── test_male.wav       # Test A reference male voice: satvik (tracked)
├── experiments/
│   └── test_a_notes.md     # Setup log, timings, errors & fixes
├── generate_samples.py     # Simple beginner-friendly CPU generation script
├── requirements.txt        # Verified CPU-compatible dependencies
├── .gitignore              # Excludes .venv, model weights, caches, secrets, and future media
└── README.md
```

## Setup Instructions (Windows CPU)

**Prerequisites:** Windows 64-bit, **Python 3.11 (64-bit)** installed, and ~1.2 GB free disk space (for `.venv` packages + downloaded model files).

1. **Create a Python 3.11 virtual environment (`.venv`):**
   ```powershell
   py -3.11 -m venv .venv
   ```
   *(If `py -3.11` is not on your launcher, point directly to your Python 3.11 executable, e.g.: `& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv`.)*

   Optional PowerShell activation (Windows restricts `.ps1` scripts by default, so bypass for the current terminal session only, or skip activation and call `.\.venv\Scripts\python.exe` directly):
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install CPU-only dependencies and the spaCy English pipeline:**
   Dependencies are pinned in `requirements.txt` for **CPU-only execution** (`torch==2.15.0+cpu` from the PyTorch CPU index, avoiding GPU/CUDA libraries and preserving `torch.jit.script` needed by `misaki[en]` / `curated-transformers`):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m spacy download en_core_web_sm
   ```

3. **Download the Mithi v1 Edge model (`Oomni/mithi-v1-edge`):**
   Model weights are not stored in Git; download them into `mithi-v1-edge/` using `huggingface_hub` (installed in step 2):
   ```powershell
   .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Oomni/mithi-v1-edge', local_dir='mithi-v1-edge')"
   ```

4. **Generate the Hindi audio samples:**
   ```powershell
   .\.venv\Scripts\python.exe .\generate_samples.py
   ```
   This saves `test_outputs/test_female.wav` (`charvi`) and `test_outputs/test_male.wav` (`satvik`) using 4 CPU threads.

   Or run the official `mithi-v1-edge/run.py` CLI directly on CPU (set `PYTHONUTF8=1` in PowerShell so Devanagari text stays UTF-8):
   ```powershell
   $env:PYTHONUTF8 = "1"
   .\.venv\Scripts\python.exe .\mithi-v1-edge\run.py --device cpu --threads 4 --lang hi --voice charvi --text "आज मौसम कितना अच्छा है! चलो, शाम को कहीं बाहर घूमने चलते हैं।" --out test_outputs\test_female.wav
   ```

## How the Python Code Generates Speech (Beginner Walkthrough)

When you run `generate_samples.py`:

1. **Set CPU limits (`torch.set_num_threads(4)`)**: Tells PyTorch to run math operations on 4 CPU threads (matching the 4 Performance cores on your Intel Core i5-13420H) instead of looking for an NVIDIA GPU.
2. **Load the model (`Mithi(model_dir=..., device="cpu")`)**:
   - Loads compressed weights from `mithi-v1-edge/` into CPU RAM (`~0.8 s`):
     - `indic_encoder/` (`indic-bert` + SentencePiece) to understand sentence word context.
     - `writer.safetensors` (`ProsodyWriter`) to predict timing/durations, pitch, loudness, and pauses.
     - `decoder.safetensors` (Kokoro text encoder + iSTFTNet acoustic decoder) to turn phonemes + prosody into audio waves.
     - `voices.safetensors` containing voice embeddings (`charvi`, `satvik`, etc.).
3. **Synthesize (`tts.synthesize(text, lang="hi", voice=...)`)**:
   - **Step A — Text Normalization:** Cleans punctuation/numbers using Mithi's built-in Maya text normalizer while preserving Hindi nukta characters.
   - **Step B — Grapheme-to-Phoneme (G2P):** Converts Hindi Devanagari words into phonetic sound symbols using `espeak-ng` (bundled via `espeakng-loader`) and `misaki`.
   - **Step C — Meaning & Prosody:** `indic-bert` encodes word meanings, and `ProsodyWriter` predicts how long each sound lasts, its pitch curve, and where pauses go.
   - **Step D — Audio Waveform:** The Kokoro decoder converts those aligned representations into a 24,000 Hz audio waveform (`numpy` array).
4. **Save to WAV (`tts.save(audio, output_path)`)**: Writes the array using `soundfile` as a standard playable 24 kHz mono 16-bit WAV file inside `test_outputs/`.

## Prepared Sentences for Next Evaluation

Recorded in [experiments/test_a_notes.md](experiments/test_a_notes.md) for testing naturalness across different tones (without emotion control yet):

1. नमस्ते, आप कैसे हैं? मुझे आपसे कुछ जरूरी बात करनी है।
2. मुझे नहीं लगता कि हमें यहाँ रुकना चाहिए। हमें अभी निकलना होगा।
3. क्या तुमने सच में ऐसा किया? मुझे यकीन नहीं हो रहा!
4. मुझे माफ कर दो। मैं तुम्हें कभी दुख नहीं पहुँचाना चाहता था।
5. अगर तुमने दोबारा ऐसा किया, तो इसके परिणाम बहुत बुरे होंगे।
