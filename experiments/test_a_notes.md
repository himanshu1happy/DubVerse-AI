# DubVerse AI — Test A: Local Hindi TTS Experiment Notes

## 1. Model Information

- **Model repository:** [`Oomni/mithi-v1-edge`](https://huggingface.co/Oomni/mithi-v1-edge)
- **Model name & version:** `mithi-v1-edge` `1.0.0` (from `mithi-v1-edge/config.json`)
- **Architecture:** ~47.6M total parameters across quantized weights (`decoder.safetensors` and `writer.safetensors` in `int8`, `indic_encoder/model.safetensors` in `int4`, `voices.safetensors` in `bf16`)
- **Output format:** 24,000 Hz (24 kHz) mono PCM-16 WAV
- **License:** Apache 2.0 (free and open-source)
- **Tested voices:**
  - Female: `charvi`
  - Male: `satvik`

---

## 2. Hardware & Environment

- **CPU:** Intel Core i5-13420H (13th Gen; 12 logical processors detected)
- **RAM:** 16 GB
- **GPU:** Intel integrated graphics (CPU-only setup, `torch.cuda.is_available() == False`)
- **OS:** Windows 10/11 (64-bit)
- **Python version:** `Python 3.11.9` (`C:\Users\HIMANSHU\AppData\Local\Programs\Python\Python311\python.exe`)
- **Virtual environment:** `.venv/` (using `Python 3.11.9`, `pip 24.0`)

---

## 3. CPU Configuration

- **Execution device:** `device="cpu"` explicitly passed to `Mithi(model_dir=MODEL_DIR, device="cpu")`.
- **Thread count:** `torch.set_num_threads(4)`.
  - Why 4 threads: The Intel Core i5-13420H is a hybrid processor (4 Performance cores + 4 Efficient cores, 12 logical processors). Using 4 threads matches the Performance cores and follows the official `mithi-v1-edge` CPU example (`--threads 4`), keeping CPU usage controlled and fast without thread contention.
- **No GPU libraries installed:** PyTorch was installed from the official PyTorch CPU wheel index (`https://download.pytorch.org/whl/cpu`), with zero `nvidia-*`, `cuda`, or `cupy` packages in `.venv`.

---

## 4. Installed Dependencies

Core direct packages and verified versions in `.venv`:

| Package | Version | Purpose |
|---|---|---|
| `torch` | `2.15.0+cpu` | CPU tensor & neural network execution |
| `transformers` | `5.27.1` | `AlbertConfig` / `AlbertModel` for `indic-bert` text encoder |
| `safetensors` | `0.8.0` | Loading compressed model weights safely |
| `sentencepiece` | `0.2.3` | Subword tokenization for `indic-bert` |
| `numpy` | `2.4.6` | Waveform array processing |
| `soundfile` | `0.14.0` | Writing 24 kHz PCM-16 WAV files |
| `misaki` (`misaki[en]`) | `0.9.4` | Grapheme-to-phoneme (G2P) engine |
| `espeakng-loader` | `0.2.4` | Bundled `espeak-ng` runtime & data (no system install needed) |
| `phonemizer-fork` | `3.3.2` | `espeak-ng` Python wrapper |
| `spacy` | `3.8.21` | NLP pipeline required by `misaki[en]` |
| `en-core-web-sm` | `3.8.0` | English pipeline used by `misaki.en.G2P` |
| `num2words` | `0.5.14` | Number-to-word expansion |
| `huggingface_hub` | `2.8.0` | Downloading `Oomni/mithi-v1-edge` locally |

*(Transitive dependencies such as `curated-transformers==0.1.1`, `spacy-curated-transformers==0.3.1`, `tokenizers==0.23.3`, `thinc==10.0.0`, `blis==1.3.4`, `pydantic==2.14.4`, etc. were also installed automatically and verified with `pip check` -> `No broken requirements found.`)*

---

## 5. Model Download Size

Measured inside `mithi-v1-edge/`:

- **Core model weights + tokenizer** (`*.safetensors` + `indic_encoder/*`): **46,021,307 bytes (43.89 MiB / ~46.0 MB decimal)**
  - `decoder.safetensors`: 19,736,732 bytes
  - `writer.safetensors`: 7,020,676 bytes
  - `voices.safetensors`: 5,840 bytes
  - `indic_encoder/model.safetensors`: 12,011,104 bytes
  - `indic_encoder/spiece.model`: 5,646,064 bytes
  - `indic_encoder/old2new.npy`: 1,600,128 bytes
  - `indic_encoder/config.json`: 763 bytes
- **Full repository excluding `.cache/`** (additionally includes `onnx/` browser-demo files = 40,790,402 bytes, plus `run.py`, `config.json`, `README.md`, `LICENSE`): **87,553,450 bytes (83.50 MiB / ~87.6 MB decimal)**

---

## 6. Commands Used

1. **Create and check Python 3.11 virtual environment:**
   ```powershell
   & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
   .\.venv\Scripts\python.exe --version
   ```
2. **Install `huggingface_hub` and download the official model files:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -U huggingface_hub
   .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download('Oomni/mithi-v1-edge', local_dir='mithi-v1-edge'))"
   ```
3. **Install CPU-only PyTorch and official dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install "transformers>=5.0" "safetensors>=0.4" "sentencepiece>=0.2" "numpy>=1.26" "soundfile>=0.12" "misaki[en]>=0.9.4" "espeakng-loader>=0.2.4" "phonemizer-fork>=3.3.2" "spacy>=3.8" "num2words>=0.5"
   .\.venv\Scripts\python.exe -m spacy download en_core_web_sm
   ```
4. **Verify dependency integrity & generate Hindi samples:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip check
   .\.venv\Scripts\python.exe .\generate_samples.py
   ```

---

## 7. Results & Generation Times

- **Test sentence:** `"आज मौसम कितना अच्छा है! चलो, शाम को कहीं बाहर घूमने चलते हैं।"`
- **Model load time:** `0.80 s`

| Output File | Voice | Audio Duration | Generation Time | File Size | Audio Properties | Status |
|---|---|---|---|---|---|---|
| `test_outputs/test_female.wav` | `charvi` (Female) | `4.90 s` | `4.64 s` *(cold G2P/spaCy/eSpeak init)* | `235,244` bytes | `24000 Hz`, mono, `PCM_16`, RMS `0.0473`, peak `0.2557` | Success & verified |
| `test_outputs/test_male.wav` | `satvik` (Male) | `4.45 s` | `1.55 s` *(warm CPU inference)* | `213,644` bytes | `24000 Hz`, mono, `PCM_16`, RMS `0.0483`, peak `0.3159` | Success & verified |

- **Verification:** Both files exist in `test_outputs/`, are playable 24 kHz mono PCM-16 WAV files with healthy non-silent amplitude, and were directly audio-checked to confirm clear spoken Hindi matching the exact target sentence.

---

## 8. Errors Encountered & Solutions

1. **Missing Python 3.11 on initial check**
   - *Symptom:* Only `Python 3.14.3` was installed initially (`C:\Users\HIMANSHU\AppData\Local\Python\pythoncore-3.14-64`).
   - *Why it mattered:* Core NLP/ML dependencies such as `spacy` (`blis`, `thinc`) frequently lack prebuilt Windows wheels or fail C/Pydantic compatibility on Python 3.14.
   - *Solution:* Installed `Python 3.11.9` side-by-side and recreated `.venv` using Python 3.11.9. All binary wheels installed cleanly without compiling from source.

2. **PowerShell `Activate.ps1` blocked by Windows execution policy**
   - *Symptom:* `& ".\.venv\Scripts\Activate.ps1"` failed with `PSSecurityException` (`running scripts is disabled on this system`).
   - *Solution:* Invoked the virtual environment executables directly (`.\.venv\Scripts\python.exe`), or used a process-only policy bypass (`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; . .\.venv\Scripts\Activate.ps1`) when activating interactively.

3. **`AttributeError: module 'torch.jit' has no attribute 'script'` in `spacy` / `misaki[en]`**
   - *Symptom:* Both `python -m spacy download en_core_web_sm` and `spacy.load("en_core_web_sm")` crashed inside `curated_transformers/models/output.py` line 9 (`@torch.jit.script`).
   - *Root cause:* Installing `"torch>=2.4"` initially resolved to `torch==2.16.0+cpu`, which removed `torch.jit.script` from `torch/jit/__init__.py`. However, `misaki[en]==0.9.4` pulls `spacy-curated-transformers==0.3.1` -> `curated-transformers==0.1.1`, and `spacy` automatically loads all installed entry-point plugins whenever its CLI starts or `spacy.load()` initializes.
   - *Solution:* Installed `en_core_web_sm` via `spacy.cli.download('en_core_web_sm')` and switched `torch` from `2.16.0+cpu` to `2.15.0+cpu` (`--index-url https://download.pytorch.org/whl/cpu`). PyTorch `2.15.0+cpu` still exports `torch.jit.script` (emitting only a standard `FutureWarning`) while meeting `torch>=2.4` and `transformers>=5.0` (`torch>=2.6`). After this change, `pip check`, `python -m spacy info`, and `mithi-v1-edge/run.py` all worked cleanly.

---

## 9. Prepared Test Sentences for Next Evaluation (Not Yet Emotion-Controlled)

These five Hindi sentences are prepared for the next naturalness listening pass:

1. `नमस्ते, आप कैसे हैं? मुझे आपसे कुछ जरूरी बात करनी है।`
2. `मुझे नहीं लगता कि हमें यहाँ रुकना चाहिए। हमें अभी निकलना होगा।`
3. `क्या तुमने सच में ऐसा किया? मुझे यकीन नहीं हो रहा!`
4. `मुझे माफ कर दो। मैं तुम्हें कभी दुख नहीं पहुँचाना चाहता था।`
5. `अगर तुमने दोबारा ऐसा किया, तो इसके परिणाम बहुत बुरे होंगे।`
