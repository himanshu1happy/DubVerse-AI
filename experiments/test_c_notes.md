# DubVerse AI — Test C: English-to-Hindi Translation (Phase 3)

## 1. Objective & Scope

Validate context-aware English-to-Hindi dialogue translation using the official **Gemini API** (`google-genai` SDK + `gemini-3.5-flash-lite`) on the Free Tier (₹0 cost), strictly isolated from Phase 1 (TTS) and Phase 2 (STT).

- **Included in Test C:** Parse Phase 2 timestamped STT `.txt` transcripts (and plain conversational `.txt` lines), assign immutable segment IDs, translate segments together in contextual batches with Structured Outputs (JSON Schema), validate segment count/IDs/order, and export structured JSON + readable Hindi TXT.
- **Deferred (not implemented):** Phase 4 TTS integration, emotion detection, speaker identification, or Git commits (waiting for user review).

---

## 2. Environment & Isolation

- **Virtual environment:** `.venv_translate/` (`Python 3.11.9`, separate from `.venv/` and `.venv_stt/`)
- **Phase 1 & Phase 2 status:** Existing Phase 1 and Phase 2 files left untouched.
- **Note on user pre-work:** `.env` (`GEMINI_API_KEY`) and `test_gemini.py` were created by the user prior to Phase 3 automation, and `google-genai==3.12.0` + `python-dotenv==1.2.5` were also present in `.venv/` (verified clean with `pip check`). Phase 3 keeps its own isolated `.venv_translate/` and `requirements_translate.txt`.
- **Secrets handling:** `GEMINI_API_KEY` is loaded from `.env` via `python-dotenv`; `.env` is excluded in `.gitignore` and never printed or hardcoded.

---

## 3. Model & SDK Configuration

- **SDK:** `google-genai==3.12.0` (official Python SDK, Interactions API `client.interactions.create`)
- **Model:** `gemini-3.5-flash-lite`
- **Other dependencies (`requirements_translate.txt`):** `python-dotenv==1.2.5`, `pydantic==2.14.4`
- **Structured Output & Context Design:**
  - Pydantic schema (`TranslationResponse` -> `list[TranslatedSegment(id, hi_text)]`) enforced via `response_format={"type": "text", "mime_type": "application/json", "schema": ...}`.
  - `store=False` passed on interaction calls.
  - Segments sent in batches (`batch_size=20`) with up to 3 prior segments as read-only continuity context (`prior_context_do_not_translate`), plus each segment's `duration_sec`.
  - Strict validation rejects empty responses, reordered/missing IDs, or blank translations; input timestamps (`start_ts`, `end_ts`, `start`, `end`, `duration`) are preserved verbatim.

---

## 4. Commands Used (Git Bash)

1. **Create isolated `.venv_translate` and install dependencies:**
   ```bash
   ./.venv_translate/Scripts/python.exe -m pip install -r ./requirements_translate.txt
   ./.venv_translate/Scripts/python.exe -m pip check
   ```
2. **Test 1 — Phase 2 reference transcript (`stt/output/transcript_en.txt`):**
   ```bash
   ./.venv_translate/Scripts/python.exe ./translate/translate.py --input ./stt/output/transcript_en.txt
   ```
3. **Test 2 — Phase 2 multi-segment MP3 transcript (`stt/output/jfk_29s.txt`):**
   ```bash
   ./.venv_translate/Scripts/python.exe ./translate/translate.py --input ./stt/output/jfk_29s.txt
   ```
4. **Test 3 — Multi-turn conversational English sample (`translate/input/conversational_en.txt`):**
   ```bash
   ./.venv_translate/Scripts/python.exe ./translate/translate.py --input ./translate/input/conversational_en.txt
   ```

---

## 5. Test Results & Quality Audit

| Test | Input File | Segments | Timestamps Preserved | API Latency | Outputs |
|---|---|---|---|---|---|
| **Test 1** | `stt/output/transcript_en.txt` | `1` | Yes (`00:00.00 -> 00:11.00`) | `3.29 s` | `translate/output/transcript_en_hi.json`, `.txt` |
| **Test 2** | `stt/output/jfk_29s.txt` | `2` | Yes (`00:00.18 -> 00:10.18`, `00:10.18 -> 00:28.32`) | `2.13 s` | `translate/output/jfk_29s_hi.json`, `.txt` |
| **Test 3** | `translate/input/conversational_en.txt` | `5` | `N/A` (`has_timestamps=false`) | `2.09 s` | `translate/output/conversational_en_hi.json`, `.txt` |

### Translation Quality Notes
- **Grammar & naturalness:** Clean, natural Devanagari Hindi suitable for voice dubbing (e.g., conversational vocabulary like *लेट*, *चाबियाँ*, *लैपटॉप*, *ट्रैफिक*, *कॉफी*).
- **Pronoun consistency:**
  - Formal speech (`jfk_29s.txt`): consistently maintained polite *आप / आपका / आपके* across segments `[0]` and `[1]`.
  - Casual conversation (`conversational_en.txt`): consistently maintained informal *तुम / तुम्हें / करो* across segments `[0]`–`[4]`.
- **Minor translation nuances observed (manual review):**
  - In `jfk_29s_hi` segment `[1]`, `"दुनिया के मेरे हमवतन नागरिकों"` could be improved to `"दुनिया भर के मेरे साथी नागरिकों"` (*हमवतन* usually refers to compatriots).
  - In `conversational_en_hi` segment `[1]`, `"बस थोड़ा सा!"` could be improved to `"बस हो गया!"` depending on conversational context.
  - In `conversational_en_hi` segment `[3]`, `"शॉर्टकट वाले रास्ते"` is not always equivalent to `"side road"`.

---

## 6. Issues & Notes

- **Sandbox network restriction:** API calls require internet access (`generativelanguage.googleapis.com` failed DNS resolution inside the network-restricted sandbox and succeeded outside it).
- **Schema & ID validation:** All 3 test runs returned valid JSON matching `TranslationResponse` with exact segment ID ordering and zero missing segments.
