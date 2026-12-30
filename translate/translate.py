import argparse
import json
import os
import re
import time
from typing import Optional

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

TRANSLATE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(TRANSLATE_DIR)
DEFAULT_INPUT = os.path.join(PROJECT_DIR, "stt", "output", "transcript_en.txt")
OUTPUT_DIR = os.path.join(TRANSLATE_DIR, "output")
DEFAULT_MODEL = "gemini-3.5-flash-lite"

SEGMENT_LINE_RE = re.compile(r"^\[(\d{2}:\d{2}\.\d{2})\s*->\s*(\d{2}:\d{2}\.\d{2})\]\s*(.+)$")

SYSTEM_INSTRUCTION = """You are an expert English-to-Hindi dubbing translator for video localization.

Translate each numbered English dialogue segment into natural, conversational spoken Hindi (Devanagari script).

Rules:
1. Preserve the exact meaning, emotion, and tone of the original dialogue.
2. Use natural spoken Hindi suitable for voice dubbing (avoid stiff textbook phrasing).
3. Keep pronouns and politeness register (e.g., आप vs तुम) consistent across all segments of the dialogue.
4. Keep each segment concise enough to fit comfortably within its duration_sec window when provided.
5. Return one translation for every input segment ID, keeping the exact same IDs and order.
6. Return only the JSON object matching the required schema."""


class TranslatedSegment(BaseModel):
    id: int = Field(description="Exact segment ID from the input.")
    hi_text: str = Field(description="Natural conversational Hindi translation in Devanagari.")


class TranslationResponse(BaseModel):
    translations: list[TranslatedSegment] = Field(description="Ordered list matching every input segment ID.")


def parse_timestamp_seconds(ts: str) -> float:
    """Convert MM:SS.xx timestamp string to seconds."""
    minutes_str, secs_str = ts.split(":")
    return round(int(minutes_str) * 60 + float(secs_str), 2)


def parse_input_file(input_path: str) -> tuple[list[dict], bool]:
    """Parse STT timestamped lines or plain conversational English lines."""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        raw_lines = [line.strip() for line in f if line.strip()]

    timestamped_segments = []
    for line in raw_lines:
        match = SEGMENT_LINE_RE.match(line)
        if match:
            start_ts, end_ts, en_text = match.groups()
            start_sec = parse_timestamp_seconds(start_ts)
            end_sec = parse_timestamp_seconds(end_ts)
            timestamped_segments.append({
                "id": len(timestamped_segments),
                "start_ts": start_ts,
                "end_ts": end_ts,
                "start": start_sec,
                "end": end_sec,
                "duration": round(end_sec - start_sec, 2),
                "en_text": en_text.strip(),
            })

    if timestamped_segments:
        return timestamped_segments, True

    plain_segments = [
        {
            "id": idx,
            "start_ts": None,
            "end_ts": None,
            "start": None,
            "end": None,
            "duration": None,
            "en_text": line,
        }
        for idx, line in enumerate(raw_lines)
    ]
    if not plain_segments:
        raise ValueError(f"No translatable English segments found in: {input_path}")
    return plain_segments, False


def build_batch_prompt(batch: list[dict], prior_context: list[dict]) -> str:
    """Build a JSON prompt containing optional prior context and current segments to translate."""
    payload = {
        "prior_context_do_not_translate": [
            {"id": seg["id"], "en_text": seg["en_text"], "hi_text": seg["hi_text"]}
            for seg in prior_context
        ],
        "segments_to_translate": [
            {
                "id": seg["id"],
                "duration_sec": seg["duration"],
                "en_text": seg["en_text"],
            }
            for seg in batch
        ],
    }
    return (
        "Translate every item in 'segments_to_translate' from English to natural spoken Hindi.\n"
        "Use 'prior_context_do_not_translate' only to maintain tone, pronouns, and continuity.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def validate_batch(batch: list[dict], raw_output: Optional[str]) -> dict[int, str]:
    """Validate structured JSON output: exact count, exact ID order, and non-empty Hindi text."""
    if not raw_output:
        raise ValueError("Gemini API returned an empty response.")

    parsed = TranslationResponse.model_validate_json(raw_output)
    expected_ids = [seg["id"] for seg in batch]
    returned_ids = [item.id for item in parsed.translations]

    if returned_ids != expected_ids:
        raise ValueError(
            f"Segment ID mismatch or reordering. Expected {expected_ids}, got {returned_ids}."
        )

    translated_map: dict[int, str] = {}
    for seg, item in zip(batch, parsed.translations):
        hi_text = item.hi_text.strip()
        if seg["en_text"] and not hi_text:
            raise ValueError(f"Empty Hindi translation returned for segment id={seg['id']}.")
        translated_map[item.id] = hi_text
    return translated_map


def translate_segments(
    segments: list[dict],
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 20,
) -> tuple[list[dict], float]:
    """Translate segments in contextual batches while preserving IDs and timestamps."""
    load_dotenv(os.path.join(PROJECT_DIR, ".env"))
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env or your environment.")

    client = genai.Client(api_key=api_key)
    translated_segments = [dict(seg) for seg in segments]

    start_time = time.perf_counter()
    for start_idx in range(0, len(translated_segments), batch_size):
        batch = translated_segments[start_idx:start_idx + batch_size]
        prior_context = translated_segments[max(0, start_idx - 3):start_idx]
        prompt = build_batch_prompt(batch, prior_context)

        interaction = client.interactions.create(
            model=model_name,
            system_instruction=SYSTEM_INSTRUCTION,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": TranslationResponse.model_json_schema(),
            },
            store=False,
        )

        translated_map = validate_batch(batch, interaction.output_text)
        for seg in batch:
            seg["hi_text"] = translated_map[seg["id"]]

    elapsed = round(time.perf_counter() - start_time, 2)
    return translated_segments, elapsed


def write_outputs(
    input_path: str,
    out_prefix: str,
    segments: list[dict],
    has_timestamps: bool,
    model_name: str,
    elapsed_sec: float,
) -> tuple[str, str]:
    """Write structured JSON and readable Hindi TXT outputs."""
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    json_path = f"{out_prefix}.json"
    txt_path = f"{out_prefix}.txt"

    json_payload = {
        "source_file": os.path.relpath(input_path, PROJECT_DIR).replace("\\", "/"),
        "source_language": "en",
        "target_language": "hi",
        "translator": model_name,
        "has_timestamps": has_timestamps,
        "segment_count": len(segments),
        "translation_time_sec": elapsed_sec,
        "segments": segments,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, ensure_ascii=False, indent=2)

    txt_lines = [
        "DubVerse AI — Phase 3 Hindi Translation",
        f"Source File      : {json_payload['source_file']}",
        f"Model            : {model_name}",
        f"Segments         : {len(segments)}",
        f"Translation Time : {elapsed_sec:.2f} s",
        "",
        "--- Translated Segments ---",
    ]
    for seg in segments:
        if has_timestamps:
            txt_lines.append(f"[{seg['id']}] [{seg['start_ts']} -> {seg['end_ts']}] ({seg['duration']:.2f}s)")
        else:
            txt_lines.append(f"[{seg['id']}]")
        txt_lines.append(f"  EN: {seg['en_text']}")
        txt_lines.append(f"  HI: {seg['hi_text']}")

    txt_lines.extend([
        "",
        "--- Full Hindi Dialogue ---",
        " ".join(seg["hi_text"] for seg in segments),
        "",
    ])

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines))

    return json_path, txt_path


def main():
    parser = argparse.ArgumentParser(description="DubVerse AI Phase 3: English-to-Hindi Translation (Gemini API)")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to STT transcript .txt or plain English .txt")
    parser.add_argument("--out-prefix", default=None, help="Output path prefix without extension")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--batch-size", type=int, default=20, help="Segments per API request (default: 20)")
    args = parser.parse_args()

    segments, has_timestamps = parse_input_file(args.input)
    print(f"Parsed {len(segments)} segment(s) from {args.input} (timestamps={has_timestamps})")

    translated, elapsed = translate_segments(segments, model_name=args.model, batch_size=args.batch_size)

    stem = os.path.splitext(os.path.basename(args.input))[0]
    out_prefix = args.out_prefix or os.path.join(OUTPUT_DIR, f"{stem}_hi")
    json_path, txt_path = write_outputs(
        args.input, out_prefix, translated, has_timestamps, args.model, elapsed
    )

    print(f"Translated {len(translated)} segment(s) in {elapsed:.2f} s using {args.model}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved TXT : {txt_path}")


if __name__ == "__main__":
    main()
