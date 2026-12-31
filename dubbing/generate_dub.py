"""Phase 7: Generate a continuous Hindi dubbed WAV track from Phase 6 pipeline JSON.

Reuses the local Phase 1 Mithi v1 Edge model inside .venv/ (CPU-only, no new deps).
Does not modify Phases 1-6. Does not apply emotion control (Mithi has no emotion API).
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import sys
import time
from typing import Any, Optional

import numpy as np
import soundfile as sf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from dubbing.timeline import (  # noqa: E402
    DEFAULT_MAX_SPEED_RATIO,
    DEFAULT_MIN_GAP_SEC,
    DEFAULT_SR,
    DEFAULT_VOICE,
    assemble_wav_buffer,
    parse_voice_map,
    place_segments_on_timeline,
    resolve_speaker_voice,
)

DEFAULT_MODEL_DIR = os.path.join(PROJECT_DIR, "mithi-v1-edge")
DEFAULT_OUT_WAV = os.path.join(SCRIPT_DIR, "output", "dubbed_audio.wav")

EMOTION_FIELDS = (
    "emotion",
    "raw_emotion",
    "emotion_confidence",
    "emotion_status",
    "emotion_low_confidence",
    "emotion_fallback_applied",
    "emotion_note",
    "emotion_scores",
    "emotion_window_status_counts",
    "emotion_alignment_note",
    "emotion_num_windows",
    "emotion_windows",
)


def get_peak_rss_mb() -> Optional[float]:
    """Return current process PeakWorkingSetSize in MiB on Windows."""
    if os.name != "nt":
        return None
    try:

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        k32_get_mem = kernel32.K32GetProcessMemoryInfo
        k32_get_mem.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        k32_get_mem.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        ok = k32_get_mem(handle, ctypes.byref(pmc), pmc.cb)
        if not ok:
            return None
        return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def default_sidecar_paths(out_wav: str) -> tuple[str, str]:
    out_dir = os.path.dirname(os.path.abspath(out_wav))
    base = os.path.basename(out_wav)
    stem, _ = os.path.splitext(base)
    if base.lower() == "dubbed_audio.wav":
        return (
            os.path.join(out_dir, "dubbing_manifest.json"),
            os.path.join(out_dir, "dubbing_summary.txt"),
        )
    return (
        os.path.join(out_dir, f"{stem}_manifest.json"),
        os.path.join(out_dir, f"{stem}_summary.txt"),
    )


def load_phase6_json(path: str) -> dict[str, Any]:
    """Load and validate a Phase 6 combined pipeline JSON file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input Phase 6 JSON not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Phase 6 JSON root must be an object, got {type(data).__name__}")

    segments = data.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Phase 6 JSON is missing a valid 'segments' list.")

    audio_dur = data.get("audio_duration_sec")
    if audio_dur is not None:
        audio_dur = float(audio_dur)
        if audio_dur < 0.0:
            raise ValueError(f"audio_duration_sec must be >= 0, got {audio_dur}")

    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            raise ValueError(f"Segment at index {idx} must be an object.")
        if "start" not in seg or "end" not in seg:
            raise ValueError(f"Segment at index {idx} is missing 'start' or 'end'.")
        start = float(seg["start"])
        end = float(seg["end"])
        if start < 0.0 or end < start:
            raise ValueError(
                f"Invalid timestamps in segment id={seg.get('id', idx)}: start={start}, end={end}"
            )
    return data


def load_mithi_model(model_dir: str, threads: int) -> tuple[Any, int, float]:
    """Import and initialize Mithi v1 Edge on CPU with the configured thread count."""
    import torch

    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Mithi model directory not found: {model_dir}")
    torch.set_num_threads(threads)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    from run import Mithi, SR  # noqa: E402

    t0 = time.perf_counter()
    tts = Mithi(model_dir=model_dir, device="cpu")
    load_sec = time.perf_counter() - t0
    return tts, int(SR), round(load_sec, 4)


def synthesize_segment_safe(
    tts: Any,
    text: str,
    voice: str,
    lang: str,
    seed: Optional[int],
) -> tuple[Optional[np.ndarray], float, Optional[str]]:
    """Run TTS for one segment, catching errors so other segments can continue."""
    t0 = time.perf_counter()
    try:
        audio = tts.synthesize(text, lang=lang, voice=voice, seed=seed)
        elapsed = time.perf_counter() - t0
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None, round(elapsed, 4), "ValueError: TTS returned empty audio buffer"
        if not np.isfinite(arr).all():
            return None, round(elapsed, 4), "ValueError: TTS returned non-finite samples"
        return arr, round(elapsed, 4), None
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return None, round(elapsed, 4), f"{type(exc).__name__}: {exc}"


def extract_emotion_metadata(seg: dict[str, Any]) -> dict[str, Any]:
    """Preserve Phase 5 emotion metadata transparently without applying it to TTS."""
    return {field: seg.get(field) for field in EMOTION_FIELDS if field in seg}


def build_summary_text(manifest: dict[str, Any]) -> str:
    """Create a human-readable TXT summary of the dubbing run."""
    lines = [
        "DubVerse AI - Phase 7 Hindi Dubbing Summary",
        "=" * 48,
        f"Input JSON          : {manifest['input_json']}",
        f"Source pipeline     : {manifest.get('source_pipeline_status')}",
        f"Output WAV          : {manifest['output_wav']}",
        f"Dubbing status      : {manifest['dubbing_status']}",
        f"Audio format        : {manifest['sample_rate_hz']} Hz, mono, {manifest['subtype']}",
        f"Source duration (s) : {manifest.get('source_duration_sec')}",
        f"Final duration (s)  : {manifest['final_duration_sec']}",
        f"Total samples       : {manifest['total_samples']}",
        f"Model loaded        : {manifest['model_loaded']} (load {manifest.get('model_load_sec')} s)",
        f"Threads (CPU)       : {manifest['config']['threads']}",
        f"Time-stretch mode   : {manifest['config']['time_stretch_mode']} (max {manifest['config']['max_speed_ratio']}x)",
        f"Default voice       : {manifest['config']['default_voice']}",
        f"Emotion applied     : False (Mithi v1 Edge has no emotion control)",
        f"Total elapsed (s)   : {manifest['total_elapsed_sec']}",
        f"Peak RSS (MiB)      : {manifest.get('peak_rss_mb')}",
        "",
        "Segment Counts:",
    ]
    for k, v in manifest["segment_counts"].items():
        lines.append(f"  - {k}: {v}")
    lines.append("")
    lines.append("Timeline Summary:")
    for k, v in manifest["timeline_summary"].items():
        lines.append(f"  - {k}: {v}")
    lines.append("")
    lines.append("Resolved Speaker-to-Voice Map:")
    if manifest["resolved_speaker_voices"]:
        for spk, info in manifest["resolved_speaker_voices"].items():
            lines.append(f"  - {spk} -> {info['voice']} ({info['source']})")
    else:
        lines.append("  - (none)")
    lines.append("")
    lines.append("Segments:")
    if not manifest["segments"]:
        lines.append("  (no dialogue segments)")
    for seg in manifest["segments"]:
        lines.append(
            f"  [id={seg['id']}] {seg['orig_start']:.3f}s-{seg['orig_end']:.3f}s "
            f"| placed={seg['placed_start']:.3f}s-{seg['placed_end']:.3f}s "
            f"| speaker={seg.get('speaker')} -> voice={seg.get('voice')} ({seg.get('voice_source')}) "
            f"| status={seg['tts_status']} | action={seg['alignment_action']}"
        )
        lines.append(
            f"    nat_dur={seg['natural_duration_sec']:.3f}s "
            f"| placed_dur={seg['placed_duration_sec']:.3f}s "
            f"| speed={seg['speed_ratio_applied']:.3f}x "
            f"| gap_used={seg['gap_used_sec']:.3f}s "
            f"| shift={seg['shifted_by_sec']:.3f}s "
            f"| overflow={seg['overflow_sec']:.3f}s "
            f"| tts_gen={seg.get('tts_elapsed_sec', 0.0):.3f}s"
        )
        if seg.get("hi_text"):
            lines.append(f"    HI: {seg['hi_text']}")
        if seg.get("emotion_metadata"):
            em = seg["emotion_metadata"]
            lines.append(
                f"    EMOTION (metadata only): {em.get('emotion')} "
                f"(raw={em.get('raw_emotion')}, conf={em.get('emotion_confidence')}, "
                f"status={em.get('emotion_status')})"
            )
        if seg.get("error"):
            lines.append(f"    ERROR: {seg['error']}")
    lines.append("")
    return "\n".join(lines)


def run_dubbing(
    input_json: str,
    out_wav: str = DEFAULT_OUT_WAV,
    manifest_out: Optional[str] = None,
    summary_out: Optional[str] = None,
    model_dir: str = DEFAULT_MODEL_DIR,
    threads: int = 4,
    voice_map_spec: Optional[str] = None,
    default_voice: str = DEFAULT_VOICE,
    max_speed_ratio: float = DEFAULT_MAX_SPEED_RATIO,
    time_stretch_mode: str = "none",
    min_gap_sec: float = DEFAULT_MIN_GAP_SEC,
    seed: Optional[int] = None,
    lang: str = "hi",
    tts_instance: Any = None,
    tts_sample_rate: Optional[int] = None,
) -> dict[str, Any]:
    """Run Phase 7 Hindi dubbing end-to-end and return the generated manifest dict."""
    if threads < 1:
        raise ValueError(f"--threads must be >= 1, got {threads}")
    if max_speed_ratio < 1.0:
        raise ValueError(f"--max-speed-ratio must be >= 1.0, got {max_speed_ratio}")
    if min_gap_sec < 0.0:
        raise ValueError(f"--min-gap-sec must be >= 0.0, got {min_gap_sec}")
    if time_stretch_mode not in ("none", "wsola"):
        raise ValueError(f"--time-stretch must be 'none' or 'wsola', got {time_stretch_mode!r}")

    t_total_start = time.perf_counter()
    data = load_phase6_json(input_json)
    segments = data.get("segments", [])
    source_duration = data.get("audio_duration_sec")
    source_duration_sec = float(source_duration) if source_duration is not None else None
    source_pipeline_status = data.get("pipeline_status")

    default_manifest, default_summary = default_sidecar_paths(out_wav)
    manifest_path = manifest_out or default_manifest
    summary_path = summary_out or default_summary

    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)

    # Decide if TTS synthesis is even needed.
    needs_tts = any(
        isinstance(seg.get("hi_text"), str) and seg.get("hi_text").strip() != ""
        for seg in segments
    )

    sr = int(tts_sample_rate) if tts_sample_rate else DEFAULT_SR
    model_loaded = False
    model_load_sec = 0.0
    tts = tts_instance
    if needs_tts and tts is None:
        tts, sr, model_load_sec = load_mithi_model(model_dir, threads=threads)
        model_loaded = True
    elif tts is not None:
        model_loaded = True

    valid_voices = list(getattr(tts, "voices", [])) if tts is not None else None
    voice_map = parse_voice_map(voice_map_spec, valid_voices=valid_voices)
    if valid_voices is not None and default_voice not in valid_voices:
        raise ValueError(
            f"Unknown --default-voice {default_voice!r}. Available voices: {', '.join(valid_voices)}"
        )

    assigned_map: dict[str, str] = {}
    resolved_speaker_voices: dict[str, dict[str, str]] = {}
    synth_items: list[dict[str, Any]] = []
    segment_counts = {
        "total": len(segments),
        "synthesized": 0,
        "skipped_missing_translation": 0,
        "tts_failed": 0,
    }

    for seg in segments:
        seg_id = seg.get("id", len(synth_items))
        orig_start = float(seg["start"])
        orig_end = float(seg["end"])
        speaker = seg.get("speaker")
        hi_text_raw = seg.get("hi_text")
        hi_text = hi_text_raw.strip() if isinstance(hi_text_raw, str) else ""
        en_text = seg.get("en_text")
        emotion_meta = extract_emotion_metadata(seg)

        voice, voice_source = resolve_speaker_voice(
            speaker=speaker,
            voice_map=voice_map,
            default_voice=default_voice,
            assigned_map=assigned_map,
            voice_pool=valid_voices,
        )
        if speaker and str(speaker).strip() and str(speaker).strip().upper() != "UNKNOWN":
            resolved_speaker_voices[str(speaker).strip()] = {
                "voice": voice,
                "source": voice_source,
            }

        item_base = {
            "id": seg_id,
            "orig_start": orig_start,
            "orig_end": orig_end,
            "start_ts": seg.get("start_ts"),
            "end_ts": seg.get("end_ts"),
            "speaker": speaker,
            "speaker_status": seg.get("speaker_status"),
            "voice": voice,
            "voice_source": voice_source,
            "en_text": en_text,
            "hi_text": hi_text if hi_text else None,
            "translation_status": seg.get("translation_status"),
            "emotion_applied_to_tts": False,
            "emotion_metadata": emotion_meta,
        }

        if not hi_text:
            segment_counts["skipped_missing_translation"] += 1
            synth_items.append(
                {
                    **item_base,
                    "tts_status": "skipped_missing_translation",
                    "tts_elapsed_sec": 0.0,
                    "error": None,
                    "audio": None,
                }
            )
            continue

        # Synthesize audio safely; keep going on per-segment failures.
        audio_arr, tts_elapsed, err = synthesize_segment_safe(
            tts=tts,
            text=hi_text,
            voice=voice,
            lang=lang,
            seed=seed,
        )
        if err is not None or audio_arr is None:
            segment_counts["tts_failed"] += 1
            synth_items.append(
                {
                    **item_base,
                    "tts_status": "tts_failed",
                    "tts_elapsed_sec": tts_elapsed,
                    "error": err,
                    "audio": None,
                }
            )
        else:
            segment_counts["synthesized"] += 1
            synth_items.append(
                {
                    **item_base,
                    "tts_status": "synthesized",
                    "tts_elapsed_sec": tts_elapsed,
                    "error": None,
                    "audio": audio_arr,
                }
            )

    placed_items, final_duration_sec, timeline_summary = place_segments_on_timeline(
        items=synth_items,
        target_duration_sec=source_duration_sec,
        max_speed_ratio=max_speed_ratio,
        min_gap_sec=min_gap_sec,
        sr=sr,
        time_stretch_mode=time_stretch_mode,
    )

    wav_buf = assemble_wav_buffer(placed_items, final_duration_sec=final_duration_sec, sr=sr)
    sf.write(out_wav, wav_buf, sr, subtype="PCM_16")
    wav_info = sf.info(out_wav)

    # Determine overall dubbing status transparently.
    if len(segments) == 0:
        dubbing_status = "no_speech_detected"
    elif segment_counts["synthesized"] == len(segments):
        dubbing_status = "completed"
    elif segment_counts["synthesized"] > 0:
        dubbing_status = "partial_success"
    elif segment_counts["tts_failed"] > 0:
        dubbing_status = "failed"
    else:
        dubbing_status = "no_translations_available"

    manifest_segments = []
    for rec in placed_items:
        clean = {k: v for k, v in rec.items() if k != "placed_audio"}
        manifest_segments.append(clean)

    total_elapsed_sec = round(time.perf_counter() - t_total_start, 4)
    total_tts_sec = round(sum(s.get("tts_elapsed_sec", 0.0) for s in manifest_segments), 4)
    peak_rss_mb = get_peak_rss_mb()

    manifest = {
        "input_json": input_json,
        "output_wav": out_wav,
        "manifest_path": manifest_path,
        "summary_path": summary_path,
        "source_pipeline_status": source_pipeline_status,
        "dubbing_status": dubbing_status,
        "sample_rate_hz": int(wav_info.samplerate),
        "channels": int(wav_info.channels),
        "subtype": str(wav_info.subtype),
        "total_samples": int(wav_info.frames),
        "source_duration_sec": source_duration_sec,
        "final_duration_sec": round(float(wav_info.duration), 6),
        "model_loaded": model_loaded,
        "model_name": "Oomni/mithi-v1-edge",
        "model_load_sec": model_load_sec,
        "total_tts_sec": total_tts_sec,
        "total_elapsed_sec": total_elapsed_sec,
        "peak_rss_mb": peak_rss_mb,
        "emotion_applied_to_tts": False,
        "notes": [
            "Mithi v1 Edge does not expose emotion, style, pitch, or speaking-rate controls; Phase 5 emotion metadata is preserved only for reference.",
            "Speaker-to-voice mapping is a configurable heuristic and does not infer speaker identity or gender from diarization speaker IDs.",
            "max_speed_ratio=1.35 is an experimental upper bound, not a guaranteed naturalness threshold.",
            "Audio is never truncated mid-word; unresolved overflow shifts subsequent dialogue and is recorded per segment.",
        ],
        "config": {
            "threads": threads,
            "lang": lang,
            "voice_map": voice_map,
            "default_voice": default_voice,
            "max_speed_ratio": max_speed_ratio,
            "time_stretch_mode": time_stretch_mode,
            "min_gap_sec": min_gap_sec,
            "seed": seed,
            "model_dir": model_dir,
        },
        "resolved_speaker_voices": resolved_speaker_voices,
        "segment_counts": segment_counts,
        "timeline_summary": timeline_summary,
        "segments": manifest_segments,
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    summary_text = build_summary_text(manifest)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    return manifest


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate a continuous Hindi dubbed WAV track from Phase 6 JSON output."
    )
    ap.add_argument("--input", required=True, help="Path to Phase 6 combined *_dubverse.json file.")
    ap.add_argument(
        "--out",
        default=DEFAULT_OUT_WAV,
        help="Output WAV path (default: dubbing/output/dubbed_audio.wav).",
    )
    ap.add_argument("--manifest-out", default=None, help="Output manifest JSON path.")
    ap.add_argument("--summary-out", default=None, help="Output readable TXT summary path.")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Path to mithi-v1-edge folder.")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for PyTorch (default: 4).")
    ap.add_argument(
        "--voice-map",
        default=None,
        help="Speaker-to-voice map as 'SPEAKER_00=charvi,SPEAKER_01=satvik' or path to JSON file.",
    )
    ap.add_argument(
        "--default-voice",
        default=DEFAULT_VOICE,
        help=f"Fallback voice for UNKNOWN/null speakers (default: {DEFAULT_VOICE}).",
    )
    ap.add_argument(
        "--max-speed-ratio",
        type=float,
        default=DEFAULT_MAX_SPEED_RATIO,
        help="Experimental maximum WSOLA speed ratio (default: 1.35).",
    )
    ap.add_argument(
        "--time-stretch",
        choices=("none", "wsola"),
        default="none",
        help="Time-stretch mode for overflowing segments (default: none = natural TTS only).",
    )
    ap.add_argument(
        "--min-gap-sec",
        type=float,
        default=DEFAULT_MIN_GAP_SEC,
        help="Minimum silence gap kept between consecutive segments when shifting (default: 0.05).",
    )
    ap.add_argument("--seed", type=int, default=None, help="Optional fixed random seed for Mithi.")
    ap.add_argument("--lang", default="hi", help="Mithi language code (default: hi).")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run_dubbing(
            input_json=args.input,
            out_wav=args.out,
            manifest_out=args.manifest_out,
            summary_out=args.summary_out,
            model_dir=args.model_dir,
            threads=args.threads,
            voice_map_spec=args.voice_map,
            default_voice=args.default_voice,
            max_speed_ratio=args.max_speed_ratio,
            time_stretch_mode=args.time_stretch,
            min_gap_sec=args.min_gap_sec,
            seed=args.seed,
            lang=args.lang,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        f"Status={manifest['dubbing_status']} | WAV={manifest['output_wav']} "
        f"| dur={manifest['final_duration_sec']:.3f}s | {manifest['sample_rate_hz']}Hz mono {manifest['subtype']} "
        f"| segs={manifest['segment_counts']} | elapsed={manifest['total_elapsed_sec']:.2f}s "
        f"| peak_rss_mb={manifest['peak_rss_mb']}"
    )
    print(f"Manifest={manifest['manifest_path']}")
    print(f"Summary={manifest['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
