"""Pure-Python parsing, timestamp-overlap speaker alignment, and output merging for Phase 6."""

import os
import re
from typing import Optional

SEGMENT_LINE_RE = re.compile(
    r"^\[(\d{2}:\d{2}\.\d{2})\s*->\s*(\d{2}:\d{2}\.\d{2})\]\s*(.*)$"
)
TIMESTAMPED_HEADER = "--- Timestamped Segments ---"
DEFAULT_SPEAKER_OVERLAP_THRESHOLD = 0.55
DEFAULT_MIN_OVERLAP_SEC = 0.1
# Initial configurable heuristic (not a validated accuracy threshold).
DEFAULT_MIN_SPEAKER_COVERAGE = 0.20


def parse_timestamp_seconds(ts: str) -> float:
    """Convert MM:SS.xx timestamp string to seconds rounded to 3 decimals."""
    minutes_str, secs_str = ts.split(":")
    return round(int(minutes_str) * 60 + float(secs_str), 3)


def parse_stt_transcript(stt_txt_path: str) -> list[dict]:
    """Parse strictly the '--- Timestamped Segments ---' block from a Phase 2 STT .txt file.

    Never falls back to metadata headers if zero spoken segments are detected.
    """
    if not os.path.isfile(stt_txt_path):
        raise FileNotFoundError(f"STT transcript not found: {stt_txt_path}")

    with open(stt_txt_path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f]

    in_segments = False
    segments: list[dict] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped == TIMESTAMPED_HEADER:
            in_segments = True
            continue
        if in_segments and stripped.startswith("--- "):
            break
        if not in_segments or not stripped:
            continue

        match = SEGMENT_LINE_RE.match(stripped)
        if not match:
            continue
        start_ts, end_ts, en_text = match.groups()
        text = en_text.strip()
        if not text:
            continue
        start_sec = parse_timestamp_seconds(start_ts)
        end_sec = parse_timestamp_seconds(end_ts)
        segments.append({
            "id": len(segments),
            "start_ts": start_ts,
            "end_ts": end_ts,
            "start": start_sec,
            "end": end_sec,
            "duration": round(max(0.0, end_sec - start_sec), 3),
            "en_text": text,
        })

    return segments


def _compute_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching (start, end) intervals for a single speaker."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged: list[tuple[float, float]] = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def align_segments_with_speakers(
    stt_segments: list[dict],
    diarization_segments: Optional[list[dict]],
    speaker_overlap_threshold: float = DEFAULT_SPEAKER_OVERLAP_THRESHOLD,
    min_overlap_sec: float = DEFAULT_MIN_OVERLAP_SEC,
    min_speaker_coverage: float = DEFAULT_MIN_SPEAKER_COVERAGE,
) -> list[dict]:
    """Assign speaker IDs to STT master segments using merged per-speaker overlap.

    Both speaker_overlap_threshold (default 0.55) and min_speaker_coverage (default 0.20)
    are initial configurable heuristics, not validated accuracy thresholds. Same-speaker
    overlapping or touching intervals are merged to prevent double-counting, while
    cross-speaker overlaps remain preserved.
    """
    aligned: list[dict] = []

    for seg in stt_segments:
        entry = dict(seg)
        if diarization_segments is None:
            entry.update({
                "speaker": None,
                "speaker_status": "diarization_unavailable",
                "speaker_overlaps": {},
                "speaker_total_overlap_sec": 0.0,
                "speaker_top_share": None,
                "speaker_stt_coverage": None,
                "speaker_note": "diarization_stage_failed_or_skipped",
            })
            aligned.append(entry)
            continue

        s_start = float(seg["start"])
        s_end = float(seg["end"])
        s_dur = max(0.0, s_end - s_start)

        intervals_by_speaker: dict[str, list[tuple[float, float]]] = {}
        for turn in diarization_segments:
            ov_start = max(s_start, float(turn["start"]))
            ov_end = min(s_end, float(turn["end"]))
            if ov_end > ov_start:
                spk = str(turn["speaker"])
                intervals_by_speaker.setdefault(spk, []).append((ov_start, ov_end))

        # Merge intervals per speaker only (preserving genuine cross-speaker overlap)
        # and cap each speaker's unique duration at s_dur.
        overlaps: dict[str, float] = {}
        for spk, ivs in intervals_by_speaker.items():
            merged = _merge_intervals(ivs)
            unique_dur = sum(e - s for s, e in merged)
            capped = min(s_dur, unique_dur) if s_dur > 0.0 else 0.0
            if capped > 0.0:
                overlaps[spk] = capped

        sorted_overlaps = sorted(overlaps.items(), key=lambda kv: (-kv[1], kv[0]))
        total_ov_raw = sum(overlaps.values())

        if not sorted_overlaps or total_ov_raw <= 0.0:
            entry.update({
                "speaker": "UNKNOWN",
                "speaker_status": "no_diarization_overlap",
                "speaker_overlaps": {},
                "speaker_total_overlap_sec": 0.0,
                "speaker_top_share": 0.0,
                "speaker_stt_coverage": 0.0,
                "speaker_note": "no_overlapping_diarization_turn",
            })
            aligned.append(entry)
            continue

        # Compute share and coverage from unrounded floats; round only for JSON output.
        top_spk, top_ov_raw = sorted_overlaps[0]
        top_share_raw = top_ov_raw / total_ov_raw
        coverage_raw = min(1.0, top_ov_raw / s_dur) if s_dur > 0.0 else 0.0

        rounded_overlaps = {spk: round(dur, 3) for spk, dur in sorted_overlaps}
        total_ov = round(total_ov_raw, 3)
        top_share = round(top_share_raw, 4)
        coverage = round(coverage_raw, 4)

        if top_ov_raw < min_overlap_sec:
            speaker = "UNKNOWN"
            status = "insufficient_overlap"
            note = f"top_overlap_below_{min_overlap_sec:.2f}s"
        elif coverage_raw < min_speaker_coverage:
            speaker = "UNKNOWN"
            status = "insufficient_coverage"
            note = f"speaker_coverage_below_{min_speaker_coverage:.2f}"
        elif top_share_raw < speaker_overlap_threshold:
            speaker = "UNKNOWN"
            status = "ambiguous_multi_speaker"
            note = "multiple_speakers_below_overlap_threshold"
        elif len(sorted_overlaps) == 1:
            speaker = top_spk
            status = "confident"
            note = None
        else:
            speaker = top_spk
            status = "dominant_with_overlap"
            note = "single_speaker_assigned_to_multi_speaker_stt_segment"

        entry.update({
            "speaker": speaker,
            "speaker_status": status,
            "speaker_overlaps": rounded_overlaps,
            "speaker_total_overlap_sec": total_ov,
            "speaker_top_share": top_share,
            "speaker_stt_coverage": coverage,
            "speaker_note": note,
        })
        aligned.append(entry)

    return aligned


def build_emotion_segments_input(
    aligned_segments: list[dict], audio_duration_sec: float
) -> list[dict]:
    """Build valid --segments-json entries for Phase 5 from aligned STT segments."""
    items: list[dict] = []
    for seg in aligned_segments:
        s_start = round(max(0.0, float(seg["start"])), 3)
        s_end = round(min(audio_duration_sec, float(seg["end"])), 3)
        if s_end <= s_start:
            continue
        item = {
            "id": seg["id"],
            "start": s_start,
            "end": s_end,
        }
        if seg.get("speaker") is not None:
            item["speaker"] = seg["speaker"]
        items.append(item)
    return items


def merge_pipeline_outputs(
    audio_file: str,
    audio_duration_sec: Optional[float],
    pipeline_status: str,
    stages: dict,
    aligned_segments: list[dict],
    translation_data: Optional[dict],
    emotion_data: Optional[dict],
    config: dict,
    total_elapsed_sec: float,
) -> dict:
    """Combine STT master timeline, speaker alignments, translations, and emotion results."""
    hi_by_id: dict[int, str] = {}
    if translation_data and isinstance(translation_data.get("segments"), list):
        for seg in translation_data["segments"]:
            hi_by_id[int(seg["id"])] = seg.get("hi_text")

    emo_by_id: dict[int, dict] = {}
    if emotion_data and isinstance(emotion_data.get("segments"), list):
        for seg in emotion_data["segments"]:
            emo_by_id[int(seg["id"])] = seg

    trans_stage_status = stages.get("translation", {}).get("status")
    emo_stage_status = stages.get("emotion", {}).get("status")

    combined_segments: list[dict] = []
    for seg in aligned_segments:
        seg_id = int(seg["id"])

        if seg_id in hi_by_id and hi_by_id[seg_id] is not None:
            hi_text = hi_by_id[seg_id]
            trans_status = "completed"
        elif trans_stage_status == "failed":
            hi_text = None
            trans_status = "failed"
        else:
            hi_text = None
            trans_status = "skipped_or_missing"

        emo_seg = emo_by_id.get(seg_id)
        if emo_seg is not None:
            emotion = emo_seg.get("emotion")
            raw_emotion = emo_seg.get("raw_emotion")
            emo_conf = emo_seg.get("confidence")
            emo_status = emo_seg.get("status")
            emo_low_conf = emo_seg.get("low_confidence")
            emo_fallback = emo_seg.get("fallback_applied")
            emo_note = emo_seg.get("note")
            emo_scores = emo_seg.get("scores")
            emo_wsc = emo_seg.get("window_status_counts")
            emo_windows = emo_seg.get("windows", [])
            emo_num_windows = emo_seg.get("num_windows", len(emo_windows))
            emo_bounds_note = (
                "aggregated_from_overlapping_windows_covering_stt_segment"
                if emo_num_windows > 1
                else "single_window_matching_clamped_stt_segment"
            )
            if (
                abs(float(emo_seg["start"]) - float(seg["start"])) > 0.005
                or abs(float(emo_seg["end"]) - float(seg["end"])) > 0.005
            ):
                emo_bounds_note = "emotion_segment_clamped_to_audio_duration"
        elif emo_stage_status == "failed":
            emotion = None
            raw_emotion = None
            emo_conf = None
            emo_status = "stage_failed"
            emo_low_conf = None
            emo_fallback = None
            emo_note = "emotion_stage_failed"
            emo_scores = None
            emo_wsc = None
            emo_windows = []
            emo_num_windows = 0
            emo_bounds_note = None
        else:
            emotion = None
            raw_emotion = None
            emo_conf = None
            emo_status = "skipped_or_missing"
            emo_low_conf = None
            emo_fallback = None
            emo_note = None
            emo_scores = None
            emo_wsc = None
            emo_windows = []
            emo_num_windows = 0
            emo_bounds_note = None

        combined_segments.append({
            "id": seg_id,
            "start_ts": seg["start_ts"],
            "end_ts": seg["end_ts"],
            "start": seg["start"],
            "end": seg["end"],
            "duration": seg["duration"],
            "en_text": seg["en_text"],
            "hi_text": hi_text,
            "translation_status": trans_status,
            "speaker": seg["speaker"],
            "speaker_status": seg["speaker_status"],
            "speaker_overlaps": seg["speaker_overlaps"],
            "speaker_total_overlap_sec": seg["speaker_total_overlap_sec"],
            "speaker_top_share": seg["speaker_top_share"],
            "speaker_stt_coverage": seg["speaker_stt_coverage"],
            "speaker_note": seg["speaker_note"],
            "emotion": emotion,
            "raw_emotion": raw_emotion,
            "emotion_confidence": emo_conf,
            "emotion_status": emo_status,
            "emotion_low_confidence": emo_low_conf,
            "emotion_fallback_applied": emo_fallback,
            "emotion_note": emo_note,
            "emotion_scores": emo_scores,
            "emotion_window_status_counts": emo_wsc,
            "emotion_alignment_note": emo_bounds_note,
            "emotion_num_windows": emo_num_windows,
            "emotion_windows": emo_windows,
        })

    return {
        "audio_file": audio_file,
        "audio_duration_sec": audio_duration_sec,
        "pipeline_status": pipeline_status,
        "master_timeline": "stt_segments",
        "config": config,
        "total_elapsed_sec": total_elapsed_sec,
        "num_segments": len(combined_segments),
        "stages": stages,
        "segments": combined_segments,
    }


def format_readable_summary(payload: dict) -> str:
    """Render a concise human-readable TXT summary of the combined Phase 6 output."""
    lines = [
        "DubVerse AI — Phase 6 Integrated Pipeline Output",
        f"Audio File       : {payload['audio_file']}",
        f"Audio Duration   : {payload['audio_duration_sec']} s",
        f"Pipeline Status  : {payload['pipeline_status']}",
        f"Master Timeline  : {payload['master_timeline']}",
        f"Segments         : {payload['num_segments']}",
        f"Total Time       : {payload['total_elapsed_sec']:.2f} s",
        f"Speaker Rule     : share >= {payload['config']['speaker_overlap_threshold']:.2f}, "
        f"coverage >= {payload['config'].get('min_speaker_coverage', DEFAULT_MIN_SPEAKER_COVERAGE):.2f} (heuristics)",
        f"Emotion Rule     : conf >= {payload['config']['emotion_confidence_threshold']:.2f}, "
        f"window={payload['config']['emotion_window_sec']:.1f}s, "
        f"overlap={payload['config']['emotion_window_overlap']:.1f}s",
        "",
        "--- Stage Status ---",
    ]
    for stage_name, info in payload["stages"].items():
        elapsed = info.get("elapsed_sec")
        rss = info.get("peak_rss_mb")
        err = info.get("error") or info.get("reason")
        extras = []
        if elapsed is not None:
            extras.append(f"time={elapsed:.2f}s")
        if rss is not None:
            extras.append(f"peak_rss={rss:.2f} MiB")
        if err:
            extras.append(f"detail={err}")
        extra_str = f" ({', '.join(extras)})" if extras else ""
        lines.append(f"  {stage_name:12s}: {info['status']}{extra_str}")

    lines.append("")
    lines.append("--- Combined Segments ---")
    if not payload["segments"]:
        lines.append("(No spoken segments detected)")
    for seg in payload["segments"]:
        spk = seg["speaker"] if seg["speaker"] is not None else "UNAVAILABLE"
        ov_str = (
            ", ".join(f"{k}={v:.3f}s" for k, v in seg["speaker_overlaps"].items())
            if seg["speaker_overlaps"]
            else "none"
        )
        lines.append(
            f"[{seg['id']:02d}] [{seg['start_ts']} -> {seg['end_ts']}] ({seg['duration']:.2f}s) "
            f"| SPEAKER={spk} [{seg['speaker_status']}] (overlaps: {ov_str})"
        )
        lines.append(f"  EN : {seg['en_text']}")
        if seg["hi_text"] is not None:
            lines.append(f"  HI : {seg['hi_text']}")
        else:
            lines.append(f"  HI : (unavailable — {seg['translation_status']})")

        if seg["emotion"] is not None:
            fb = (
                f" (raw={seg['raw_emotion']} -> fallback=neutral)"
                if seg["emotion_fallback_applied"]
                else ""
            )
            lines.append(
                f"  EMO: {seg['emotion'].upper()} [{seg['emotion_status']}, "
                f"conf={seg['emotion_confidence']:.3f}]{fb} "
                f"(windows={seg['emotion_num_windows']})"
            )
            if seg["emotion_num_windows"] > 1:
                for win in seg["emotion_windows"]:
                    w_fb = (
                        f" (raw={win['raw_emotion']} -> neutral)"
                        if win["fallback_applied"]
                        else ""
                    )
                    lines.append(
                        f"       - win[{win['window_id']:02d}] {win['start']:.3f}s -> {win['end']:.3f}s "
                        f"(owned={win['effective_duration']:.3f}s) | {win['emotion'].upper()} "
                        f"[{win['status']}, conf={win['confidence']:.3f}]{w_fb}"
                    )
        else:
            lines.append(f"  EMO: (unavailable — {seg['emotion_status']})")

    lines.append("")
    return "\n".join(lines)
