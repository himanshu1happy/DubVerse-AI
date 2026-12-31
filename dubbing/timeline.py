"""Timeline placement, voice mapping, and experimental WSOLA time-stretching for Phase 7."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

import numpy as np

DEFAULT_SR = 24000
DEFAULT_VOICE = "charvi"
DEFAULT_VOICE_MAP: dict[str, str] = {
    "SPEAKER_00": "charvi",
    "SPEAKER_01": "satvik",
}
DEFAULT_VOICE_POOL: list[str] = [
    "charvi",
    "satvik",
    "ahana",
    "anirban",
    "vaidehi",
    "nakul",
    "malini",
    "vasant",
    "jahnavi",
    "siddhant",
]
ALL_MITHI_VOICES: tuple[str, ...] = (
    "satvik",
    "anirban",
    "nakul",
    "vasant",
    "siddhant",
    "charvi",
    "ahana",
    "vaidehi",
    "malini",
    "jahnavi",
)
DEFAULT_MAX_SPEED_RATIO = 1.35
DEFAULT_MIN_GAP_SEC = 0.05


def parse_voice_map(
    spec: Optional[str],
    valid_voices: Optional[set[str] | tuple[str, ...] | list[str]] = None,
) -> dict[str, str]:
    """Parse speaker-to-voice mapping from None, a JSON file path, or 'SPK=voice,...'."""
    if spec is None or not str(spec).strip():
        mapping = dict(DEFAULT_VOICE_MAP)
    elif os.path.isfile(spec):
        with open(spec, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Voice map JSON must be an object, got {type(raw).__name__}")
        mapping = {}
        for k, v in raw.items():
            key = str(k).strip()
            val = str(v).strip()
            if not key or not val:
                raise ValueError(f"Invalid empty speaker/voice entry in {spec}: {k!r}={v!r}")
            mapping[key] = val
    else:
        mapping = {}
        for pair in str(spec).split(","):
            pair = pair.strip()
            if not pair:
                continue
            if "=" not in pair:
                raise ValueError(
                    f"Invalid --voice-map entry {pair!r}; expected SPEAKER_ID=voice_name"
                )
            key, val = pair.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key or not val:
                raise ValueError(f"Invalid empty speaker/voice entry: {pair!r}")
            mapping[key] = val

    if valid_voices is not None:
        valid_set = set(valid_voices)
        for spk, voice in mapping.items():
            if voice not in valid_set:
                raise ValueError(
                    f"Unknown voice {voice!r} for speaker {spk!r}. "
                    f"Available voices: {', '.join(sorted(valid_set))}"
                )
    return mapping


def resolve_speaker_voice(
    speaker: Optional[str],
    voice_map: dict[str, str],
    default_voice: str,
    assigned_map: dict[str, str],
    voice_pool: Optional[list[str]] = None,
) -> tuple[str, str]:
    """Return (voice_name, assignment_source) consistently for each speaker."""
    if speaker is None or not str(speaker).strip() or str(speaker).strip().upper() == "UNKNOWN":
        return default_voice, "unknown_speaker_fallback"

    spk = str(speaker).strip()
    if spk in assigned_map:
        return assigned_map[spk], assigned_map.get(f"__src__{spk}", "cached_assignment")

    if spk in voice_map:
        voice = voice_map[spk]
        assigned_map[spk] = voice
        assigned_map[f"__src__{spk}"] = "explicit_map"
        return voice, "explicit_map"

    pool = voice_pool if voice_pool else DEFAULT_VOICE_POOL
    used = {v for k, v in assigned_map.items() if not k.startswith("__src__")}
    chosen = next((v for v in pool if v not in used), None)
    if chosen is None:
        known_count = sum(1 for k in assigned_map if not k.startswith("__src__"))
        chosen = pool[known_count % len(pool)]

    assigned_map[spk] = chosen
    assigned_map[f"__src__{spk}"] = "auto_pool_assignment"
    return chosen, "auto_pool_assignment"


def wsola_time_stretch(
    samples: np.ndarray,
    rate: float,
    sr: int = DEFAULT_SR,
    window_ms: float = 25.0,
    hop_ms: float = 12.5,
    search_ms: float = 12.5,
) -> np.ndarray:
    """Pitch-preserving WSOLA time-stretch in pure NumPy.

    rate > 1.0 speeds speech up (shorter duration).
    rate < 1.0 slows speech down (longer duration).
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if rate <= 0.0:
        raise ValueError(f"rate must be > 0, got {rate}")
    if audio.size == 0 or abs(rate - 1.0) < 1e-4:
        return audio.copy()

    win_len = max(16, int(round(sr * window_ms / 1000.0)))
    if win_len % 2 != 0:
        win_len += 1
    syn_hop = max(8, int(round(sr * hop_ms / 1000.0)))
    search_tol = max(1, int(round(sr * search_ms / 1000.0)))

    if audio.size <= win_len + syn_hop:
        return audio.copy()

    target_len = max(1, int(round(audio.size / rate)))
    # Pad tail mildly so template matching near end never reads past bounds.
    pad = win_len + search_tol + syn_hop
    padded = np.pad(audio, (0, pad), mode="constant")

    window = np.hanning(win_len).astype(np.float32)
    out = np.zeros(target_len + win_len + syn_hop, dtype=np.float32)
    norm = np.zeros_like(out)

    # First frame copied verbatim from offset 0.
    out[:win_len] += padded[:win_len] * window
    norm[:win_len] += window

    prev_in_pos = 0
    out_pos = syn_hop
    frame_idx = 1

    while out_pos < target_len:
        # Ideal analysis center for this synthesis frame.
        nom_in_pos = int(round(frame_idx * syn_hop * rate))
        if nom_in_pos >= audio.size:
            break

        # Natural continuation template after the previous chosen input frame.
        nat_pos = prev_in_pos + syn_hop
        template = padded[nat_pos : nat_pos + win_len]

        s_start = max(0, nom_in_pos - search_tol)
        s_end = min(audio.size - 1, nom_in_pos + search_tol)
        best_pos = nom_in_pos
        best_score = -1.0

        tmpl_energy = float(np.dot(template, template))
        if tmpl_energy > 1e-10 and s_end >= s_start:
            region = padded[s_start : s_end + win_len]
            # Vectorized cross-correlation via sliding windows.
            cand_windows = np.lib.stride_tricks.sliding_window_view(region, win_len)
            corr = cand_windows @ template
            energies = np.sum(cand_windows * cand_windows, axis=1)
            denom = np.sqrt(energies * tmpl_energy) + 1e-10
            scores = corr / denom
            best_offset = int(np.argmax(scores))
            best_score = float(scores[best_offset])
            if np.isfinite(best_score):
                best_pos = s_start + best_offset

        frame = padded[best_pos : best_pos + win_len]
        out[out_pos : out_pos + win_len] += frame * window
        norm[out_pos : out_pos + win_len] += window

        prev_in_pos = best_pos
        out_pos += syn_hop
        frame_idx += 1

    # Normalize overlap-add envelope without amplifying near-zero tails.
    valid = norm > 1e-4
    out[valid] /= norm[valid]
    result = out[:target_len].astype(np.float32)
    result = np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(result, -1.0, 1.0)


def _round_sec(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), 4)


def place_segments_on_timeline(
    items: list[dict[str, Any]],
    target_duration_sec: Optional[float] = None,
    max_speed_ratio: float = DEFAULT_MAX_SPEED_RATIO,
    min_gap_sec: float = DEFAULT_MIN_GAP_SEC,
    sr: int = DEFAULT_SR,
    time_stretch_mode: str = "none",
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    """Place synthesized audio clips onto a single continuous timeline.

    Strategy:
    1. Preserve original start times and pauses wherever possible.
    2. Measure natural TTS duration first.
    3. If a clip exceeds its original slot, first use available gap before the
       next active dialogue segment without altering speed or shifting later dialogue.
    4. Only if time_stretch_mode == 'wsola' and the clip exceeds the available gap,
       apply pitch-preserving WSOLA capped at max_speed_ratio.
    5. Never truncate Hindi speech mid-word: any remaining overflow shifts later
       segments forward by min_gap_sec and is explicitly recorded in the manifest.
    """
    if max_speed_ratio < 1.0:
        raise ValueError(f"max_speed_ratio must be >= 1.0, got {max_speed_ratio}")
    if min_gap_sec < 0.0:
        raise ValueError(f"min_gap_sec must be >= 0.0, got {min_gap_sec}")
    if time_stretch_mode not in ("none", "wsola"):
        raise ValueError(
            f"Unsupported time_stretch_mode {time_stretch_mode!r}; expected 'none' or 'wsola'"
        )
    if target_duration_sec is not None and target_duration_sec < 0.0:
        raise ValueError(f"target_duration_sec must be >= 0.0, got {target_duration_sec}")

    ordered = sorted(
        items,
        key=lambda x: (float(x["orig_start"]), float(x["orig_end"]), int(x["id"])),
    )

    placed_items: list[dict[str, Any]] = []
    has_previous_audio = False
    cursor_end = 0.0
    max_placed_end = 0.0

    # Precompute indices of active synthesized items so gap lookup finds the next spoken line.
    active_indices = [
        idx
        for idx, item in enumerate(ordered)
        if item.get("audio") is not None and len(item["audio"]) > 0
    ]
    next_active_pos_map: dict[int, Optional[int]] = {}
    for pos, item_idx in enumerate(active_indices):
        next_active_pos_map[item_idx] = (
            active_indices[pos + 1] if pos + 1 < len(active_indices) else None
        )

    summary = {
        "fit_in_original_slot": 0,
        "used_available_gap": 0,
        "time_stretched_to_fit_slot": 0,
        "time_stretched_to_fit_gap": 0,
        "time_stretched_with_overflow": 0,
        "natural_overflow_shifts_next": 0,
        "natural_overflow_extends_end": 0,
        "natural_no_end_bound": 0,
        "skipped_no_audio": 0,
        "shifted_segments": 0,
        "overflow_segments": 0,
        "max_shift_sec": 0.0,
        "max_overflow_sec": 0.0,
        "max_speed_ratio_applied": 1.0,
    }

    for idx, item in enumerate(ordered):
        orig_start = float(item["orig_start"])
        orig_end = float(item["orig_end"])
        orig_slot_sec = max(0.0, orig_end - orig_start)
        raw_audio = item.get("audio")

        record = {k: v for k, v in item.items() if k != "audio"}

        if raw_audio is None or len(raw_audio) == 0:
            record.update(
                {
                    "natural_duration_sec": 0.0,
                    "placed_start": _round_sec(orig_start),
                    "placed_end": _round_sec(orig_start),
                    "placed_duration_sec": 0.0,
                    "orig_slot_sec": _round_sec(orig_slot_sec),
                    "available_before_next_sec": None,
                    "gap_used_sec": 0.0,
                    "shifted_by_sec": 0.0,
                    "overflow_sec": 0.0,
                    "speed_ratio_applied": 1.0,
                    "time_stretched": False,
                    "alignment_action": "skipped_no_audio",
                    "placed_audio": None,
                }
            )
            summary["skipped_no_audio"] += 1
            placed_items.append(record)
            continue

        audio = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
        natural_duration_sec = float(audio.size) / float(sr)

        if has_previous_audio and orig_start < cursor_end + min_gap_sec:
            placed_start = cursor_end + min_gap_sec
            shifted_by_sec = placed_start - orig_start
        else:
            placed_start = orig_start
            shifted_by_sec = 0.0

        next_idx = next_active_pos_map.get(idx)
        is_last_active = next_idx is None
        if not is_last_active:
            next_orig_start = float(ordered[next_idx]["orig_start"])
            available_before_next_sec = max(0.0, next_orig_start - placed_start - min_gap_sec)
        elif target_duration_sec is not None:
            available_before_next_sec = max(0.0, target_duration_sec - placed_start)
        else:
            available_before_next_sec = None

        placed_audio = audio
        speed_ratio_applied = 1.0
        time_stretched = False
        overflow_sec = 0.0
        gap_used_sec = 0.0

        if natural_duration_sec <= orig_slot_sec + 1e-4:
            # Fits inside original dialogue window.
            if available_before_next_sec is not None and natural_duration_sec > available_before_next_sec + 1e-4:
                # Possible only when earlier shift pushed this segment past the next one's start.
                overflow_sec = natural_duration_sec - available_before_next_sec
                action = (
                    "natural_overflow_extends_end"
                    if is_last_active
                    else "natural_overflow_shifts_next"
                )
            else:
                action = "fit_in_original_slot"
        elif (
            available_before_next_sec is not None
            and natural_duration_sec <= available_before_next_sec + 1e-4
        ):
            # Longer than original slot, but fits cleanly in the gap before the next line.
            gap_used_sec = max(0.0, natural_duration_sec - orig_slot_sec)
            action = "used_available_gap"
        elif available_before_next_sec is None:
            # No upper bound available.
            action = "natural_no_end_bound"
        else:
            # Exceeds available duration even after using any gap.
            if time_stretch_mode == "wsola" and available_before_next_sec > 0.0:
                needed_ratio = natural_duration_sec / available_before_next_sec
                applied_ratio = min(needed_ratio, max_speed_ratio)
                stretched = wsola_time_stretch(audio, applied_ratio, sr=sr)
                placed_audio = stretched
                speed_ratio_applied = natural_duration_sec / (float(stretched.size) / float(sr))
                time_stretched = True
                stretched_dur = float(stretched.size) / float(sr)

                if stretched_dur <= available_before_next_sec + 0.01:
                    if available_before_next_sec > orig_slot_sec + 1e-4:
                        gap_used_sec = max(0.0, stretched_dur - orig_slot_sec)
                        action = "time_stretched_to_fit_gap"
                    else:
                        action = "time_stretched_to_fit_slot"
                    overflow_sec = 0.0
                else:
                    gap_used_sec = max(0.0, available_before_next_sec - orig_slot_sec)
                    overflow_sec = max(0.0, stretched_dur - available_before_next_sec)
                    action = "time_stretched_with_overflow"
            else:
                gap_used_sec = max(0.0, available_before_next_sec - orig_slot_sec)
                overflow_sec = max(0.0, natural_duration_sec - available_before_next_sec)
                action = (
                    "natural_overflow_extends_end"
                    if is_last_active
                    else "natural_overflow_shifts_next"
                )

        placed_duration_sec = float(placed_audio.size) / float(sr)
        placed_end = placed_start + placed_duration_sec

        has_previous_audio = True
        cursor_end = placed_end
        max_placed_end = max(max_placed_end, placed_end)

        summary[action] += 1
        if shifted_by_sec > 1e-4:
            summary["shifted_segments"] += 1
            summary["max_shift_sec"] = max(summary["max_shift_sec"], shifted_by_sec)
        if overflow_sec > 1e-4:
            summary["overflow_segments"] += 1
            summary["max_overflow_sec"] = max(summary["max_overflow_sec"], overflow_sec)
        summary["max_speed_ratio_applied"] = max(
            summary["max_speed_ratio_applied"], speed_ratio_applied
        )

        record.update(
            {
                "natural_duration_sec": _round_sec(natural_duration_sec),
                "placed_start": _round_sec(placed_start),
                "placed_end": _round_sec(placed_end),
                "placed_duration_sec": _round_sec(placed_duration_sec),
                "orig_slot_sec": _round_sec(orig_slot_sec),
                "available_before_next_sec": _round_sec(available_before_next_sec),
                "gap_used_sec": _round_sec(gap_used_sec),
                "shifted_by_sec": _round_sec(shifted_by_sec),
                "overflow_sec": _round_sec(overflow_sec),
                "speed_ratio_applied": _round_sec(speed_ratio_applied),
                "time_stretched": time_stretched,
                "alignment_action": action,
                "placed_audio": placed_audio,
            }
        )
        placed_items.append(record)

    base_duration = float(target_duration_sec) if target_duration_sec is not None else 0.0
    final_duration_raw = max(base_duration, max_placed_end)
    total_samples = int(round(final_duration_raw * sr))

    # Guard so integer sample rounding never cuts off the last sample of any placed clip.
    for rec in placed_items:
        clip = rec.get("placed_audio")
        if clip is not None and len(clip) > 0:
            start_idx = int(round(float(rec["placed_start"]) * sr))
            needed = start_idx + len(clip)
            if needed > total_samples:
                total_samples = needed

    final_duration_sec = float(total_samples) / float(sr)
    summary["max_shift_sec"] = round(summary["max_shift_sec"], 4)
    summary["max_overflow_sec"] = round(summary["max_overflow_sec"], 4)
    summary["max_speed_ratio_applied"] = round(summary["max_speed_ratio_applied"], 4)
    summary["final_duration_sec"] = round(final_duration_sec, 6)
    summary["total_samples"] = total_samples
    summary["extended_beyond_source_sec"] = round(max(0.0, final_duration_sec - base_duration), 4)

    return placed_items, final_duration_sec, summary


def assemble_wav_buffer(
    placed_items: list[dict[str, Any]],
    final_duration_sec: float,
    sr: int = DEFAULT_SR,
) -> np.ndarray:
    """Assemble placed mono float32 clips into one continuous WAV buffer."""
    total_samples = max(0, int(round(final_duration_sec * sr)))
    buf = np.zeros(total_samples, dtype=np.float32)

    for rec in placed_items:
        clip = rec.get("placed_audio")
        if clip is None or len(clip) == 0:
            continue
        arr = np.asarray(clip, dtype=np.float32).reshape(-1)
        start_idx = max(0, int(round(float(rec["placed_start"]) * sr)))
        end_idx = start_idx + arr.size
        if end_idx > buf.size:
            extra = np.zeros(end_idx - buf.size, dtype=np.float32)
            buf = np.concatenate([buf, extra])
        buf[start_idx:end_idx] += arr

    buf = np.nan_to_num(buf, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(buf, -1.0, 1.0)
