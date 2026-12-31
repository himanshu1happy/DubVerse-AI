import argparse
import ctypes
from ctypes import wintypes
import json
import os
import sys
import time

import av
import numpy as np
import torch
from transformers import AutoFeatureExtractor, HubertForSequenceClassification

EMOTION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(EMOTION_DIR)
DEFAULT_MODEL_DIR = os.path.join(EMOTION_DIR, "models", "hubert-base-superb-er")
DEFAULT_OUTPUT_DIR = os.path.join(EMOTION_DIR, "output")

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
TARGET_SAMPLE_RATE = 16000
MIN_SEGMENT_SEC = 0.1
DEFAULT_WINDOW_SEC = 5.0
DEFAULT_WINDOW_OVERLAP = 1.0

LABEL_MAP = {
    "neu": "neutral",
    "hap": "happy",
    "ang": "angry",
    "sad": "sad",
}


class _ProcessMemoryCounters(ctypes.Structure):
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


def get_peak_rss_mb() -> float | None:
    """Return peak process working set in MiB on Windows, or None if unavailable."""
    if sys.platform != "win32":
        return None
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel32.GetCurrentProcess()
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        return None
    return None


def decode_audio_mono_16k(audio_path: str) -> tuple[np.ndarray, float]:
    """Decode WAV/MP3 (and other PyAV-supported audio) to mono 16 kHz float32."""
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if os.path.getsize(audio_path) == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {audio_path}")

    ext = os.path.splitext(audio_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    chunks: list[np.ndarray] = []
    resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_SAMPLE_RATE)

    try:
        with av.open(audio_path) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError(f"No audio stream found in file: {audio_path}")

            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray().reshape(-1)
                    if arr.size:
                        chunks.append(arr.astype(np.float32, copy=False))

            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray().reshape(-1)
                if arr.size:
                    chunks.append(arr.astype(np.float32, copy=False))
    except av.FFmpegError as exc:
        raise ValueError(f"Failed to decode audio file '{audio_path}': {exc}") from exc

    if not chunks:
        raise ValueError(f"Decoded audio contains no samples: {audio_path}")

    samples = np.concatenate(chunks).astype(np.float32, copy=False)
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"Decoded audio contains NaN or Inf values: {audio_path}")

    duration_sec = len(samples) / TARGET_SAMPLE_RATE
    if duration_sec < MIN_SEGMENT_SEC:
        raise ValueError(
            f"Audio is too short for emotion detection ({duration_sec:.3f} s < {MIN_SEGMENT_SEC:.3f} s): {audio_path}"
        )

    peak = float(np.max(np.abs(samples)))
    if peak == 0.0:
        raise ValueError(f"Decoded audio is completely silent: {audio_path}")
    if peak > 1.0:
        samples = samples / peak

    return np.ascontiguousarray(samples, dtype=np.float32), round(duration_sec, 3)


def validate_params(
    threads: int,
    confidence_threshold: float,
    window_sec: float,
    window_overlap: float,
    model_dir: str,
) -> None:
    """Validate CLI parameters and local model directory before loading weights."""
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if not (0.0 <= confidence_threshold <= 1.0):
        raise ValueError(
            f"confidence_threshold must be between 0.0 and 1.0, got {confidence_threshold}"
        )
    if window_sec <= 0.0:
        raise ValueError(f"window_sec must be > 0, got {window_sec}")
    if not (0.0 <= window_overlap < window_sec):
        raise ValueError(
            f"window_overlap must be >= 0 and < window_sec ({window_sec}), got {window_overlap}"
        )
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"HuBERT model directory not found: {model_dir}")
    config_file = os.path.join(model_dir, "config.json")
    has_weights = any(
        os.path.isfile(os.path.join(model_dir, name))
        for name in ("pytorch_model.bin", "model.safetensors")
    )
    if not os.path.isfile(config_file) or not has_weights:
        raise FileNotFoundError(
            f"Incomplete HuBERT model directory (missing config.json or weights): {model_dir}"
        )


def compute_windows(
    start: float, end: float, window_sec: float, window_overlap: float
) -> list[tuple[float, float]]:
    """Split turns longer than window_sec into overlapping windows; keep short turns whole."""
    if end - start <= window_sec + 1e-6:
        return [(round(start, 3), round(end, 3))]

    windows: list[tuple[float, float]] = []
    stride = window_sec - window_overlap
    cur = start
    while cur < end - 1e-6:
        w_end = min(end, cur + window_sec)
        windows.append((round(cur, 3), round(w_end, 3)))
        if w_end >= end - 1e-6:
            break
        cur += stride
    return windows


def load_segments_spec(
    segments_json_path: str | None, total_duration: float
) -> tuple[list[dict], str]:
    """Load optional timestamped segments JSON, or default to a single full-clip segment."""
    if not segments_json_path:
        return [{"id": 0, "start": 0.0, "end": total_duration}], "full_clip"

    if not os.path.isfile(segments_json_path):
        raise FileNotFoundError(f"Segments JSON file not found: {segments_json_path}")

    with open(segments_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_segments = data.get("segments") if isinstance(data, dict) else None
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError(
            f"Segments JSON must contain a non-empty 'segments' list: {segments_json_path}"
        )

    parsed: list[dict] = []
    for idx, item in enumerate(raw_segments):
        if not isinstance(item, dict) or "start" not in item or "end" not in item:
            raise ValueError(
                f"Segment index {idx} missing numeric 'start'/'end' fields in {segments_json_path}"
            )
        seg_id = int(item.get("id", idx))
        raw_start = float(item["start"])
        raw_end = float(item["end"])
        if not (np.isfinite(raw_start) and np.isfinite(raw_end)):
            raise ValueError(
                f"Invalid segment id={seg_id} (index {idx}): non-finite bounds in {segments_json_path}"
            )
        if raw_end <= raw_start:
            raise ValueError(
                f"Invalid segment id={seg_id} (index {idx}): end ({raw_end}) must be greater than start ({raw_start}) in {segments_json_path}"
            )
        start = round(max(0.0, raw_start), 3)
        end = round(min(total_duration, raw_end), 3)
        if end <= start:
            raise ValueError(
                f"Invalid segment id={seg_id} (index {idx}): clamped bounds [{start}, {end}] fall outside audio duration {total_duration:.3f}s in {segments_json_path}"
            )
        entry = {
            "id": seg_id,
            "start": start,
            "end": end,
        }
        if "speaker" in item and item["speaker"] is not None:
            entry["speaker"] = str(item["speaker"])
        parsed.append(entry)

    return parsed, "segments"


def build_classifier(model_dir: str, threads: int):
    """Load local HuBERT SER feature extractor and sequence classifier on CPU."""
    torch.set_num_threads(threads)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir)
    model = HubertForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return feature_extractor, model


def apply_threshold(scores: dict[str, float], confidence_threshold: float) -> dict:
    """Compute final emotion, raw argmax, status, and fallback flags from class scores."""
    raw_emotion = max(scores, key=scores.get)
    confidence = scores[raw_emotion]
    low_confidence = confidence < confidence_threshold
    status = "uncertain" if low_confidence else "confident"
    final_emotion = "neutral" if low_confidence else raw_emotion

    return {
        "emotion": final_emotion,
        "raw_emotion": raw_emotion,
        "status": status,
        "confidence": confidence,
        "low_confidence": low_confidence,
        "fallback_applied": low_confidence and raw_emotion != "neutral",
        "note": None,
        "scores": scores,
    }


def classify_waveform(
    samples: np.ndarray,
    feature_extractor,
    model,
    confidence_threshold: float,
) -> dict:
    """Classify one mono 16 kHz waveform slice and apply confidence fallback."""
    duration = round(len(samples) / TARGET_SAMPLE_RATE, 3)
    if duration < MIN_SEGMENT_SEC or float(np.max(np.abs(samples))) == 0.0:
        return {
            "emotion": "neutral",
            "raw_emotion": "neutral",
            "status": "skipped_short_or_silent",
            "confidence": 1.0,
            "low_confidence": False,
            "fallback_applied": False,
            "note": "segment_too_short_or_silent",
            "scores": {"neutral": 1.0, "happy": 0.0, "angry": 0.0, "sad": 0.0},
        }

    inputs = feature_extractor(
        samples, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt", padding=True
    )
    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    scores: dict[str, float] = {}
    for idx, prob in enumerate(probs):
        short_label = id2label[idx]
        readable = LABEL_MAP.get(short_label, short_label)
        scores[readable] = round(float(prob), 4)

    return apply_threshold(scores, confidence_threshold)


def assign_midpoint_ownership(
    window_results: list[dict], seg_start: float, seg_end: float
) -> None:
    """Assign each chronological window non-overlapping [owned_start, owned_end] spans."""
    n = len(window_results)
    for idx, win in enumerate(window_results):
        if idx == 0:
            left = seg_start
        else:
            prev_end = window_results[idx - 1]["end"]
            left = max(win["start"], min(win["end"], (prev_end + win["start"]) / 2.0))
        if idx == n - 1:
            right = seg_end
        else:
            next_start = window_results[idx + 1]["start"]
            right = max(win["start"], min(win["end"], (win["end"] + next_start) / 2.0))
        right = max(left, right)
        win["owned_start"] = round(left, 3)
        win["owned_end"] = round(right, 3)
        win["effective_duration"] = round(max(0.0, right - left), 3)


def count_window_statuses(window_results: list[dict]) -> dict[str, int]:
    """Count confident, uncertain, and skipped_short_or_silent windows in a segment."""
    counts = {"confident": 0, "uncertain": 0, "skipped_short_or_silent": 0}
    for win in window_results:
        st = win["status"]
        counts[st] = counts.get(st, 0) + 1
    return counts


def aggregate_window_predictions(
    window_results: list[dict],
    seg_start: float,
    seg_end: float,
    confidence_threshold: float,
) -> dict:
    """Aggregate windows using non-overlapping midpoint ownership without redistributing skipped audio."""
    assign_midpoint_ownership(window_results, seg_start, seg_end)
    window_status_counts = count_window_statuses(window_results)
    skipped_count = window_status_counts["skipped_short_or_silent"]

    if len(window_results) == 1:
        single = window_results[0]
        return {
            "emotion": single["emotion"],
            "raw_emotion": single["raw_emotion"],
            "status": single["status"],
            "confidence": single["confidence"],
            "low_confidence": single["low_confidence"],
            "fallback_applied": single["fallback_applied"],
            "note": single["note"],
            "scores": single["scores"],
            "window_status_counts": window_status_counts,
        }

    active = [w for w in window_results if w["status"] != "skipped_short_or_silent"]
    if not active:
        return {
            "emotion": "neutral",
            "raw_emotion": "neutral",
            "status": "skipped_short_or_silent",
            "confidence": 1.0,
            "low_confidence": False,
            "fallback_applied": False,
            "note": "segment_too_short_or_silent",
            "scores": {"neutral": 1.0, "happy": 0.0, "angry": 0.0, "sad": 0.0},
            "window_status_counts": window_status_counts,
        }

    # Each active window uses only its own chronological midpoint-owned span so skipped
    # windows contribute zero scores without redistributing skipped audio to neighbors.
    weights = [w["effective_duration"] for w in active]
    total_weight = sum(weights)
    labels = list(active[0]["scores"].keys())

    if total_weight <= 0.0:
        avg_scores = {
            lbl: round(sum(w["scores"][lbl] for w in active) / len(active), 4)
            for lbl in labels
        }
    else:
        avg_scores = {
            lbl: round(
                sum(w["scores"][lbl] * wt for w, wt in zip(active, weights)) / total_weight,
                4,
            )
            for lbl in labels
        }

    summary = apply_threshold(avg_scores, confidence_threshold)
    if skipped_count > 0:
        summary["note"] = "partial_windows_skipped"
    elif total_weight <= 0.0:
        summary["note"] = "zero_weight_fallback_equal_avg"
    summary["window_status_counts"] = window_status_counts
    return summary


def write_outputs(out_prefix: str, payload: dict) -> tuple[str, str]:
    """Write structured JSON and readable TXT outputs."""
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    json_path = f"{out_prefix}.json"
    txt_path = f"{out_prefix}.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    counts_str = ", ".join(
        f"{k}={v}" for k, v in payload["emotion_counts"].items()
    )
    status_str = ", ".join(
        f"{k}={v}" for k, v in payload["status_counts"].items()
    )
    lines = [
        "DubVerse AI — Phase 5 Speech Emotion Recognition",
        f"Audio File           : {payload['audio_file']}",
        f"Audio Duration       : {payload['audio_duration_sec']:.3f} s",
        f"Model                : {payload['model']}",
        f"CPU Config           : device=cpu, threads={payload['cpu_threads']}",
        f"Confidence Threshold : {payload['confidence_threshold']:.2f} (below -> uncertain + neutral fallback)",
        f"Windowing Config     : max={payload['window_sec']:.1f}s, overlap={payload['window_overlap_sec']:.1f}s",
        f"Mode                 : {payload['mode']}",
        f"Segments Analyzed    : {payload['num_segments']}",
        f"Emotion Summary      : {counts_str}",
        f"Status Summary       : {status_str}",
        f"Model Load Time      : {payload['model_load_sec']:.3f} s",
        f"Inference Time       : {payload['infer_sec']:.3f} s (RTF={payload['rtf']:.3f})",
        f"Peak RSS Memory      : {payload['peak_rss_mb']} MiB",
        "",
        "--- Segment Emotions ---",
    ]

    for seg in payload["segments"]:
        spk = f"{seg['speaker']} | " if "speaker" in seg else ""
        fb = (
            f" (raw={seg['raw_emotion']} -> fallback=neutral)"
            if seg["fallback_applied"]
            else ""
        )
        scores_str = ", ".join(f"{k}={v:.3f}" for k, v in seg["scores"].items())
        wsc = seg["window_status_counts"]
        w_note = f" note={seg['note']}" if seg["note"] else ""
        lines.append(
            f"[{seg['id']:02d}] {spk}{seg['start']:.3f}s -> {seg['end']:.3f}s "
            f"({seg['duration']:.3f}s, windows={seg['num_windows']} "
            f"[c={wsc['confident']}, u={wsc['uncertain']}, s={wsc['skipped_short_or_silent']}])"
            f" | {seg['emotion'].upper()} [{seg['status']}, conf={seg['confidence']:.3f}]{fb}{w_note} | {scores_str}"
        )
        if seg["num_windows"] > 1:
            for win in seg["windows"]:
                w_fb = (
                    f" (raw={win['raw_emotion']} -> neutral)"
                    if win["fallback_applied"]
                    else ""
                )
                w_scores = ", ".join(f"{k}={v:.3f}" for k, v in win["scores"].items())
                lines.append(
                    f"    - win[{win['window_id']:02d}] {win['start']:.3f}s -> {win['end']:.3f}s "
                    f"(dur={win['duration']:.3f}s, owned={win['effective_duration']:.3f}s) | {win['emotion'].upper()} "
                    f"[{win['status']}, conf={win['confidence']:.3f}]{w_fb} | {w_scores}"
                )

    lines.append("")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return json_path, txt_path


def run_emotion_detection(args: argparse.Namespace) -> None:
    validate_params(
        args.threads,
        args.confidence_threshold,
        args.window_sec,
        args.window_overlap,
        args.model_dir,
    )

    decode_start = time.perf_counter()
    samples, duration_sec = decode_audio_mono_16k(args.audio)
    decode_sec = round(time.perf_counter() - decode_start, 3)

    segments_spec, mode = load_segments_spec(args.segments_json, duration_sec)

    load_start = time.perf_counter()
    feature_extractor, model = build_classifier(args.model_dir, args.threads)
    model_load_sec = round(time.perf_counter() - load_start, 3)

    infer_start = time.perf_counter()
    results: list[dict] = []
    emotion_counts: dict[str, int] = {}
    status_counts: dict[str, int] = {}

    try:
        for spec in segments_spec:
            win_ranges = compute_windows(
                spec["start"], spec["end"], args.window_sec, args.window_overlap
            )
            window_results: list[dict] = []
            for win_idx, (w_start, w_end) in enumerate(win_ranges):
                s_idx = min(len(samples), max(0, int(round(w_start * TARGET_SAMPLE_RATE))))
                e_idx = min(len(samples), max(s_idx, int(round(w_end * TARGET_SAMPLE_RATE))))
                win_samples = samples[s_idx:e_idx]
                win_pred = classify_waveform(
                    win_samples, feature_extractor, model, args.confidence_threshold
                )
                window_results.append({
                    "window_id": win_idx,
                    "start": w_start,
                    "end": w_end,
                    "duration": round(max(0.0, w_end - w_start), 3),
                    **win_pred,
                })

            seg_summary = aggregate_window_predictions(
                window_results,
                spec["start"],
                spec["end"],
                args.confidence_threshold,
            )
            seg_dur = round(max(0.0, spec["end"] - spec["start"]), 3)
            out_seg = {
                "id": spec["id"],
                "start": spec["start"],
                "end": spec["end"],
                "duration": seg_dur,
                **({"speaker": spec["speaker"]} if "speaker" in spec else {}),
                **seg_summary,
                "num_windows": len(window_results),
                "windows": window_results,
            }
            results.append(out_seg)
            emo = seg_summary["emotion"]
            emotion_counts[emo] = emotion_counts.get(emo, 0) + 1
            st = seg_summary["status"]
            status_counts[st] = status_counts.get(st, 0) + 1
    except Exception as exc:
        raise RuntimeError(f"Emotion inference failed: {exc}") from exc

    infer_sec = round(time.perf_counter() - infer_start, 3)
    rtf = round(infer_sec / duration_sec, 3) if duration_sec > 0 else 0.0
    peak_rss_mb = get_peak_rss_mb()

    try:
        rel_audio = os.path.relpath(args.audio, PROJECT_DIR).replace("\\", "/")
    except ValueError:
        rel_audio = args.audio.replace("\\", "/")

    payload = {
        "audio_file": rel_audio,
        "audio_duration_sec": duration_sec,
        "sample_rate": TARGET_SAMPLE_RATE,
        "model": "superb/hubert-base-superb-er",
        "cpu_threads": args.threads,
        "confidence_threshold": args.confidence_threshold,
        "window_sec": args.window_sec,
        "window_overlap_sec": args.window_overlap,
        "mode": mode,
        "num_segments": len(results),
        "emotion_counts": emotion_counts,
        "status_counts": status_counts,
        "decode_sec": decode_sec,
        "model_load_sec": model_load_sec,
        "infer_sec": infer_sec,
        "rtf": rtf,
        "peak_rss_mb": peak_rss_mb,
        "segments": results,
    }

    stem = os.path.splitext(os.path.basename(args.audio))[0]
    out_prefix = args.out_prefix or os.path.join(DEFAULT_OUTPUT_DIR, f"{stem}_emotion")
    json_path, txt_path = write_outputs(out_prefix, payload)

    print(
        f"Audio: {duration_sec:.3f}s | Segments: {len(results)} | "
        f"Infer: {infer_sec:.3f}s (RTF={rtf:.3f}) | Peak RSS: {peak_rss_mb} MiB"
    )
    for seg in results:
        spk = f"{seg['speaker']} " if "speaker" in seg else ""
        fb = f" (raw={seg['raw_emotion']} -> neutral)" if seg["fallback_applied"] else ""
        print(
            f"  [{seg['id']:02d}] {spk}{seg['start']:.3f}s -> {seg['end']:.3f}s "
            f"(windows={seg['num_windows']}): {seg['emotion']} "
            f"[{seg['status']}, conf={seg['confidence']:.3f}]{fb}"
        )
        if seg["num_windows"] > 1:
            for win in seg["windows"]:
                w_fb = f" (raw={win['raw_emotion']} -> neutral)" if win["fallback_applied"] else ""
                print(
                    f"      win[{win['window_id']:02d}] {win['start']:.3f}s -> {win['end']:.3f}s: "
                    f"{win['emotion']} [{win['status']}, conf={win['confidence']:.3f}]{w_fb}"
                )
    print(f"Saved JSON: {json_path}")
    print(f"Saved TXT : {txt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DubVerse AI Phase 5: Local CPU Speech Emotion Recognition (HuBERT)"
    )
    parser.add_argument("--audio", required=True, help="Path to input WAV or MP3 audio file")
    parser.add_argument(
        "--segments-json",
        default=None,
        help="Optional JSON file containing a 'segments' list with 'start' and 'end' (s)",
    )
    parser.add_argument("--out-prefix", default=None, help="Output prefix without extension")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.55,
        help="Fallback to neutral when top probability < threshold (default: 0.55)",
    )
    parser.add_argument(
        "--window-sec",
        type=float,
        default=DEFAULT_WINDOW_SEC,
        help="Max segment window duration (s) before splitting (default: 5.0)",
    )
    parser.add_argument(
        "--window-overlap",
        type=float,
        default=DEFAULT_WINDOW_OVERLAP,
        help="Overlap (s) between consecutive windows on long segments (default: 1.0)",
    )
    parser.add_argument(
        "--model-dir",
        default=DEFAULT_MODEL_DIR,
        help="Path to local superb/hubert-base-superb-er folder",
    )
    args = parser.parse_args()

    try:
        run_emotion_detection(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
