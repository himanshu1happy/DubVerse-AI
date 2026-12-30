import argparse
import ctypes
from ctypes import wintypes
import json
import os
import sys
import time

import av
import numpy as np
import sherpa_onnx

DIAR_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(DIAR_DIR)
MODELS_DIR = os.path.join(DIAR_DIR, "models")
DEFAULT_OUTPUT_DIR = os.path.join(DIAR_DIR, "output")

DEFAULT_SEG_MODEL = os.path.join(
    MODELS_DIR, "sherpa-onnx-pyannote-segmentation-3-0", "model.int8.onnx"
)
DEFAULT_EMB_MODEL = os.path.join(
    MODELS_DIR, "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
)

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
TARGET_SAMPLE_RATE = 16000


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
    if duration_sec < 0.1:
        raise ValueError(
            f"Audio is too short for diarization ({duration_sec:.3f} s < 0.100 s): {audio_path}"
        )

    peak = float(np.max(np.abs(samples)))
    if peak == 0.0:
        raise ValueError(f"Decoded audio is completely silent: {audio_path}")
    if peak > 1.0:
        samples = samples / peak

    return np.ascontiguousarray(samples, dtype=np.float32), round(duration_sec, 3)


def build_diarizer(
    seg_model: str,
    emb_model: str,
    threads: int,
    num_speakers: int,
    threshold: float,
    min_duration_on: float,
    min_duration_off: float,
) -> sherpa_onnx.OfflineSpeakerDiarization:
    """Create and validate sherpa-onnx OfflineSpeakerDiarization on CPU."""
    if not os.path.isfile(seg_model):
        raise FileNotFoundError(f"Segmentation model not found: {seg_model}")
    if not os.path.isfile(emb_model):
        raise FileNotFoundError(f"Embedding model not found: {emb_model}")
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    if num_speakers != -1 and num_speakers < 1:
        raise ValueError(
            f"num_speakers must be -1 (auto) or >= 1, got {num_speakers}"
        )

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=seg_model,
            ),
            num_threads=threads,
            debug=False,
            provider="cpu",
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=emb_model,
            num_threads=threads,
            debug=False,
            provider="cpu",
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers,
            threshold=threshold,
        ),
        min_duration_on=min_duration_on,
        min_duration_off=min_duration_off,
    )

    if not config.validate():
        raise RuntimeError("Invalid sherpa-onnx OfflineSpeakerDiarizationConfig.")

    return sherpa_onnx.OfflineSpeakerDiarization(config)


def format_segments(result: sherpa_onnx.OfflineSpeakerDiarizationResult) -> list[dict]:
    """Convert sherpa-onnx segments into sorted dictionaries with 0-based speaker IDs."""
    segments = []
    speaker_map: dict[int, int] = {}
    for idx, seg in enumerate(result.sort_by_start_time()):
        raw_id = int(seg.speaker)
        if raw_id not in speaker_map:
            speaker_map[raw_id] = len(speaker_map)
        norm_id = speaker_map[raw_id]
        start = round(float(seg.start), 3)
        end = round(float(seg.end), 3)
        duration = round(max(0.0, end - start), 3)
        segments.append({
            "id": idx,
            "speaker": f"SPEAKER_{norm_id:02d}",
            "speaker_index": norm_id,
            "start": start,
            "end": end,
            "duration": duration,
        })
    return segments


def write_outputs(
    audio_path: str,
    out_prefix: str,
    payload: dict,
) -> tuple[str, str]:
    """Write structured JSON and readable TXT outputs."""
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    json_path = f"{out_prefix}.json"
    txt_path = f"{out_prefix}.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        "DubVerse AI — Phase 4 Speaker Diarization",
        f"Audio File       : {payload['audio_file']}",
        f"Audio Duration   : {payload['audio_duration_sec']:.3f} s",
        f"Segmentation     : {payload['segmentation_model']}",
        f"Embedding        : {payload['embedding_model']}",
        f"CPU Config       : provider=cpu, threads={payload['cpu_threads']}",
        (
            f"Clustering       : num_speakers={payload['requested_num_speakers']} "
            f"({'auto' if payload['requested_num_speakers'] <= 0 else 'fixed'}), "
            f"threshold={payload['clustering_threshold']}"
        ),
        f"Speakers Found   : {payload['num_speakers']}",
        f"Segments Found   : {payload['num_segments']}",
        f"Model Load Time  : {payload['model_load_sec']:.3f} s",
        f"Diarization Time : {payload['diarize_sec']:.3f} s (RTF={payload['rtf']:.3f})",
        f"Peak RSS Memory  : {payload['peak_rss_mb']} MiB",
        "",
        "--- Speaker Turns ---",
    ]

    for seg in payload["segments"]:
        lines.append(
            f"[{seg['id']:02d}] {seg['speaker']} | {seg['start']:.3f}s -> {seg['end']:.3f}s "
            f"(duration={seg['duration']:.3f}s)"
        )

    if not payload["segments"]:
        lines.append("(No speech segments detected)")

    lines.append("")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return json_path, txt_path


def run_diarization(args: argparse.Namespace) -> None:
    decode_start = time.perf_counter()
    samples, duration_sec = decode_audio_mono_16k(args.audio)
    decode_sec = round(time.perf_counter() - decode_start, 3)

    load_start = time.perf_counter()
    diarizer = build_diarizer(
        seg_model=args.seg_model,
        emb_model=args.emb_model,
        threads=args.threads,
        num_speakers=args.num_speakers,
        threshold=args.threshold,
        min_duration_on=args.min_duration_on,
        min_duration_off=args.min_duration_off,
    )
    model_load_sec = round(time.perf_counter() - load_start, 3)

    if diarizer.sample_rate != TARGET_SAMPLE_RATE:
        raise RuntimeError(
            f"Model expects sample_rate={diarizer.sample_rate}, decoded {TARGET_SAMPLE_RATE}"
        )

    diarize_start = time.perf_counter()
    try:
        result = diarizer.process(samples)
    except Exception as exc:
        raise RuntimeError(f"Diarization inference failed: {exc}") from exc
    diarize_sec = round(time.perf_counter() - diarize_start, 3)

    segments = format_segments(result)
    unique_speakers = sorted({seg["speaker"] for seg in segments})
    rtf = round(diarize_sec / duration_sec, 3) if duration_sec > 0 else 0.0
    peak_rss_mb = get_peak_rss_mb()

    try:
        rel_audio = os.path.relpath(args.audio, PROJECT_DIR).replace("\\", "/")
    except ValueError:
        rel_audio = args.audio.replace("\\", "/")

    payload = {
        "audio_file": rel_audio,
        "audio_duration_sec": duration_sec,
        "sample_rate": TARGET_SAMPLE_RATE,
        "runtime": "sherpa-onnx==2.0.4",
        "segmentation_model": os.path.basename(args.seg_model),
        "embedding_model": os.path.basename(args.emb_model),
        "cpu_threads": args.threads,
        "requested_num_speakers": args.num_speakers,
        "clustering_threshold": args.threshold,
        "min_duration_on": args.min_duration_on,
        "min_duration_off": args.min_duration_off,
        "num_speakers": len(unique_speakers),
        "speakers": unique_speakers,
        "num_segments": len(segments),
        "decode_sec": decode_sec,
        "model_load_sec": model_load_sec,
        "diarize_sec": diarize_sec,
        "rtf": rtf,
        "peak_rss_mb": peak_rss_mb,
        "segments": segments,
    }

    stem = os.path.splitext(os.path.basename(args.audio))[0]
    out_prefix = args.out_prefix or os.path.join(DEFAULT_OUTPUT_DIR, f"{stem}_diarized")
    json_path, txt_path = write_outputs(args.audio, out_prefix, payload)

    print(
        f"Audio: {duration_sec:.3f}s | Speakers: {len(unique_speakers)} | "
        f"Segments: {len(segments)} | Diarize: {diarize_sec:.3f}s (RTF={rtf:.3f}) | "
        f"Peak RSS: {peak_rss_mb} MiB"
    )
    for seg in segments:
        print(
            f"  [{seg['id']:02d}] {seg['speaker']}: "
            f"{seg['start']:.3f}s -> {seg['end']:.3f}s ({seg['duration']:.3f}s)"
        )
    print(f"Saved JSON: {json_path}")
    print(f"Saved TXT : {txt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DubVerse AI Phase 4: Local CPU Speaker Diarization (sherpa-onnx)"
    )
    parser.add_argument("--audio", required=True, help="Path to input WAV or MP3 audio file")
    parser.add_argument("--out-prefix", default=None, help="Output prefix without extension")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=-1,
        help="Known speaker count (>0), or -1 for automatic clustering (default: -1)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="FastClustering threshold when --num-speakers=-1 (default: 0.5)",
    )
    parser.add_argument("--min-duration-on", type=float, default=0.3, help="Min speech turn (s)")
    parser.add_argument("--min-duration-off", type=float, default=0.5, help="Min gap before split (s)")
    parser.add_argument("--seg-model", default=DEFAULT_SEG_MODEL, help="Path to segmentation ONNX")
    parser.add_argument("--emb-model", default=DEFAULT_EMB_MODEL, help="Path to embedding ONNX")
    args = parser.parse_args()

    try:
        run_diarization(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
