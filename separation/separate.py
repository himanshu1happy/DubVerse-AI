"""Phase 8: Original Audio Separation using sherpa-onnx UVR MDX-Net (CPU-only).

Reuses existing .venv_diarization/ (sherpa-onnx, PyAV, numpy) — zero new packages.
Default model: separation/models/UVR-MDX-NET-Inst_HQ_3.onnx (63.67 MiB, 44.1 kHz stereo).

Features:
- Decodes WAV, MP3, FLAC, and audio tracks inside video containers via PyAV.
- Preserves stereo channels at 44,100 Hz (does not downsample music to mono/24 kHz).
- Chunked overlap-add inference (--chunk-sec 10.0 --overlap-sec 1.0) to bound RAM on
  longer recordings and avoid seam clicks.
- Outputs background_preserved.wav (music/non-vocal), extracted_speech.wav (optional QA),
  and separation_manifest.json with timings, RTF, Peak RSS, and stem levels.
- Known limitation: UVR MDX-Net is a vocal/instrumental model; some mid-range tonal SFX
  (e.g., vibrato sirens) or singing inside background music can be attenuated with vocals.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional
import wave

import av
import numpy as np
import sherpa_onnx

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_MODEL = SCRIPT_DIR / "models" / "UVR-MDX-NET-Inst_HQ_3.onnx"
DEFAULT_OUT_DIR = SCRIPT_DIR / "output"
TARGET_SR = 44100


def get_peak_rss_mb() -> Optional[float]:
    """Return current Windows process PeakWorkingSetSize in MiB."""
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

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if not fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return None
        return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64))))) if x.size else 0.0


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0


def db(val: float, floor: float = -120.0) -> float:
    if val <= 0.0 or not math.isfinite(val):
        return floor
    return round(max(floor, 20.0 * math.log10(val)), 2)


def decode_to_stereo_f32(path: Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode any audio/video container track via PyAV to float32 shape (2, N)."""
    if not path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Input audio file is empty (0 bytes): {path}")

    resampler = av.audio.resampler.AudioResampler(
        format="fltp",
        layout="stereo",
        rate=target_sr,
    )
    chunks: list[np.ndarray] = []
    meta: dict[str, Any] = {}
    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError(f"No audio stream found in input: {path}")
            stream = audio_streams[0]
            meta = {
                "src_sample_rate_hz": int(stream.rate) if stream.rate else None,
                "src_channels": int(stream.channels) if stream.channels else None,
                "src_codec": str(stream.codec_context.name),
            }
            for frame in container.decode(stream):
                for out_frame in resampler.resample(frame):
                    chunks.append(out_frame.to_ndarray().astype(np.float32, copy=False))
            for out_frame in resampler.resample(None):
                chunks.append(out_frame.to_ndarray().astype(np.float32, copy=False))
    except av.FFmpegError as exc:
        raise ValueError(f"Failed to decode audio file {path}: {exc}") from exc

    if not chunks:
        raise ValueError(f"Decoded audio contains 0 samples: {path}")
    audio = np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32)
    if audio.shape[1] == 0:
        raise ValueError(f"Decoded audio contains 0 samples: {path}")
    if not np.isfinite(audio).all():
        raise ValueError(f"Decoded audio contains NaN or Inf values: {path}")
    return audio, meta


def write_wav_pcm16(path: Path, audio_ch_n: np.ndarray, sr: int) -> dict[str, Any]:
    """Write float32 (channels, N) array as PCM_16 WAV using stdlib wave."""
    arr = np.asarray(audio_ch_n, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    channels, n_samples = arr.shape
    cleaned = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    interleaved = np.ascontiguousarray(cleaned.T)
    pcm16 = (interleaved * 32767.0).round().astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return {
        "path": str(path),
        "sample_rate_hz": int(sr),
        "channels": int(channels),
        "subtype": "PCM_16",
        "frames": int(n_samples),
        "duration_sec": round(n_samples / float(sr), 6),
        "rms_dbfs": db(rms(cleaned)),
        "peak_dbfs": db(peak(cleaned)),
        "file_bytes": path.stat().st_size,
    }


def separate_chunked(
    separator: sherpa_onnx.OfflineSourceSeparation,
    audio: np.ndarray,
    sr: int,
    chunk_sec: float,
    overlap_sec: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Run UVR separation with linear crossfade overlap-add chunking.

    Returns (background, speech, out_sr, num_chunks).
    """
    n_channels, total_samples = audio.shape
    if n_channels != 2:
        raise ValueError(f"Expected 2-channel stereo audio, got {n_channels} channels.")

    chunk_samples = int(round(chunk_sec * sr))
    overlap_samples = int(round(overlap_sec * sr))
    if chunk_samples <= 0 or total_samples <= chunk_samples:
        out = separator.process(sr, audio)
        if len(out.stems) < 2:
            raise RuntimeError(f"Expected 2 stems from UVR model, got {len(out.stems)}")
        bg = np.asarray(out.stems[0].data, dtype=np.float32)
        sp = np.asarray(out.stems[1].data, dtype=np.float32)
        return _fit_length(bg, total_samples), _fit_length(sp, total_samples), int(out.sample_rate), 1

    hop_samples = chunk_samples - overlap_samples
    if hop_samples <= 0:
        raise ValueError("overlap_sec must be strictly smaller than chunk_sec.")

    bg_acc = np.zeros((2, total_samples), dtype=np.float64)
    sp_acc = np.zeros((2, total_samples), dtype=np.float64)
    weight_acc = np.zeros(total_samples, dtype=np.float64)

    out_sr = sr
    start = 0
    num_chunks = 0
    while start < total_samples:
        end = min(total_samples, start + chunk_samples)
        chunk = np.ascontiguousarray(audio[:, start:end], dtype=np.float32)
        out = separator.process(sr, chunk)
        if len(out.stems) < 2:
            raise RuntimeError(f"Expected 2 stems from UVR model, got {len(out.stems)}")
        out_sr = int(out.sample_rate)
        c_len = end - start
        c_bg = _fit_length(np.asarray(out.stems[0].data, dtype=np.float32), c_len)
        c_sp = _fit_length(np.asarray(out.stems[1].data, dtype=np.float32), c_len)

        # Raised-linear crossfade weights only on internal overlap edges.
        w = np.ones(c_len, dtype=np.float64)
        fade_len = min(overlap_samples, c_len // 2)
        if fade_len > 0:
            if start > 0:
                w[:fade_len] = np.linspace(0.0, 1.0, fade_len, endpoint=False)
            if end < total_samples:
                w[-fade_len:] = np.linspace(1.0, 0.0, fade_len, endpoint=False)

        bg_acc[:, start:end] += c_bg.astype(np.float64) * w[None, :]
        sp_acc[:, start:end] += c_sp.astype(np.float64) * w[None, :]
        weight_acc[start:end] += w
        num_chunks += 1

        if end >= total_samples:
            break
        start += hop_samples

    valid = weight_acc > 1e-8
    bg_acc[:, valid] /= weight_acc[None, valid]
    sp_acc[:, valid] /= weight_acc[None, valid]
    return bg_acc.astype(np.float32), sp_acc.astype(np.float32), out_sr, num_chunks


def _fit_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = np.tile(a[None, :], (2, 1))
    if a.shape[1] == target_len:
        return a
    if a.shape[1] > target_len:
        return a[:, :target_len]
    pad = np.zeros((a.shape[0], target_len - a.shape[1]), dtype=np.float32)
    return np.concatenate([a, pad], axis=1)


def run_separation(
    input_path: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    model_path: Path = DEFAULT_MODEL,
    threads: int = 4,
    chunk_sec: float = 10.0,
    overlap_sec: float = 1.0,
    save_speech_stem: bool = True,
    bg_filename: str = "background_preserved.wav",
    speech_filename: str = "extracted_speech.wav",
    manifest_filename: str = "separation_manifest.json",
) -> dict[str, Any]:
    if threads < 1:
        raise ValueError(f"--threads must be >= 1, got {threads}")
    if chunk_sec <= 0.0:
        raise ValueError(f"--chunk-sec must be > 0, got {chunk_sec}")
    if overlap_sec < 0.0 or overlap_sec >= chunk_sec:
        raise ValueError(f"--overlap-sec must be in [0, chunk_sec), got {overlap_sec}")
    if not model_path.is_file():
        raise FileNotFoundError(f"UVR model file not found: {model_path}")

    t_total = time.perf_counter()
    audio, src_meta = decode_to_stereo_f32(input_path, TARGET_SR)
    dur_sec = audio.shape[1] / float(TARGET_SR)
    in_rms_db = db(rms(audio))
    in_peak_db = db(peak(audio))

    out_dir.mkdir(parents=True, exist_ok=True)

    # Exact-silence shortcut: preserve pure digital silence without wasting CPU or adding model noise floor.
    if peak(audio) == 0.0:
        bg_info = write_wav_pcm16(out_dir / bg_filename, np.zeros_like(audio), TARGET_SR)
        sp_info = (
            write_wav_pcm16(out_dir / speech_filename, np.zeros_like(audio), TARGET_SR)
            if save_speech_stem
            else None
        )
        manifest = {
            "status": "completed_silence_passthrough",
            "input_file": str(input_path),
            "source_info": src_meta,
            "model_name": model_path.name,
            "model_loaded": False,
            "model_load_sec": 0.0,
            "process_sec": 0.0,
            "total_elapsed_sec": round(time.perf_counter() - t_total, 4),
            "input_duration_sec": round(dur_sec, 6),
            "rtf": 0.0,
            "num_chunks": 0,
            "peak_rss_mb": get_peak_rss_mb(),
            "input_rms_dbfs": in_rms_db,
            "input_peak_dbfs": in_peak_db,
            "bg_attenuation_vs_input_db": 0.0,
            "outputs": {
                "background_preserved": bg_info,
                "extracted_speech": sp_info,
            },
            "config": {
                "threads": threads,
                "target_sr_hz": TARGET_SR,
                "chunk_sec": chunk_sec,
                "overlap_sec": overlap_sec,
                "provider": "cpu",
            },
            "notes": [
                "Input was exact digital silence; skipped ONNX inference to avoid residual noise floor.",
            ],
        }
        manifest_path = out_dir / manifest_filename
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    cfg = sherpa_onnx.OfflineSourceSeparationConfig(
        model=sherpa_onnx.OfflineSourceSeparationModelConfig(
            uvr=sherpa_onnx.OfflineSourceSeparationUvrModelConfig(model=str(model_path)),
            num_threads=threads,
            debug=False,
            provider="cpu",
        )
    )
    if not cfg.validate():
        raise ValueError("Invalid sherpa-onnx OfflineSourceSeparationConfig.")

    t_load = time.perf_counter()
    separator = sherpa_onnx.OfflineSourceSeparation(cfg)
    load_sec = time.perf_counter() - t_load

    t_proc = time.perf_counter()
    bg_arr, sp_arr, out_sr, num_chunks = separate_chunked(
        separator, audio, TARGET_SR, chunk_sec=chunk_sec, overlap_sec=overlap_sec
    )
    proc_sec = time.perf_counter() - t_proc
    rtf = proc_sec / dur_sec if dur_sec > 0 else 0.0

    bg_info = write_wav_pcm16(out_dir / bg_filename, bg_arr, out_sr)
    sp_info = (
        write_wav_pcm16(out_dir / speech_filename, sp_arr, out_sr)
        if save_speech_stem
        else None
    )

    manifest = {
        "status": "completed",
        "input_file": str(input_path),
        "source_info": src_meta,
        "model_name": model_path.name,
        "model_path": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "model_sha256": sha256_file(model_path),
        "sherpa_onnx_version": sherpa_onnx.__version__,
        "model_loaded": True,
        "model_load_sec": round(load_sec, 4),
        "process_sec": round(proc_sec, 4),
        "total_elapsed_sec": round(time.perf_counter() - t_total, 4),
        "input_duration_sec": round(dur_sec, 6),
        "rtf": round(rtf, 4),
        "num_chunks": num_chunks,
        "peak_rss_mb": get_peak_rss_mb(),
        "input_rms_dbfs": in_rms_db,
        "input_peak_dbfs": in_peak_db,
        "bg_attenuation_vs_input_db": round(bg_info["rms_dbfs"] - in_rms_db, 2),
        "outputs": {
            "background_preserved": bg_info,
            "extracted_speech": sp_info,
        },
        "config": {
            "threads": threads,
            "target_sr_hz": TARGET_SR,
            "chunk_sec": chunk_sec,
            "overlap_sec": overlap_sec,
            "provider": "cpu",
        },
        "notes": [
            "UVR-MDX-NET-Inst_HQ_3.onnx is a 2-stem vocal/instrumental model (stem[0]=background, stem[1]=vocals/speech).",
            "Some mid-range tonal SFX (e.g., sirens) and singing inside background music can be attenuated with the vocal stem.",
            "Original sample rate is normalized to 44,100 Hz stereo PCM_16 to preserve music width.",
            "Credit: UVR (Anjok07, aufr33), MDX-Net (Kuielab & Woosung Choi), packaged by k2-fsa/sherpa-onnx.",
        ],
    }

    manifest_path = out_dir / manifest_filename
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Separate dialogue from background audio using sherpa-onnx UVR MDX-Net (CPU-only)."
    )
    ap.add_argument("--input", required=True, help="Input audio/video file path (WAV, MP3, FLAC, MP4, etc.).")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory.")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to UVR MDX-Net ONNX model.")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4).")
    ap.add_argument("--chunk-sec", type=float, default=10.0, help="Chunk duration in seconds for bounded RAM (default: 10.0).")
    ap.add_argument("--overlap-sec", type=float, default=1.0, help="Overlap duration between chunks in seconds (default: 1.0).")
    ap.add_argument("--no-speech-stem", action="store_true", help="Do not write extracted_speech.wav.")
    ap.add_argument("--bg-name", default="background_preserved.wav", help="Filename for background stem.")
    ap.add_argument("--speech-name", default="extracted_speech.wav", help="Filename for speech stem.")
    ap.add_argument("--manifest-name", default="separation_manifest.json", help="Filename for manifest JSON.")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run_separation(
            input_path=Path(args.input),
            out_dir=Path(args.out_dir),
            model_path=Path(args.model),
            threads=args.threads,
            chunk_sec=args.chunk_sec,
            overlap_sec=args.overlap_sec,
            save_speech_stem=not args.no_speech_stem,
            bg_filename=args.bg_name,
            speech_filename=args.speech_name,
            manifest_filename=args.manifest_name,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    bg = manifest["outputs"]["background_preserved"]
    print(
        f"Status={manifest['status']} | BG={bg['path']} "
        f"| dur={bg['duration_sec']:.3f}s | {bg['sample_rate_hz']}Hz {bg['channels']}ch {bg['subtype']} "
        f"| chunks={manifest['num_chunks']} | proc={manifest['process_sec']:.2f}s (RTF={manifest['rtf']:.3f}) "
        f"| bg_atten={manifest['bg_attenuation_vs_input_db']} dB | peak_rss_mb={manifest['peak_rss_mb']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
