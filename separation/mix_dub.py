"""Phase 8: Mix preserved stereo background audio with Phase 7 Hindi dubbed track.

Runs in .venv_diarization/ (PyAV, numpy, stdlib) — zero new packages.
Preserves full stereo width & native sample rate of background music/SFX (typically 44.1 kHz)
by upsampling Phase 7 mono Hindi dub (24 kHz) to match the background sample rate.

Features:
- Smooth timestamp-guided background ducking from Phase 7 dubbing_manifest.json
  (cosine attack/release ramps around placed_start..placed_end for synthesized segments).
- Safe duration mismatch handling: if Hindi dub runs longer than background, pads background
  with silence (plus gentle fade-out at end of original background) — never cuts Hindi words.
- Soft peak limiting / ceiling guard (--peak-ceiling-db -1.0 dBFS) to prevent clipping.
- Writes final_dubbed_mix.wav (stereo PCM_16), mix_manifest.json, and mix_summary.txt.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional
import wave

import av
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_WAV = SCRIPT_DIR / "output" / "final_dubbed_mix.wav"


def db_to_lin(db_val: float) -> float:
    return float(10.0 ** (float(db_val) / 20.0))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64))))) if x.size else 0.0


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0


def db(val: float, floor: float = -120.0) -> float:
    if val <= 0.0 or not math.isfinite(val):
        return floor
    return round(max(floor, 20.0 * math.log10(val)), 2)


def decode_audio_f32(path: Path, target_sr: Optional[int] = None, force_stereo: bool = False) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Decode audio via PyAV to float32 shape (channels, N)."""
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {path}")

    try:
        with av.open(str(path)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError(f"No audio stream found in {path}")
            stream = audio_streams[0]
            src_sr = int(stream.rate)
            src_ch = int(stream.channels)
            out_sr = int(target_sr) if target_sr else src_sr
            out_layout = "stereo" if (force_stereo or src_ch >= 2) else "mono"

            resampler = av.audio.resampler.AudioResampler(
                format="fltp",
                layout=out_layout,
                rate=out_sr,
            )
            chunks: list[np.ndarray] = []
            for frame in container.decode(stream):
                for out_frame in resampler.resample(frame):
                    chunks.append(out_frame.to_ndarray().astype(np.float32, copy=False))
            for out_frame in resampler.resample(None):
                chunks.append(out_frame.to_ndarray().astype(np.float32, copy=False))
    except av.FFmpegError as exc:
        raise ValueError(f"Failed to decode {path}: {exc}") from exc

    if not chunks:
        raise ValueError(f"Decoded audio contains 0 samples: {path}")
    audio = np.ascontiguousarray(np.concatenate(chunks, axis=1), dtype=np.float32)
    if audio.shape[1] == 0:
        raise ValueError(f"Decoded audio contains 0 samples: {path}")
    if not np.isfinite(audio).all():
        raise ValueError(f"Decoded audio contains NaN/Inf values: {path}")
    return audio, out_sr, {"src_sample_rate_hz": src_sr, "src_channels": src_ch}


def build_ducking_envelope(
    n_samples: int,
    sr: int,
    speech_spans: list[tuple[float, float]],
    duck_db: float,
    attack_ms: float = 120.0,
    release_ms: float = 200.0,
) -> np.ndarray:
    """Build smooth per-sample gain multiplier array in [duck_lin, 1.0]."""
    env = np.ones(n_samples, dtype=np.float32)
    if n_samples == 0 or not speech_spans or duck_db >= 0.0:
        return env

    duck_lin = db_to_lin(duck_db)
    attack_n = max(1, int(round(sr * attack_ms / 1000.0)))
    release_n = max(1, int(round(sr * release_ms / 1000.0)))

    # Merge overlapping or touching spans so gain doesn't pump between adjacent segments.
    merged: list[tuple[float, float]] = []
    for s, e in sorted(speech_spans):
        if e <= s:
            continue
        if merged and s <= merged[-1][1] + (attack_ms + release_ms) / 1000.0 * 0.5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    # Build a minimum-gain mask (taking the deepest duck where ramps overlap).
    for start_sec, end_sec in merged:
        i_start = max(0, min(n_samples, int(round(start_sec * sr))))
        i_end = max(i_start, min(n_samples, int(round(end_sec * sr))))
        if i_end <= i_start:
            continue

        # Held duck region
        env[i_start:i_end] = np.minimum(env[i_start:i_end], duck_lin)

        # Cosine fade down before speech starts
        a0 = max(0, i_start - attack_n)
        if i_start > a0:
            t = np.linspace(0.0, 1.0, i_start - a0, dtype=np.float32)
            ramp_down = 1.0 - (1.0 - duck_lin) * 0.5 * (1.0 - np.cos(np.pi * t))
            env[a0:i_start] = np.minimum(env[a0:i_start], ramp_down)

        # Cosine fade back up after speech ends
        r1 = min(n_samples, i_end + release_n)
        if r1 > i_end:
            t = np.linspace(0.0, 1.0, r1 - i_end, dtype=np.float32)
            ramp_up = duck_lin + (1.0 - duck_lin) * 0.5 * (1.0 - np.cos(np.pi * t))
            env[i_end:r1] = np.minimum(env[i_end:r1], ramp_up)

    return env


def apply_bg_tail_fade(bg: np.ndarray, orig_samples: int, total_samples: int, sr: int, fade_sec: float = 0.15) -> tuple[np.ndarray, bool]:
    """Pad background with silence when dub runs longer, fading original tail gently."""
    if total_samples <= orig_samples:
        return bg[:, :total_samples], False

    out = np.zeros((bg.shape[0], total_samples), dtype=np.float32)
    out[:, :orig_samples] = bg[:, :orig_samples]
    fade_n = min(orig_samples, int(round(fade_sec * sr)))
    if fade_n > 0:
        fade = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        out[:, orig_samples - fade_n : orig_samples] *= fade[None, :]
    return out, True


def apply_peak_guard(mix: np.ndarray, ceiling_db: float = -1.0) -> tuple[np.ndarray, float, bool]:
    """Scale mix uniformly only if peak exceeds ceiling_db, preserving dynamic balance."""
    ceiling_lin = db_to_lin(ceiling_db)
    pre_peak = peak(mix)
    if pre_peak <= ceiling_lin or pre_peak <= 0.0:
        return mix, 1.0, False
    scale = ceiling_lin / pre_peak
    return (mix * scale).astype(np.float32), float(scale), True


def write_wav_pcm16(path: Path, audio_ch_n: np.ndarray, sr: int) -> dict[str, Any]:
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


def extract_speech_spans(manifest_path: Optional[Path]) -> list[tuple[float, float]]:
    """Read active synthesized Hindi segment intervals from Phase 7 dubbing_manifest.json."""
    if manifest_path is None:
        return []
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dubbing manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    spans: list[tuple[float, float]] = []
    for seg in data.get("segments", []):
        if seg.get("tts_status") == "synthesized":
            ps = float(seg["placed_start"])
            pe = float(seg["placed_end"])
            if pe > ps:
                spans.append((ps, pe))
    return spans


def default_sidecars(out_wav: Path) -> tuple[Path, Path]:
    if out_wav.name.lower() == "final_dubbed_mix.wav":
        return out_wav.parent / "mix_manifest.json", out_wav.parent / "mix_summary.txt"
    return (
        out_wav.parent / f"{out_wav.stem}_manifest.json",
        out_wav.parent / f"{out_wav.stem}_summary.txt",
    )


def build_summary_text(manifest: dict[str, Any]) -> str:
    out = manifest["output"]
    return "\n".join(
        [
            "DubVerse AI - Phase 8 Final Dubbed Audio Mix Summary",
            "=" * 52,
            f"Background WAV      : {manifest['inputs']['background_wav']}",
            f"Hindi dub WAV       : {manifest['inputs']['dub_wav']}",
            f"Dubbing manifest    : {manifest['inputs']['dubbing_manifest']}",
            f"Output mix WAV      : {out['path']}",
            f"Audio format        : {out['sample_rate_hz']} Hz, {out['channels']} ch, {out['subtype']}",
            f"Background dur (s)  : {manifest['durations']['background_sec']}",
            f"Hindi dub dur (s)   : {manifest['durations']['dub_sec']}",
            f"Final mix dur (s)   : {out['duration_sec']}",
            f"BG extended/faded   : {manifest['bg_padded_with_tail_fade']} (+{manifest['durations']['bg_silence_pad_sec']} s)",
            f"BG gain / Dub gain  : {manifest['config']['bg_gain_db']} dB / {manifest['config']['dub_gain_db']} dB",
            f"Ducking             : {manifest['config']['duck_db']} dB ({manifest['ducking_span_count']} spans)",
            f"Pre-limit peak dBFS : {manifest['levels']['pre_limit_peak_dbfs']}",
            f"Post-limit peak dBFS: {out['peak_dbfs']} (gain_scale={manifest['levels']['limiter_gain_scale']}, limited={manifest['levels']['limiter_applied']})",
            f"Stereo L-R diff RMS : {manifest['levels']['stereo_side_rms_dbfs']} dBFS",
            f"Elapsed (s)         : {manifest['elapsed_sec']}",
            "",
        ]
    )


def run_mix(
    background_wav: Path,
    dub_wav: Path,
    out_wav: Path = DEFAULT_OUT_WAV,
    dubbing_manifest: Optional[Path] = None,
    manifest_out: Optional[Path] = None,
    summary_out: Optional[Path] = None,
    bg_gain_db: float = -2.0,
    dub_gain_db: float = 0.0,
    duck_db: float = -5.0,
    duck_attack_ms: float = 120.0,
    duck_release_ms: float = 200.0,
    peak_ceiling_db: float = -1.0,
    bg_tail_fade_sec: float = 0.15,
) -> dict[str, Any]:
    if peak_ceiling_db > 0.0:
        raise ValueError(f"--peak-ceiling-db must be <= 0.0, got {peak_ceiling_db}")
    if duck_attack_ms < 0.0 or duck_release_ms < 0.0:
        raise ValueError("Ducking attack/release times must be >= 0 ms.")
    if bg_tail_fade_sec < 0.0:
        raise ValueError("--bg-tail-fade-sec must be >= 0.0.")

    t0 = time.perf_counter()

    # Keep background's native sample rate and stereo channels.
    bg, out_sr, bg_meta = decode_audio_f32(background_wav, target_sr=None, force_stereo=True)
    # Resample Phase 7 Hindi dub UP to background's sample rate (never downsample music).
    dub, _, dub_meta = decode_audio_f32(dub_wav, target_sr=out_sr, force_stereo=False)
    if dub.shape[0] == 1:
        # Center mono dub equally in stereo L/R.
        dub_stereo = np.tile(dub, (2, 1))
    else:
        dub_stereo = dub[:2]

    bg_samples = bg.shape[1]
    dub_samples = dub_stereo.shape[1]
    total_samples = max(bg_samples, dub_samples)

    bg_aligned, bg_padded = apply_bg_tail_fade(
        bg, orig_samples=bg_samples, total_samples=total_samples, sr=out_sr, fade_sec=bg_tail_fade_sec
    )
    dub_aligned = np.zeros((2, total_samples), dtype=np.float32)
    dub_aligned[:, :dub_samples] = dub_stereo

    # Apply base gains
    bg_proc = bg_aligned * db_to_lin(bg_gain_db)
    dub_proc = dub_aligned * db_to_lin(dub_gain_db)

    # Apply smooth timestamp-guided ducking when Phase 7 manifest is provided.
    speech_spans = extract_speech_spans(dubbing_manifest)
    duck_env = build_ducking_envelope(
        total_samples,
        out_sr,
        speech_spans=speech_spans,
        duck_db=duck_db,
        attack_ms=duck_attack_ms,
        release_ms=duck_release_ms,
    )
    bg_proc *= duck_env[None, :]

    raw_mix = bg_proc + dub_proc
    pre_limit_peak_db = db(peak(raw_mix))
    final_mix, limiter_scale, limiter_applied = apply_peak_guard(raw_mix, ceiling_db=peak_ceiling_db)

    # Stereo width diagnostic: RMS of (L - R) / 2 (non-zero => true stereo preserved).
    side_signal = 0.5 * (final_mix[0] - final_mix[1])
    side_rms_db = db(rms(side_signal))

    out_info = write_wav_pcm16(out_wav, final_mix, out_sr)
    default_manifest, default_summary = default_sidecars(out_wav)
    manifest_path = manifest_out or default_manifest
    summary_path = summary_out or default_summary

    manifest = {
        "status": "completed",
        "inputs": {
            "background_wav": str(background_wav),
            "background_source_info": bg_meta,
            "dub_wav": str(dub_wav),
            "dub_source_info": dub_meta,
            "dubbing_manifest": str(dubbing_manifest) if dubbing_manifest else None,
        },
        "output": out_info,
        "durations": {
            "background_sec": round(bg_samples / float(out_sr), 6),
            "dub_sec": round(dub_samples / float(out_sr), 6),
            "final_mix_sec": out_info["duration_sec"],
            "bg_silence_pad_sec": round(max(0, total_samples - bg_samples) / float(out_sr), 6),
        },
        "bg_padded_with_tail_fade": bg_padded,
        "ducking_span_count": len(speech_spans),
        "ducking_spans_sec": [[round(s, 3), round(e, 3)] for s, e in speech_spans],
        "levels": {
            "bg_in_rms_dbfs": db(rms(bg)),
            "dub_in_rms_dbfs": db(rms(dub_stereo)),
            "pre_limit_peak_dbfs": pre_limit_peak_db,
            "post_limit_peak_dbfs": out_info["peak_dbfs"],
            "limiter_gain_scale": round(limiter_scale, 5),
            "limiter_applied": limiter_applied,
            "stereo_side_rms_dbfs": side_rms_db,
            "is_true_stereo": bool(rms(side_signal) > 1e-6),
        },
        "config": {
            "bg_gain_db": bg_gain_db,
            "dub_gain_db": dub_gain_db,
            "duck_db": duck_db if speech_spans else 0.0,
            "duck_attack_ms": duck_attack_ms,
            "duck_release_ms": duck_release_ms,
            "peak_ceiling_db": peak_ceiling_db,
            "bg_tail_fade_sec": bg_tail_fade_sec,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(build_summary_text(manifest))

    return manifest


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Mix preserved stereo background audio with Phase 7 Hindi dubbed WAV."
    )
    ap.add_argument("--background", required=True, help="Preserved background WAV (e.g., background_preserved.wav).")
    ap.add_argument("--dub", required=True, help="Phase 7 Hindi dubbed WAV (e.g., dubbing/output/dubbed_audio.wav).")
    ap.add_argument("--dub-manifest", default=None, help="Optional Phase 7 dubbing_manifest.json for timestamp ducking.")
    ap.add_argument("--out", default=str(DEFAULT_OUT_WAV), help="Output final mixed WAV path.")
    ap.add_argument("--manifest-out", default=None, help="Output mix manifest JSON path.")
    ap.add_argument("--summary-out", default=None, help="Output mix summary TXT path.")
    ap.add_argument("--bg-gain-db", type=float, default=-2.0, help="Background gain in dB (default: -2.0).")
    ap.add_argument("--dub-gain-db", type=float, default=0.0, help="Hindi dub gain in dB (default: 0.0).")
    ap.add_argument("--duck-db", type=float, default=-5.0, help="Extra background attenuation during Hindi speech in dB (default: -5.0; 0 disables).")
    ap.add_argument("--duck-attack-ms", type=float, default=120.0, help="Duck fade-down ramp in ms (default: 120).")
    ap.add_argument("--duck-release-ms", type=float, default=200.0, help="Duck fade-up ramp in ms (default: 200).")
    ap.add_argument("--peak-ceiling-db", type=float, default=-1.0, help="Uniform peak ceiling in dBFS to prevent clipping (default: -1.0).")
    ap.add_argument("--bg-tail-fade-sec", type=float, default=0.15, help="Fade-out at end of background when dub runs longer (default: 0.15 s).")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run_mix(
            background_wav=Path(args.background),
            dub_wav=Path(args.dub),
            out_wav=Path(args.out),
            dubbing_manifest=Path(args.dub_manifest) if args.dub_manifest else None,
            manifest_out=Path(args.manifest_out) if args.manifest_out else None,
            summary_out=Path(args.summary_out) if args.summary_out else None,
            bg_gain_db=args.bg_gain_db,
            dub_gain_db=args.dub_gain_db,
            duck_db=args.duck_db,
            duck_attack_ms=args.duck_attack_ms,
            duck_release_ms=args.duck_release_ms,
            peak_ceiling_db=args.peak_ceiling_db,
            bg_tail_fade_sec=args.bg_tail_fade_sec,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    out = manifest["output"]
    lv = manifest["levels"]
    print(
        f"Status={manifest['status']} | MIX={out['path']} "
        f"| dur={out['duration_sec']:.3f}s | {out['sample_rate_hz']}Hz {out['channels']}ch {out['subtype']} "
        f"| peak={out['peak_dbfs']} dBFS (limited={lv['limiter_applied']}, scale={lv['limiter_gain_scale']}) "
        f"| stereo={lv['is_true_stereo']} (side={lv['stereo_side_rms_dbfs']} dBFS) "
        f"| duck_spans={manifest['ducking_span_count']} | elapsed={manifest['elapsed_sec']:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
