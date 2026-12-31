"""DubVerse AI Phase 6: End-to-End CPU Pipeline Orchestrator (Subprocess Isolation).

Flow:
  Audio Input -> Pre-check -> STT (Phase 2) -> Diarization (Phase 4) -> Align
              -> Translation (Phase 3) -> Emotion (Phase 5) -> Combined JSON & TXT
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Optional

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(PIPELINE_DIR)
DEFAULT_OUTPUT_DIR = os.path.join(PIPELINE_DIR, "output")
DEFAULT_WORK_DIR = os.path.join(PIPELINE_DIR, "work")

sys.path.insert(0, PIPELINE_DIR)
from align import (  # noqa: E402
    DEFAULT_MIN_OVERLAP_SEC,
    DEFAULT_MIN_SPEAKER_COVERAGE,
    DEFAULT_SPEAKER_OVERLAP_THRESHOLD,
    align_segments_with_speakers,
    build_emotion_segments_input,
    format_readable_summary,
    merge_pipeline_outputs,
    parse_stt_transcript,
)

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
MIN_AUDIO_SEC = 0.1

VENV_PY = {
    "stt": os.path.join(PROJECT_DIR, ".venv_stt", "Scripts", "python.exe"),
    "diarization": os.path.join(PROJECT_DIR, ".venv_diarization", "Scripts", "python.exe"),
    "translate": os.path.join(PROJECT_DIR, ".venv_translate", "Scripts", "python.exe"),
    "emotion": os.path.join(PROJECT_DIR, ".venv_emotion", "Scripts", "python.exe"),
}

SCRIPTS = {
    "stt": os.path.join(PROJECT_DIR, "stt", "transcribe.py"),
    "diarization": os.path.join(PROJECT_DIR, "diarization", "diarize.py"),
    "translate": os.path.join(PROJECT_DIR, "translate", "translate.py"),
    "emotion": os.path.join(PROJECT_DIR, "emotion", "detect_emotion.py"),
}


def run_stage_subprocess(cmd: list[str]) -> tuple[int, str, str, float]:
    """Run one stage in its isolated virtual environment and capture outputs + elapsed time.

    Note: Windows venv Scripts/python.exe is a small redirector stub, so we do NOT report
    stub-handle RSS; Peak RSS is taken only from stage JSONs that measure it in-process.
    """
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    stdout, stderr = proc.communicate()
    elapsed = round(time.perf_counter() - start, 3)
    return proc.returncode, stdout.strip(), stderr.strip(), elapsed


def summarize_error(stderr: str, stdout: str, returncode: int) -> str:
    """Extract a concise single-line diagnostic without dumping secrets or giant tracebacks."""
    text = stderr or stdout
    if not text:
        return f"Process exited with code {returncode}"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:300] if lines else f"Process exited with code {returncode}"


def validate_cli_args(args: argparse.Namespace) -> None:
    if args.threads < 1:
        raise ValueError(f"--threads must be >= 1, got {args.threads}")
    if args.num_speakers != -1 and args.num_speakers < 1:
        raise ValueError(f"--num-speakers must be -1 (auto) or >= 1, got {args.num_speakers}")
    if not (0.0 <= args.speaker_overlap_threshold <= 1.0):
        raise ValueError(
            f"--speaker-overlap-threshold must be in [0.0, 1.0], got {args.speaker_overlap_threshold}"
        )
    if not (0.0 <= args.min_speaker_coverage <= 1.0):
        raise ValueError(
            f"--min-speaker-coverage must be in [0.0, 1.0], got {args.min_speaker_coverage}"
        )
    if not (0.0 <= args.confidence_threshold <= 1.0):
        raise ValueError(
            f"--confidence-threshold must be in [0.0, 1.0], got {args.confidence_threshold}"
        )
    if args.window_sec <= 0.0:
        raise ValueError(f"--window-sec must be > 0, got {args.window_sec}")
    if not (0.0 <= args.window_overlap < args.window_sec):
        raise ValueError(
            f"--window-overlap must be >= 0 and < --window-sec ({args.window_sec}), got {args.window_overlap}"
        )


def validate_and_probe_audio(audio_path: str) -> float:
    """Validate audio path, size, format, decodability, and duration via PyAV before models load."""
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if os.path.getsize(audio_path) == 0:
        raise ValueError(f"Audio file is empty (0 bytes): {audio_path}")

    ext = os.path.splitext(audio_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    probe_py = VENV_PY["diarization"] if os.path.isfile(VENV_PY["diarization"]) else VENV_PY["stt"]
    if not os.path.isfile(probe_py):
        raise FileNotFoundError(f"Required Python environment not found for audio probe: {probe_py}")

    probe_code = (
        "import av, json, sys; "
        "p = sys.argv[1]; "
        "c = av.open(p); "
        "s = [x for x in c.streams if x.type == 'audio']; "
        "assert s, 'No audio stream found in file'; "
        "frames = 0; "
        "res = av.AudioResampler(format='flt', layout='mono', rate=16000); "
        "\nfor fr in c.decode(audio=0):\n"
        "  for r in res.resample(fr): frames += r.samples\n"
        "for r in res.resample(None): frames += r.samples\n"
        "c.close(); "
        "dur = frames / 16000.0; "
        "print(json.dumps({'duration_sec': round(dur, 3)}))"
    )
    rc, out, err, _ = run_stage_subprocess([probe_py, "-c", probe_code, audio_path])
    if rc != 0:
        raise ValueError(f"Invalid or corrupt audio file '{audio_path}': {summarize_error(err, out, rc)}")

    try:
        info = json.loads(out.splitlines()[-1])
        duration_sec = float(info["duration_sec"])
    except Exception as exc:
        raise ValueError(f"Failed to read audio duration for '{audio_path}': {exc}") from exc

    if duration_sec < MIN_AUDIO_SEC:
        raise ValueError(
            f"Audio is too short for pipeline processing ({duration_sec:.3f}s < {MIN_AUDIO_SEC:.3f}s): {audio_path}"
        )
    return duration_sec


def write_pipeline_outputs(out_prefix: str, payload: dict) -> tuple[str, str]:
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    json_path = f"{out_prefix}.json"
    txt_path = f"{out_prefix}.txt"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(format_readable_summary(payload))
    return json_path, txt_path


def run_pipeline(args: argparse.Namespace) -> int:
    total_start = time.perf_counter()
    validate_cli_args(args)

    audio_path = os.path.abspath(args.audio)
    try:
        rel_audio = os.path.relpath(audio_path, PROJECT_DIR).replace("\\", "/")
    except ValueError:
        rel_audio = audio_path.replace("\\", "/")

    print(f"[Phase 6] Validating audio: {rel_audio}", flush=True)
    duration_sec = validate_and_probe_audio(audio_path)
    print(f"[Phase 6] Audio valid ({duration_sec:.3f}s)", flush=True)

    stem = os.path.splitext(os.path.basename(audio_path))[0]
    out_prefix = args.out_prefix or os.path.join(DEFAULT_OUTPUT_DIR, f"{stem}_dubverse")
    work_dir = os.path.join(DEFAULT_WORK_DIR, f"{stem}_{int(time.time() * 1000)}")
    os.makedirs(work_dir, exist_ok=True)

    config = {
        "threads": args.threads,
        "num_speakers": args.num_speakers,
        "speaker_overlap_threshold": args.speaker_overlap_threshold,
        "min_speaker_overlap_sec": DEFAULT_MIN_OVERLAP_SEC,
        "min_speaker_coverage": args.min_speaker_coverage,
        "translation_model": args.translation_model,
        "emotion_confidence_threshold": args.confidence_threshold,
        "emotion_window_sec": args.window_sec,
        "emotion_window_overlap": args.window_overlap,
    }
    stages: dict[str, dict] = {}
    aligned_segments: list[dict] = []
    translation_data: Optional[dict] = None
    emotion_data: Optional[dict] = None
    pipeline_status = "completed"
    exit_code = 0

    try:
        # 1. Phase 2: Speech-to-Text (master timeline)
        stt_txt = os.path.join(work_dir, "stt_en.txt")
        print("[1/4] Running STT (faster-whisper)...", flush=True)
        rc, out, err, elapsed = run_stage_subprocess([
            VENV_PY["stt"], SCRIPTS["stt"],
            "--audio", audio_path,
            "--out", stt_txt,
            "--threads", str(args.threads),
        ])
        if rc != 0 or not os.path.isfile(stt_txt):
            msg = summarize_error(err, out, rc)
            stages["stt"] = {"status": "failed", "elapsed_sec": elapsed, "peak_rss_mb": None, "error": msg}
            raise RuntimeError(f"STT stage failed: {msg}")

        stt_segments = parse_stt_transcript(stt_txt)
        if not stt_segments:
            print("[Phase 6] No spoken segments detected; skipping diarization, translation, and emotion.", flush=True)
            stages["stt"] = {
                "status": "no_speech_detected",
                "elapsed_sec": elapsed,
                "peak_rss_mb": None,
                "segment_count": 0,
            }
            stages["diarization"] = {"status": "skipped", "reason": "no_speech_detected"}
            stages["translation"] = {"status": "skipped", "reason": "no_speech_detected"}
            stages["emotion"] = {"status": "skipped", "reason": "no_speech_detected"}
            pipeline_status = "no_speech_detected"
            total_elapsed = round(time.perf_counter() - total_start, 2)
            payload = merge_pipeline_outputs(
                audio_file=rel_audio,
                audio_duration_sec=duration_sec,
                pipeline_status=pipeline_status,
                stages=stages,
                aligned_segments=[],
                translation_data=None,
                emotion_data=None,
                config=config,
                total_elapsed_sec=total_elapsed,
            )
            json_path, txt_path = write_pipeline_outputs(out_prefix, payload)
            print(f"[Phase 6] Saved JSON: {json_path}")
            print(f"[Phase 6] Saved TXT : {txt_path}")
            return 0

        stages["stt"] = {
            "status": "completed",
            "elapsed_sec": elapsed,
            "peak_rss_mb": None,
            "segment_count": len(stt_segments),
        }
        print(f"      STT complete: {len(stt_segments)} segment(s) in {elapsed:.2f}s (Peak RSS: not reported by Phase 2)", flush=True)

        # 2. Phase 4: Speaker Diarization (independent stage)
        diar_prefix = os.path.join(work_dir, "diarized")
        diar_json = f"{diar_prefix}.json"
        diar_segments: Optional[list[dict]] = None
        print("[2/4] Running Speaker Diarization (sherpa-onnx)...", flush=True)
        rc, out, err, elapsed = run_stage_subprocess([
            VENV_PY["diarization"], SCRIPTS["diarization"],
            "--audio", audio_path,
            "--out-prefix", diar_prefix,
            "--threads", str(args.threads),
            "--num-speakers", str(args.num_speakers),
        ])
        if rc == 0 and os.path.isfile(diar_json):
            try:
                with open(diar_json, "r", encoding="utf-8") as f:
                    diar_data = json.load(f)
                diar_segments = diar_data.get("segments", [])
                stages["diarization"] = {
                    "status": "completed",
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": diar_data.get("peak_rss_mb"),
                    "num_speakers": diar_data.get("num_speakers", 0),
                    "turn_count": len(diar_segments),
                }
                print(
                    f"      Diarization complete: {diar_data.get('num_speakers', 0)} speaker(s), "
                    f"{len(diar_segments)} turn(s) in {elapsed:.2f}s (Peak RSS: {stages['diarization']['peak_rss_mb']} MiB)",
                    flush=True,
                )
            except Exception as exc:
                stages["diarization"] = {
                    "status": "failed",
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": None,
                    "error": f"Failed to read diarization JSON: {exc}",
                }
                print(f"      WARNING: Diarization JSON read failed: {exc}", file=sys.stderr, flush=True)
                pipeline_status = "partial_success"
        else:
            msg = summarize_error(err, out, rc)
            stages["diarization"] = {"status": "failed", "elapsed_sec": elapsed, "peak_rss_mb": None, "error": msg}
            print(f"      WARNING: Diarization failed ({msg}); continuing with unavailable speakers.", file=sys.stderr, flush=True)
            pipeline_status = "partial_success"

        # 3. Speaker Alignment (pure Python, STT master timeline)
        aligned_segments = align_segments_with_speakers(
            stt_segments=stt_segments,
            diarization_segments=diar_segments,
            speaker_overlap_threshold=args.speaker_overlap_threshold,
            min_overlap_sec=DEFAULT_MIN_OVERLAP_SEC,
            min_speaker_coverage=args.min_speaker_coverage,
        )

        # 4. Phase 3: English-to-Hindi Translation (independent stage)
        trans_prefix = os.path.join(work_dir, "translated_hi")
        trans_json = f"{trans_prefix}.json"
        print(f"[3/4] Running Translation ({args.translation_model})...", flush=True)
        rc, out, err, elapsed = run_stage_subprocess([
            VENV_PY["translate"], SCRIPTS["translate"],
            "--input", stt_txt,
            "--out-prefix", trans_prefix,
            "--model", args.translation_model,
        ])
        if rc == 0 and os.path.isfile(trans_json):
            try:
                with open(trans_json, "r", encoding="utf-8") as f:
                    translation_data = json.load(f)
                stages["translation"] = {
                    "status": "completed",
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": None,
                    "model": args.translation_model,
                    "segment_count": len(translation_data.get("segments", [])),
                }
                print(f"      Translation complete in {elapsed:.2f}s (Peak RSS: not reported by Phase 3)", flush=True)
            except Exception as exc:
                translation_data = None
                stages["translation"] = {
                    "status": "failed",
                    "elapsed_sec": elapsed,
                    "peak_rss_mb": None,
                    "error": f"Failed to read translation JSON: {exc}",
                }
                print(f"      WARNING: Translation JSON read failed: {exc}", file=sys.stderr, flush=True)
                pipeline_status = "partial_success"
        else:
            msg = summarize_error(err, out, rc)
            stages["translation"] = {"status": "failed", "elapsed_sec": elapsed, "peak_rss_mb": None, "error": msg}
            print(f"      WARNING: Translation failed ({msg}); preserving other stage outputs.", file=sys.stderr, flush=True)
            pipeline_status = "partial_success"

        # 5. Phase 5: Speech Emotion Recognition (independent stage)
        emo_input_json = os.path.join(work_dir, "emotion_segments_input.json")
        emo_prefix = os.path.join(work_dir, "emotion")
        emo_json = f"{emo_prefix}.json"
        emo_items = build_emotion_segments_input(aligned_segments, duration_sec)
        if not emo_items:
            stages["emotion"] = {"status": "skipped", "reason": "no_valid_positive_duration_segments"}
            print("[4/4] Skipping Emotion Recognition: no valid positive-duration segments.", flush=True)
        else:
            with open(emo_input_json, "w", encoding="utf-8") as f:
                json.dump({"segments": emo_items}, f, ensure_ascii=False, indent=2)

            print("[4/4] Running Emotion Recognition (HuBERT)...", flush=True)
            emo_cmd = [
                VENV_PY["emotion"], SCRIPTS["emotion"],
                "--audio", audio_path,
                "--segments-json", emo_input_json,
                "--out-prefix", emo_prefix,
                "--threads", str(args.threads),
                "--confidence-threshold", str(args.confidence_threshold),
                "--window-sec", str(args.window_sec),
                "--window-overlap", str(args.window_overlap),
            ]
            if args.emotion_model_dir:
                emo_cmd.extend(["--model-dir", args.emotion_model_dir])

            rc, out, err, elapsed = run_stage_subprocess(emo_cmd)
            if rc == 0 and os.path.isfile(emo_json):
                try:
                    with open(emo_json, "r", encoding="utf-8") as f:
                        emotion_data = json.load(f)
                    stages["emotion"] = {
                        "status": "completed",
                        "elapsed_sec": elapsed,
                        "peak_rss_mb": emotion_data.get("peak_rss_mb"),
                        "status_counts": emotion_data.get("status_counts", {}),
                    }
                    print(
                        f"      Emotion complete in {elapsed:.2f}s "
                        f"(Peak RSS: {stages['emotion']['peak_rss_mb']} MiB)",
                        flush=True,
                    )
                except Exception as exc:
                    emotion_data = None
                    stages["emotion"] = {
                        "status": "failed",
                        "elapsed_sec": elapsed,
                        "peak_rss_mb": None,
                        "error": f"Failed to read emotion JSON: {exc}",
                    }
                    print(f"      WARNING: Emotion JSON read failed: {exc}", file=sys.stderr, flush=True)
                    pipeline_status = "partial_success"
            else:
                msg = summarize_error(err, out, rc)
                stages["emotion"] = {"status": "failed", "elapsed_sec": elapsed, "peak_rss_mb": None, "error": msg}
                print(f"      WARNING: Emotion stage failed ({msg}); preserving other stage outputs.", file=sys.stderr, flush=True)
                pipeline_status = "partial_success"

        total_elapsed = round(time.perf_counter() - total_start, 2)
        payload = merge_pipeline_outputs(
            audio_file=rel_audio,
            audio_duration_sec=duration_sec,
            pipeline_status=pipeline_status,
            stages=stages,
            aligned_segments=aligned_segments,
            translation_data=translation_data,
            emotion_data=emotion_data,
            config=config,
            total_elapsed_sec=total_elapsed,
        )
        json_path, txt_path = write_pipeline_outputs(out_prefix, payload)
        print(f"[Phase 6] Status: {pipeline_status} | Total time: {total_elapsed:.2f}s")
        print(f"[Phase 6] Saved JSON: {json_path}")
        print(f"[Phase 6] Saved TXT : {txt_path}")
        exit_code = 0 if pipeline_status == "completed" else 2
        return exit_code
    finally:
        if not args.keep_intermediates and os.path.isdir(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DubVerse AI Phase 6: Integrated CPU Pipeline (STT -> Diarization -> Translation -> Emotion)"
    )
    parser.add_argument("--audio", required=True, help="Path to input WAV/MP3/FLAC/M4A/OGG file")
    parser.add_argument("--out-prefix", default=None, help="Output prefix without extension")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads per stage (default: 4)")
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=-1,
        help="Known speaker count (>=1) or -1 for automatic diarization (default: -1)",
    )
    parser.add_argument(
        "--speaker-overlap-threshold",
        type=float,
        default=DEFAULT_SPEAKER_OVERLAP_THRESHOLD,
        help="Initial heuristic share threshold for speaker assignment (default: 0.55)",
    )
    parser.add_argument(
        "--min-speaker-coverage",
        type=float,
        default=DEFAULT_MIN_SPEAKER_COVERAGE,
        help="Initial heuristic minimum STT coverage fraction for speaker assignment (default: 0.20)",
    )
    parser.add_argument(
        "--translation-model",
        default="gemini-3.5-flash-lite",
        help="Gemini model passed to Phase 3 translate.py (default: gemini-3.5-flash-lite)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.55,
        help="HuBERT confidence threshold; below -> uncertain + neutral fallback (default: 0.55)",
    )
    parser.add_argument("--window-sec", type=float, default=5.0, help="Emotion window duration (s)")
    parser.add_argument("--window-overlap", type=float, default=1.0, help="Emotion window overlap (s)")
    parser.add_argument(
        "--emotion-model-dir",
        default=None,
        help="Optional override path to local HuBERT model directory",
    )
    parser.add_argument(
        "--keep-intermediates",
        action="store_true",
        help="Keep intermediate stage outputs under pipeline/work/",
    )
    args = parser.parse_args()

    try:
        code = run_pipeline(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(code)


if __name__ == "__main__":
    main()
