import argparse
import os
import time

print("Loading faster-whisper...", flush=True)
from faster_whisper import WhisperModel  # noqa: E402

STT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_AUDIO = os.path.join(STT_DIR, "input", "jfk.flac")
DEFAULT_OUTPUT = os.path.join(STT_DIR, "output", "transcript_en.txt")
MODEL_CACHE_DIR = os.path.join(STT_DIR, "models")


def format_timestamp(seconds: float) -> str:
    """Convert seconds (float) into MM:SS.ms format."""
    total_ms = int(round(seconds * 1000))
    minutes, rem_ms = divmod(total_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{minutes:02d}:{secs:02d}.{ms // 10:02d}"


def transcribe_audio(audio_path: str, output_path: str, threads: int = 4) -> None:
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

    print(f"Loading Whisper 'small' model (device=cpu, compute_type=int8, threads={threads})...", flush=True)
    load_start = time.perf_counter()
    model = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        download_root=MODEL_CACHE_DIR,
    )
    load_time = time.perf_counter() - load_start
    print(f"Model ready in {load_time:.2f} s", flush=True)

    print(f"Transcribing: {audio_path}", flush=True)
    stt_start = time.perf_counter()
    segments_iter, info = model.transcribe(
        audio_path,
        language="en",
        task="transcribe",
        beam_size=5,
        vad_filter=True,
    )
    segments = list(segments_iter)
    stt_time = time.perf_counter() - stt_start

    lines = [
        "DubVerse AI — Phase 2 STT Transcript",
        f"Input Audio   : {audio_path}",
        "Model         : small (faster-whisper / CTranslate2)",
        f"CPU Config    : device=cpu, compute_type=int8, cpu_threads={threads}, vad_filter=True",
        f"Language      : {info.language} (prob={info.language_probability:.2f})",
        f"Audio Length  : {info.duration:.2f} s",
        f"Model Load    : {load_time:.2f} s",
        f"Transcribe    : {stt_time:.2f} s",
        "",
        "--- Timestamped Segments ---",
    ]

    full_text_parts = []
    for seg in segments:
        start_ts = format_timestamp(seg.start)
        end_ts = format_timestamp(seg.end)
        text = seg.text.strip()
        lines.append(f"[{start_ts} -> {end_ts}] {text}")
        if text:
            full_text_parts.append(text)

    lines.extend([
        "",
        "--- Full Transcript ---",
        " ".join(full_text_parts),
        "",
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved transcript to: {output_path}")
    print(f"Audio: {info.duration:.2f} s | Transcription time: {stt_time:.2f} s")
    for seg in segments:
        print(f"  [{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}] {seg.text.strip()}")


def main():
    parser = argparse.ArgumentParser(description="DubVerse AI Phase 2: Local English STT with faster-whisper")
    parser.add_argument("--audio", default=DEFAULT_AUDIO, help="Path to input English audio file")
    parser.add_argument("--out", default=DEFAULT_OUTPUT, help="Path to output transcript .txt file")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for CTranslate2 (default: 4)")
    args = parser.parse_args()
    transcribe_audio(args.audio, args.out, threads=args.threads)


if __name__ == "__main__":
    main()
