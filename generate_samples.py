import os
import sys
import time
import torch

# Configure PyTorch to run on CPU with 4 threads (matching 4 Performance cores on i5-13420H).
torch.set_num_threads(4)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(PROJECT_DIR, "mithi-v1-edge")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "test_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Allow importing Mithi directly from the downloaded mithi-v1-edge folder.
sys.path.insert(0, MODEL_DIR)
from run import Mithi, SR  # noqa: E402

TEXT = "आज मौसम कितना अच्छा है! चलो, शाम को कहीं बाहर घूमने चलते हैं।"

SAMPLES = [
    ("charvi", os.path.join(OUTPUT_DIR, "test_female.wav")),
    ("satvik", os.path.join(OUTPUT_DIR, "test_male.wav")),
]


def main():
    print(f"Device: cpu | PyTorch threads: {torch.get_num_threads()}")
    load_start = time.perf_counter()
    tts = Mithi(model_dir=MODEL_DIR, device="cpu")
    load_time = time.perf_counter() - load_start
    print(f"Model loaded in {load_time:.2f} s")

    for voice, output_path in SAMPLES:
        start = time.perf_counter()
        audio = tts.synthesize(TEXT, lang="hi", voice=voice)
        tts.save(audio, output_path)
        elapsed = time.perf_counter() - start
        duration_sec = len(audio) / SR
        print(f"Saved {output_path} | voice={voice} | audio={duration_sec:.2f}s | gen_time={elapsed:.2f}s")


if __name__ == "__main__":
    main()
