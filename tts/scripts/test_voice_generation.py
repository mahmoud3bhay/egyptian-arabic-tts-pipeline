
from pathlib import Path
import torch
from voicetut_tts import VoiceTutTTS


# ==========================================
# 1. Configuration
# ==========================================

MODEL_ID = "mohammedaly22/VoiceTut-TTS"

OUTPUT_DIR = Path("tts/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "first_test.wav"

TEXT = "ازيك؟ عامل ايه؟ النهارده الجو جميل جدا."


# ==========================================
# 2. Check GPU
# ==========================================

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA is unavailable. Running on CPU.")


# ==========================================
# 3. Load model
# ==========================================

print("\nLoading VoiceTut-TTS model...")

tts = VoiceTutTTS.from_pretrained(MODEL_ID)

print("Model loaded successfully!")


# ==========================================
# 4. Generate speech
# ==========================================

print("\nGenerating speech...")

tts.synthesize(
    TEXT,
    speaker="Mohammed",
    output=str(OUTPUT_FILE)
)

print("\nAudio generated successfully!")
print("Output:", OUTPUT_FILE.resolve())
