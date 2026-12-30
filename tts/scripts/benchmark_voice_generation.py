
from pathlib import Path
import time
import torch
from voicetut_tts import VoiceTutTTS


# ==========================================
# 1. Configuration
# ==========================================

MODEL_ID = "mohammedaly22/VoiceTut-TTS"
SPEAKER = "Mohammed"

OUTPUT_DIR = Path("tts/output/benchmark")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SAMPLES = [
    "ازيك؟ عامل ايه؟ يا رب تكون بخير.",
    "أنا النهارده نزلت الشغل بدري ورجعت البيت الساعة خمسة.",
    "ممكن تساعدني في حل المشكلة دي؟",
    "الجو النهارده جميل جدا، والشمس طالعة والهواء لطيف.",
    "عايز أتعلم Python و Data Engineering بشكل عملي.",
    "عندي اجتماع بكرة الساعة 10 صباحا.",
    "لو سمحت، ممكن تبعتلي التقرير بعد ما تخلص مراجعته؟",
    "المشروع ده بيستخدم Apache Spark لمعالجة كميات كبيرة من البيانات.",
    "أنا مش متأكد من القرار ده، محتاج أفكر فيه شوية.",
    "أهلا بيك! أخبارك إيه؟ وحشتني جدا."
]


# ==========================================
# 2. Load model
# ==========================================

print("Loading VoiceTut-TTS...")

tts = VoiceTutTTS.from_pretrained(MODEL_ID)

print("Model loaded successfully.")


# ==========================================
# 3. Benchmark generation
# ==========================================

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

results = []

for index, text in enumerate(TEST_SAMPLES, start=1):

    output_file = OUTPUT_DIR / f"benchmark_{index:03d}.wav"

    print(f"\nGenerating sample {index}/{len(TEST_SAMPLES)}")

    start_time = time.perf_counter()

    tts.synthesize(
        text,
        speaker=SPEAKER,
        output=str(output_file)
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    results.append({
        "sample_id": index,
        "generation_time_seconds": round(elapsed, 2),
        "output_file": str(output_file),
        "file_exists": output_file.exists()
    })

    print(f"Generation time: {elapsed:.2f} seconds")
    print(f"File exists: {output_file.exists()}")


# ==========================================
# 4. Resource usage
# ==========================================

if torch.cuda.is_available():

    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 3)
    )

    print("\nGPU resource usage:")
    print(f"Peak allocated: {peak_allocated:.2f} GB")
    print(f"Peak reserved: {peak_reserved:.2f} GB")


# ==========================================
# 5. Summary
# ==========================================

print("\nBenchmark summary:")

for result in results:
    print(result)

print(f"\nGenerated {len(results)} samples.")
print(f"Output directory: {OUTPUT_DIR.resolve()}")
