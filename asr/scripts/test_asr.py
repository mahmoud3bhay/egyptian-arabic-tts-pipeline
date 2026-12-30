
from pathlib import Path
from io import BytesIO
from arabic_normalization import normalize_arabic_text
import torch
import soundfile as sf

from hdfs import InsecureClient
from faster_whisper import WhisperModel
from jiwer import wer, cer


# ==========================================
# 1. Configuration
# ==========================================

HDFS_URL = "http://namenode:9870"
HDFS_USER = "root"

AUDIO_HDFS_DIR = "/data/gold/generated_audio"

MODEL_ID = "Marwan101/whisper-large-v3-turbo-egyptian-arabic-ct2-int8"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "int8_float16" if DEVICE == "cuda" else "int8"


# ==========================================
# 2. Connect to HDFS
# ==========================================

print("Connecting to HDFS...")

client = InsecureClient(
    HDFS_URL,
    user=HDFS_USER
)

print("Connected successfully!")


# ==========================================
# 3. Find one generated WAV file
# ==========================================

print("\nFinding generated audio...")

audio_files = []

for root, dirs, files in client.walk(AUDIO_HDFS_DIR):

    for filename in files:

        if filename.endswith(".wav"):

            audio_files.append(
                f"{root}/{filename}"
            )

if not audio_files:
    raise RuntimeError("No generated WAV files found in HDFS.")

audio_hdfs_path = sorted(audio_files)[0]

print("Selected audio:", audio_hdfs_path)


# ==========================================
# 4. Download audio into memory
# ==========================================

with client.read(audio_hdfs_path) as reader:
    audio_bytes = reader.read()

audio, sample_rate = sf.read(
    BytesIO(audio_bytes),
    dtype="float32"
)

print("Sample rate:", sample_rate)
print("Audio shape:", audio.shape)


# ==========================================
# 5. Load Whisper ASR model
# ==========================================

print("\nLoading ASR model...")

print("Device:", DEVICE)
print("Compute type:", COMPUTE_TYPE)

model = WhisperModel(
    MODEL_ID,
    device=DEVICE,
    compute_type=COMPUTE_TYPE
)

print("ASR model loaded successfully!")


# ==========================================
# 6. Transcribe audio
# ==========================================

print("\nTranscribing audio...")

segments, info = model.transcribe(
    audio,
    language="ar",
    beam_size=5,
    vad_filter=False
)

transcription = " ".join(
    segment.text.strip()
    for segment in segments
)

print("\nDetected language:", info.language)
print("Language probability:", info.language_probability)

print("\nASR transcription:")
print(transcription)


# ==========================================
# 7. Retrieve reference text
# ==========================================

# The generated WAV filename is the segment_id.
segment_id = Path(audio_hdfs_path).stem

metadata_path = "/data/gold/metadata/tts_generation"

metadata_files = []

for root, dirs, files in client.walk(metadata_path):

    for filename in files:

        if filename.endswith(".parquet"):

            metadata_files.append(
                f"{root}/{filename}"
            )

if not metadata_files:
    raise RuntimeError("No generation metadata found.")

import pyarrow.parquet as pq
import pandas as pd

reference_text = None

for metadata_file in sorted(metadata_files):

    with client.read(metadata_file) as reader:
        metadata_df = pq.read_table(
            BytesIO(reader.read())
        ).to_pandas()

    matched = metadata_df[
        metadata_df["segment_id"] == segment_id
    ]

    if not matched.empty:

        reference_text = matched.iloc[0]["segment_text"]
        break

if reference_text is None:
    raise RuntimeError(
        f"Reference text not found for {segment_id}"
    )


# ==========================================
# 8. Calculate WER and CER
# ==========================================

print("\nCalculating metrics...")

normalized_reference = normalize_arabic_text(
    reference_text
)

normalized_transcription = normalize_arabic_text(
    transcription
)

raw_wer = wer(reference_text, transcription)
raw_cer = cer(reference_text, transcription)

normalized_wer = wer(
    normalized_reference,
    normalized_transcription
)

normalized_cer = cer(
    normalized_reference,
    normalized_transcription
)

print("\n========== ASR RESULTS ==========")

print(f"Raw WER:        {raw_wer:.4f}")
print(f"Raw CER:        {raw_cer:.4f}")

print(f"Normalized WER: {normalized_wer:.4f}")
print(f"Normalized CER: {normalized_cer:.4f}")

print("\nNormalized reference:")
print(normalized_reference)

print("\nNormalized transcription:")
print(normalized_transcription)