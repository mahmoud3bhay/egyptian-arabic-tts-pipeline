
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import tempfile
import os
import traceback

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from hdfs import InsecureClient
from faster_whisper import WhisperModel
from jiwer import wer, cer

from arabic_normalization import normalize_arabic_text


# ==================================================
# 1. Configuration
# ==================================================

HDFS_URL = "http://namenode:9870"
HDFS_USER = "root"

METADATA_PATH = "/data/gold/metadata/tts_generation"

QUALITY_OUTPUT_PATH = "/data/gold/quality"

MODEL_ID = (
    "Marwan101/whisper-large-v3-turbo-egyptian-arabic-ct2-int8"
)

DEVICE = "cuda"
COMPUTE_TYPE = "int8_float16"

SILENCE_THRESHOLD = 0.01
CLIPPING_THRESHOLD = 0.999


# ==================================================
# 2. Connect to HDFS
# ==================================================

print("Connecting to HDFS...")

client = InsecureClient(
    HDFS_URL,
    user=HDFS_USER
)

print("HDFS connection successful!")


# ==================================================
# 3. Read generation metadata
# ==================================================

print("\nReading generation metadata...")

metadata_files = []

for root, dirs, files in client.walk(METADATA_PATH):

    for filename in files:

        if filename.endswith(".parquet"):

            metadata_files.append(
                f"{root}/{filename}"
            )

if not metadata_files:
    raise RuntimeError("No generation metadata files found.")

metadata_tables = []

for metadata_file in sorted(metadata_files):

    print("Reading:", metadata_file)

    with client.read(metadata_file) as reader:

        table = pq.read_table(
            BytesIO(reader.read())
        )

    metadata_tables.append(table)

metadata_table = pa.concat_tables(
    metadata_tables,
    promote_options="default"
)

metadata_df = metadata_table.to_pandas()

print("Total metadata records:", len(metadata_df))


# ==================================================
# 4. Select successfully generated audio
# ==================================================

required_columns = [
    "segment_id",
    "segment_text",
    "audio_path",
    "generation_status"
]

missing_columns = [
    column for column in required_columns
    if column not in metadata_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing metadata columns: {missing_columns}"
    )

eligible_df = metadata_df[
    (metadata_df["generation_status"] == "success")
    & (metadata_df["audio_path"].notna())
    & (metadata_df["segment_text"].notna())
    & (metadata_df["segment_text"].str.strip() != "")
].copy()

# If a segment appears in multiple generation runs,
# keep its latest successful metadata record.
if "generated_at" in eligible_df.columns:
    eligible_df = eligible_df.sort_values("generated_at")

eligible_df = eligible_df.drop_duplicates(
    subset=["segment_id"],
    keep="last"
)

eligible_df = eligible_df.sort_values("segment_id")

print("Eligible audio records:", len(eligible_df))

if eligible_df.empty:
    raise RuntimeError("No successfully generated audio records found.")


# ==================================================
# 5. Load ASR model once
# ==================================================

print("\nLoading ASR model...")

print("Model:", MODEL_ID)
print("Device:", DEVICE)
print("Compute type:", COMPUTE_TYPE)

model = WhisperModel(
    MODEL_ID,
    device=DEVICE,
    compute_type=COMPUTE_TYPE
)

print("ASR model loaded successfully!")


# ==================================================
# 6. Audio quality metrics
# ==================================================

def calculate_audio_metrics(audio, sample_rate):

    audio = np.asarray(audio)

    duration = len(audio) / sample_rate

    absolute_audio = np.abs(audio)

    peak_amplitude = float(
        np.max(absolute_audio)
    )

    rms_amplitude = float(
        np.sqrt(np.mean(np.square(audio)))
    )

    silence_ratio = float(
        np.mean(absolute_audio < SILENCE_THRESHOLD)
    )

    clipping_ratio = float(
        np.mean(absolute_audio >= CLIPPING_THRESHOLD)
    )

    channels = (
        1 if audio.ndim == 1
        else audio.shape[1]
    )

    return {
        "audio_duration_seconds": round(duration, 3),
        "sample_rate": sample_rate,
        "channels": channels,
        "peak_amplitude": round(peak_amplitude, 5),
        "rms_amplitude": round(rms_amplitude, 5),
        "silence_ratio": round(silence_ratio, 5),
        "clipping_ratio": round(clipping_ratio, 5)
    }


# ==================================================
# 7. Process audio records
# ==================================================

results = []

if DEVICE == "cuda":
    import torch
    torch.cuda.reset_peak_memory_stats()

for index, row in enumerate(
    eligible_df.to_dict("records"),
    start=1
):

    segment_id = row["segment_id"]
    reference_text = row["segment_text"]
    audio_hdfs_path = row["audio_path"]

    print(
        f"\nProcessing {index}/{len(eligible_df)}: "
        f"{segment_id}"
    )

    result = {
        "segment_id": segment_id,
        "reference_text": reference_text,
        "asr_transcription": None,

        "raw_wer": None,
        "normalized_wer": None,

        "raw_cer": None,
        "normalized_cer": None,

        "audio_duration_seconds": None,
        "sample_rate": None,
        "channels": None,

        "peak_amplitude": None,
        "rms_amplitude": None,
        "silence_ratio": None,
        "clipping_ratio": None,

        "asr_language": None,
        "language_probability": None,

        "audio_path": audio_hdfs_path,
        "asr_model_id": MODEL_ID,

        "assessment_status": "failed",
        "assessment_time": datetime.now(
            timezone.utc
        ).isoformat(),

        "error_message": None
    }

    local_audio_path = None

    try:

        # ------------------------------------------
        # Download audio from HDFS
        # ------------------------------------------

        with client.read(audio_hdfs_path) as reader:
            audio_bytes = reader.read()

        # ------------------------------------------
        # Save temporarily for ASR decoding
        # faster-whisper will resample to 16 kHz.
        # ------------------------------------------

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_audio:

            temp_audio.write(audio_bytes)
            local_audio_path = temp_audio.name

        # ------------------------------------------
        # Read audio for technical metrics
        # ------------------------------------------

        audio, sample_rate = sf.read(
            BytesIO(audio_bytes),
            dtype="float32"
        )

        audio_metrics = calculate_audio_metrics(
            audio,
            sample_rate
        )

        # ------------------------------------------
        # ASR transcription
        # ------------------------------------------

        segments, info = model.transcribe(
            local_audio_path,
            language="ar",
            beam_size=5,
            vad_filter=False
        )

        transcription = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        # ------------------------------------------
        # Text normalization
        # ------------------------------------------

        normalized_reference = normalize_arabic_text(
            reference_text
        )

        normalized_transcription = normalize_arabic_text(
            transcription
        )

        # ------------------------------------------
        # Calculate WER and CER
        # ------------------------------------------

        raw_wer = wer(
            reference_text,
            transcription
        )

        raw_cer = cer(
            reference_text,
            transcription
        )

        normalized_wer = wer(
            normalized_reference,
            normalized_transcription
        )

        normalized_cer = cer(
            normalized_reference,
            normalized_transcription
        )

        # ------------------------------------------
        # Update result
        # ------------------------------------------

        result.update(audio_metrics)

        result["asr_transcription"] = transcription

        result["raw_wer"] = float(raw_wer)
        result["normalized_wer"] = float(normalized_wer)

        result["raw_cer"] = float(raw_cer)
        result["normalized_cer"] = float(normalized_cer)

        result["asr_language"] = info.language

        result["language_probability"] = float(
            info.language_probability
        )

        result["assessment_status"] = "success"

        print("WER:", round(normalized_wer, 4))
        print("CER:", round(normalized_cer, 4))
        print("Duration:", audio_metrics["audio_duration_seconds"])
        print("Silence ratio:", audio_metrics["silence_ratio"])
        print("Clipping ratio:", audio_metrics["clipping_ratio"])

    except Exception as e:

        result["assessment_status"] = "failed"
        result["error_message"] = str(e)

        print("Assessment failed:", str(e))

        traceback.print_exc()

    finally:

        if local_audio_path and os.path.exists(local_audio_path):
            os.remove(local_audio_path)

    results.append(result)


# ==================================================
# 8. Save assessment results to HDFS
# ==================================================

print("\nSaving assessment results...")

run_time = datetime.now(timezone.utc)

assessment_date = run_time.strftime("%Y-%m-%d")

run_id = run_time.strftime("%Y%m%dT%H%M%SZ")

output_directory = (
    f"{QUALITY_OUTPUT_PATH}/assessment_date={assessment_date}"
)

client.makedirs(output_directory)

output_filename = f"audio_quality_{run_id}.parquet"

output_hdfs_path = (
    f"{output_directory}/{output_filename}"
)

results_df = pd.DataFrame(results)

results_table = pa.Table.from_pandas(
    results_df,
    preserve_index=False
)

buffer = BytesIO()

pq.write_table(
    results_table,
    buffer,
    compression="snappy"
)

buffer.seek(0)

client.write(
    output_hdfs_path,
    buffer,
    overwrite=False
)

print("Assessment results saved:", output_hdfs_path)


# ==================================================
# 9. Assessment summary
# ==================================================

successful = sum(
    r["assessment_status"] == "success"
    for r in results
)

failed = sum(
    r["assessment_status"] == "failed"
    for r in results
)

successful_df = results_df[
    results_df["assessment_status"] == "success"
]

print("\n========== ASSESSMENT SUMMARY ==========")

print("Total records:", len(results))
print("Successfully assessed:", successful)
print("Failed:", failed)

if not successful_df.empty:

    print("\nAverage metrics:")

    print(
        "Average normalized WER:",
        round(successful_df["normalized_wer"].mean(), 4)
    )

    print(
        "Average normalized CER:",
        round(successful_df["normalized_cer"].mean(), 4)
    )

    print(
        "Average silence ratio:",
        round(successful_df["silence_ratio"].mean(), 4)
    )

    print(
        "Average clipping ratio:",
        round(successful_df["clipping_ratio"].mean(), 4)
    )

print("\nHDFS output:", output_hdfs_path)

if DEVICE == "cuda":

    allocated = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    reserved = (
        torch.cuda.max_memory_reserved()
        / (1024 ** 3)
    )

    print("\nGPU resource usage:")
    print(f"Peak allocated: {allocated:.2f} GB")
    print(f"Peak reserved: {reserved:.2f} GB")

print("\nBatch audio assessment completed!")
