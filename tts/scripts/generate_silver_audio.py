
from pathlib import Path
from datetime import datetime, timezone
from io import BytesIO
import time
import traceback

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch

from hdfs import InsecureClient
from voicetut_tts import VoiceTutTTS


# ==================================================
# 1. Configuration
# ==================================================

MODEL_ID = "mohammedaly22/VoiceTut-TTS"
SPEAKER = "Mohammed"

HDFS_URL = "http://namenode:9870"
HDFS_USER = "root"

SILVER_PATH = "/data/silver/segments"

AUDIO_OUTPUT_PATH = "/data/gold/generated_audio"
METADATA_OUTPUT_PATH = "/data/gold/metadata/tts_generation"

LOCAL_AUDIO_DIR = Path("/app/tts/output/generated")
LOCAL_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 20


# ==================================================
# 2. Connect to HDFS
# ==================================================

print("Connecting to HDFS...")

client = InsecureClient(
    HDFS_URL,
    user=HDFS_USER
)

client.status(SILVER_PATH)

print("HDFS connection successful!")


# ==================================================
# 3. Read Silver Parquet files
# ==================================================

print("\nReading Silver dataset...")

parquet_files = []

for filename, metadata in client.list(
    SILVER_PATH,
    status=True
):
    if (
        metadata["type"] == "FILE"
        and filename.endswith(".parquet")
    ):
        parquet_files.append(filename)

if not parquet_files:
    raise RuntimeError("No Parquet files found in Silver.")

tables = []

for filename in parquet_files:

    hdfs_file = f"{SILVER_PATH}/{filename}"

    print(f"Reading: {hdfs_file}")

    with client.read(hdfs_file) as reader:
        parquet_table = pq.read_table(
            BytesIO(reader.read())
        )

    tables.append(parquet_table)

silver_table = pa.concat_tables(tables)
silver_df = silver_table.to_pandas()

print("Total Silver records:", len(silver_df))


# ==================================================
# 4. Select eligible records
# ==================================================

required_columns = [
    "record_id",
    "segment_id",
    "segment_index",
    "segment_text",
    "segment_status",
    "language",
    "dialect"
]

missing_columns = [
    column for column in required_columns
    if column not in silver_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing Silver columns: {missing_columns}"
    )

eligible_df = silver_df[
    (silver_df["segment_status"] == "ready")
    & (silver_df["segment_text"].notna())
    & (silver_df["segment_text"].str.strip() != "")
].copy()

eligible_df = eligible_df.sort_values(
    "segment_id"
).head(BATCH_SIZE)

print("\nEligible records:", len(eligible_df))

if eligible_df.empty:
    raise RuntimeError("No eligible records found.")


# ==================================================
# 5. Prepare HDFS output directories
# ==================================================

run_time = datetime.now(timezone.utc)

generation_date = run_time.strftime("%Y-%m-%d")
run_id = run_time.strftime("%Y%m%dT%H%M%SZ")

audio_hdfs_dir = (
    f"{AUDIO_OUTPUT_PATH}/generation_date={generation_date}"
)

metadata_hdfs_dir = (
    f"{METADATA_OUTPUT_PATH}/generation_date={generation_date}"
)

client.makedirs(audio_hdfs_dir)
client.makedirs(metadata_hdfs_dir)


# ==================================================
# 6. Load TTS model
# ==================================================

print("\nLoading VoiceTut-TTS...")

tts = VoiceTutTTS.from_pretrained(MODEL_ID)

print("Model loaded successfully!")


# ==================================================
# 7. Generate audio
# ==================================================

results = []

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

for index, row in enumerate(
    eligible_df.to_dict("records"),
    start=1
):

    segment_id = row["segment_id"]
    record_id = row["record_id"]
    segment_text = row["segment_text"]

    audio_filename = f"{segment_id}.wav"

    local_audio_path = (
        LOCAL_AUDIO_DIR / audio_filename
    )

    hdfs_audio_path = (
        f"{audio_hdfs_dir}/{audio_filename}"
    )

    print(
        f"\nProcessing {index}/{len(eligible_df)}: "
        f"{segment_id}"
    )

    result = {
        "record_id": record_id,
        "segment_id": segment_id,
        "segment_index": row["segment_index"],
        "segment_text": segment_text,
        "language": row["language"],
        "dialect": row["dialect"],
        "speaker": SPEAKER,
        "model_id": MODEL_ID,
        "audio_path": hdfs_audio_path,
        "generation_status": "failed",
        "generation_time_seconds": None,
        "audio_duration_seconds": None,
        "sample_rate": None,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "error_message": None
    }

    try:

        # Skip files already generated and uploaded.
        try:
            client.status(hdfs_audio_path)

            print("Audio already exists in HDFS. Skipping.")

            result["generation_status"] = "already_exists"

            results.append(result)
            continue

        except Exception:
            pass

        start_time = time.perf_counter()

        tts.synthesize(
            segment_text,
            speaker=SPEAKER,
            output=str(local_audio_path)
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time

        if not local_audio_path.exists():
            raise FileNotFoundError(
                "TTS did not produce the expected WAV file."
            )

        # Inspect generated audio.
        audio_info = sf.info(str(local_audio_path))

        # Upload WAV directly to HDFS.
        with open(local_audio_path, "rb") as audio_file:
            client.write(
                hdfs_audio_path,
                audio_file,
                overwrite=False
            )

        result["generation_status"] = "success"
        result["generation_time_seconds"] = round(
            elapsed, 2
        )
        result["audio_duration_seconds"] = round(
            audio_info.duration, 3
        )
        result["sample_rate"] = audio_info.samplerate

        print(f"Generation time: {elapsed:.2f}s")
        print(f"Audio duration: {audio_info.duration:.2f}s")
        print(f"Sample rate: {audio_info.samplerate}")
        print("Uploaded to HDFS successfully!")

    except Exception as e:

        result["generation_status"] = "failed"
        result["error_message"] = str(e)

        print("Generation failed:", str(e))

        traceback.print_exc()

    results.append(result)


# ==================================================
# 8. Save generation metadata to HDFS
# ==================================================

print("\nSaving generation metadata...")

metadata_filename = f"generation_{run_id}.parquet"

metadata_hdfs_path = (
    f"{metadata_hdfs_dir}/{metadata_filename}"
)

metadata_table = pa.Table.from_pylist(results)

buffer = BytesIO()

pq.write_table(
    metadata_table,
    buffer,
    compression="snappy"
)

buffer.seek(0)

client.write(
    metadata_hdfs_path,
    buffer,
    overwrite=False
)

print("Metadata uploaded:", metadata_hdfs_path)


# ==================================================
# 9. Summary
# ==================================================

successful = sum(
    r["generation_status"] == "success"
    for r in results
)

failed = sum(
    r["generation_status"] == "failed"
    for r in results
)

skipped = sum(
    r["generation_status"] == "already_exists"
    for r in results
)

print("\n========== GENERATION SUMMARY ==========")

print("Selected records:", len(results))
print("Successfully generated:", successful)
print("Already existed:", skipped)
print("Failed:", failed)

print("Audio directory:", audio_hdfs_dir)
print("Metadata file:", metadata_hdfs_path)

if torch.cuda.is_available():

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

print("\nTTS batch completed.")
