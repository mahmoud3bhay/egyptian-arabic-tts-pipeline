
import uuid
from datetime import datetime, timezone
import io

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hdfs import InsecureClient


# =========================================================
# 1. Configuration
# =========================================================

HDFS_URL = "http://namenode:9870"
HDFS_USER = "root"

QUALITY_SOURCE = "/data/gold/quality"

GENERATED_AUDIO_SOURCE = "/data/gold/generated_audio"

CLASSIFIED_DESTINATION = "/data/gold/classified_audio"

VERY_GOOD_DESTINATION = f"{CLASSIFIED_DESTINATION}/very_good"
GOOD_DESTINATION = f"{CLASSIFIED_DESTINATION}/good"
BAD_DESTINATION = f"{CLASSIFIED_DESTINATION}/bad"

METADATA_DESTINATION = f"{CLASSIFIED_DESTINATION}/metadata"

# Initial classification thresholds
VERY_GOOD_WER = 0.20
GOOD_WER = 0.40

VERY_GOOD_CLIPPING = 0.001
GOOD_CLIPPING = 0.01

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%dT%H%M%SZ"
) + "_" + uuid.uuid4().hex[:8]

CLASSIFICATION_DATE = datetime.now(
    timezone.utc
).strftime("%Y-%m-%d")


# =========================================================
# 2. HDFS Connection
# =========================================================

client = InsecureClient(HDFS_URL, user=HDFS_USER)


# =========================================================
# 3. Read Assessment Metadata
# =========================================================

def read_quality_assessments():

    print("Reading audio quality assessment files...")

    tables = []

    for root, _, files in client.walk(QUALITY_SOURCE):

        for filename in files:

            if not filename.endswith(".parquet"):
                continue

            remote_path = f"{root}/{filename}"

            print(f"Reading: {remote_path}")

            # Download the Parquet file into memory
            with client.read(remote_path) as reader:
                parquet_data = reader.read()

            # BytesIO provides the seekable interface PyArrow needs
            table = pq.read_table(
                io.BytesIO(parquet_data)
            )

            tables.append(table)

    if not tables:
        raise RuntimeError(
            "No quality assessment Parquet files found."
        )

    df = pd.concat(
        [table.to_pandas() for table in tables],
        ignore_index=True
    )

    if df.empty:
        raise RuntimeError("Assessment dataset is empty.")

    print(f"Assessment records loaded: {len(df)}")

    return df


# =========================================================
# 4. Classify Audio
# =========================================================

def classify_audio(row):

    status = row.get("assessment_status")

    wer = row.get("normalized_wer")
    clipping = row.get("clipping_ratio")

    if status != "success":
        return pd.Series({
            "quality_category": "bad",
            "classification_reason": "Assessment failed"
        })

    if pd.isna(wer) or pd.isna(clipping):
        return pd.Series({
            "quality_category": "bad",
            "classification_reason": "Missing quality metrics"
        })

    if wer < 0 or clipping < 0:
        return pd.Series({
            "quality_category": "bad",
            "classification_reason": "Invalid quality metrics"
        })

    if wer <= VERY_GOOD_WER and clipping <= VERY_GOOD_CLIPPING:

        return pd.Series({
            "quality_category": "very_good",
            "classification_reason": (
                "Low normalized WER and negligible clipping"
            )
        })

    if wer <= GOOD_WER and clipping <= GOOD_CLIPPING:

        return pd.Series({
            "quality_category": "good",
            "classification_reason": (
                "Acceptable normalized WER and clipping"
            )
        })

    return pd.Series({
        "quality_category": "bad",
        "classification_reason": (
            "WER or clipping exceeds acceptable threshold"
        )
    })


# =========================================================
# 5. Copy Audio Files in HDFS
# =========================================================

def copy_audio_file(source_path, destination_path):

    if not client.status(source_path, strict=False):
        raise FileNotFoundError(
            f"Source audio file not found: {source_path}"
        )

    # Create destination directory
    destination_dir = destination_path.rsplit("/", 1)[0]

    client.makedirs(destination_dir)

    # Skip existing files
    if client.status(destination_path, strict=False):
        print(f"Already exists, skipping: {destination_path}")
        return "already_exists"

    # Copy bytes through WebHDFS
    with client.read(source_path) as reader:
        with client.write(destination_path, overwrite=False) as writer:

            while True:
                chunk = reader.read(1024 * 1024)

                if not chunk:
                    break

                writer.write(chunk)

    return "copied"


# =========================================================
# 6. Main Classification Workflow
# =========================================================

def main():

    print("=" * 60)
    print("AUDIO QUALITY CLASSIFICATION")
    print("=" * 60)

    df = read_quality_assessments()

    required_columns = [
        "segment_id",
        "audio_path",
        "assessment_status",
        "normalized_wer",
        "clipping_ratio"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing assessment columns: {missing_columns}"
        )

    # Keep the latest assessment for each segment
    if "assessed_at" in df.columns:
        df = df.sort_values("assessed_at")

    df = df.drop_duplicates(
        subset=["segment_id"],
        keep="last"
    )

    print(f"Unique segments: {len(df)}")

    # Apply classification
    classifications = df.apply(
        classify_audio,
        axis=1
    )

    df["quality_category"] = classifications[
        "quality_category"
    ]

    df["classification_reason"] = classifications[
        "classification_reason"
    ]

    df["classification_date"] = CLASSIFICATION_DATE
    df["classification_run_id"] = RUN_ID

    # Copy each audio file
    copied_count = 0
    skipped_count = 0
    failed_count = 0

    print("\nCopying audio files to classified directories...")

    for _, row in df.iterrows():

        source_path = row["audio_path"]

        category = row["quality_category"]

        if category == "very_good":
            destination_root = VERY_GOOD_DESTINATION

        elif category == "good":
            destination_root = GOOD_DESTINATION

        else:
            destination_root = BAD_DESTINATION

        date_partition = (
            f"assessment_date={CLASSIFICATION_DATE}"
        )

        filename = source_path.rsplit("/", 1)[-1]

        destination_path = (
            f"{destination_root}/"
            f"{date_partition}/{filename}"
        )

        try:

            result = copy_audio_file(
                source_path,
                destination_path
            )

            df.loc[
                df["segment_id"] == row["segment_id"],
                "classified_audio_path"
            ] = destination_path

            if result == "copied":
                copied_count += 1
                print(f"Copied: {filename} -> {category}")

            else:
                skipped_count += 1
                print(f"Skipped: {filename}")

        except Exception as error:

            failed_count += 1

            print(
                f"Failed to copy {filename}: {error}"
            )

            df.loc[
                df["segment_id"] == row["segment_id"],
                "classified_audio_path"
            ] = None

            df.loc[
                df["segment_id"] == row["segment_id"],
                "copy_status"
            ] = "failed"

    # Fill successful copy statuses
    if "copy_status" not in df.columns:
        df["copy_status"] = "success"

    df["copy_status"] = df["copy_status"].fillna("success")

    # =====================================================
    # 7. Save Classification Metadata
    # =====================================================

    metadata_dir = (
        f"{METADATA_DESTINATION}/"
        f"classification_date={CLASSIFICATION_DATE}"
    )

    client.makedirs(metadata_dir)

    metadata_path = (
        f"{metadata_dir}/classification_{RUN_ID}.parquet"
    )

    table = pa.Table.from_pandas(
        df,
        preserve_index=False
    )

    # Serialize Parquet into an in-memory buffer
    parquet_buffer = io.BytesIO()

    pq.write_table(table, parquet_buffer)

    # Upload the serialized bytes to HDFS
    parquet_buffer.seek(0)

    with client.write(metadata_path, overwrite=False) as writer:
        writer.write(parquet_buffer.getvalue())

    print(f"Classification metadata saved: {metadata_path}")

    # =====================================================
    # 8. Summary
    # =====================================================

    print("\n" + "=" * 60)
    print("CLASSIFICATION SUMMARY")
    print("=" * 60)

    print(
        df["quality_category"].value_counts().to_string()
    )

    print(f"\nTotal records: {len(df)}")
    print(f"Copied: {copied_count}")
    print(f"Already existed: {skipped_count}")
    print(f"Copy failures: {failed_count}")

    print(f"\nClassification metadata: {metadata_path}")

    print("\nClassification completed.")


if __name__ == "__main__":
    main()
