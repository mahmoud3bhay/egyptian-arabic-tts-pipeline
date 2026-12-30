# Egyptian Arabic TTS Data Pipeline

An end-to-end data engineering project for collecting, processing, generating, evaluating, and organizing Egyptian Arabic speech data using distributed data processing, deep learning, and big data technologies.


<img width="1672" height="941" alt="Egyptian Arabic TTS Data Pipeline (2)" src="https://github.com/user-attachments/assets/e2cd7e6c-39e7-4657-a702-0a92e2f6edbb" />



## 1. Project Overview

### What is this project?

The Egyptian Arabic TTS Data Pipeline is a data engineering project designed to build a structured dataset of Egyptian Arabic speech.

The pipeline starts by collecting Arabic text from external sources, stores the raw data in HDFS, processes and transforms it using Apache Spark, and generates speech from the processed text using a Text-to-Speech (TTS) model.

The generated audio is then evaluated using Automatic Speech Recognition (ASR) to estimate transcription accuracy. Based on the evaluation results and audio quality metrics, audio files are classified into different quality categories and organized in HDFS.

The project also introduces Apache Airflow to orchestrate and schedule the pipeline's individual stages.

### Project Objectives

- Build an automated data ingestion pipeline for Egyptian Arabic text.
- Implement a distributed data processing workflow using Apache Spark.
- Generate Egyptian Arabic speech using a locally running TTS model.
- Evaluate generated speech using ASR and text similarity metrics.
- Classify audio files based on their estimated quality.
- Store raw, processed, generated, and evaluated data in an organized HDFS structure.
- Introduce workflow orchestration using Apache Airflow.
- Build a scalable and reproducible data engineering architecture.

---

## 2. Architecture

The project follows a Medallion-inspired data architecture, with Bronze, Silver, and Gold layers.

```text
                 DATA SOURCES
                       |
                       v
              Python Data Ingestion
                       |
                       v
                HDFS - BRONZE
                 Raw Text Data
                       |
                       v
              Apache Spark (PySpark)
                       |
              Cleaning & Processing
              Text Segmentation
                       |
                       v
                HDFS - SILVER
                Processed Text
                       |
                       v
               VoiceTut-TTS Model
                       |
                 Speech Generation
                       |
                       v
                HDFS - GOLD
               Generated Audio
                       |
                       v
              ASR Quality Assessment
                 Whisper Model
                       |
             WER / CER / Audio Metrics
                       |
                       v
              Quality Classification
                       |
             +---------+---------+
             |         |         |
             v         v         v
          Very Good   Good      Bad
             |         |         |
             +---------+---------+
                       |
                       v
                HDFS - GOLD
              Classified Audio
```

**Orchestration layer:**

Apache Airflow is being integrated to manage the execution and dependencies between pipeline stages.

The intended workflow is:

```text
Bronze Ingestion
      |
      v
Silver Processing
      |
      v
TTS Generation
      |
      v
Quality Assessment
      |
      v
Quality Classification
```

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data ingestion, pipeline logic, and integrations |
| Apache Hadoop HDFS | Distributed storage |
| Apache Spark / PySpark | Distributed text processing |
| Docker & Docker Compose | Containerization and environment management |
| Apache Airflow | Workflow orchestration (integration in progress) |
| VoiceTut-TTS | Egyptian Arabic speech generation |
| Whisper | Automatic Speech Recognition |
| faster-whisper | Efficient local Whisper inference |
| jiwer | WER and CER evaluation |
| PyArrow | Parquet data processing |
| WebHDFS | Accessing HDFS from Python |
| Git & GitHub | Version control and project collaboration |

### Hardware

The initial development and model testing environment uses:

- OS: Windows 11
- GPU: NVIDIA GeForce GTX 1650 Ti
- GPU VRAM: 4 GB
- System RAM: 16 GB
- Docker Desktop with WSL2

The TTS and ASR workloads run inside GPU-enabled Docker containers.

---

## 4. Pipeline Implementation

### M1 — Data Ingestion (Completed)

**Objective:** Collect Egyptian Arabic text and store it in the Bronze layer.

The ingestion component uses the Egyptian Arabic Wikipedia MediaWiki API to retrieve random articles and their metadata.

The Python scraper collects:

- Article title and text.
- Source URL and source information.
- Wikipedia page ID.
- Revision ID and timestamp.
- Language and dialect metadata.
- License information.
- Collection timestamp.

Each article receives a deterministic `record_id` generated using SHA-256 based on its Wikipedia page ID.

The collected records are stored in JSONL format.

**Bronze storage structure:**

```text
/data/bronze/
    wikipedia/
        ingestion_date=YYYY-MM-DD/
            scraped_text_YYYYMMDDTHHMMSSZ.jsonl
```

**Output format:** JSONL

**Important note:** Wikipedia is an initial data source. Its content is not necessarily conversational Egyptian Arabic, so dialect validation and additional colloquial data sources remain future improvements.

### M2 — Distributed Text Processing (Completed)

**Objective:** Clean and transform raw text into suitable segments for speech generation.

Apache Spark is used to process the Bronze data and produce the Silver layer.

The processing workflow includes:

1. Reading raw JSONL data from HDFS.
2. Cleaning and normalizing text.
3. Splitting article content into sentences.
4. Grouping sentences into manageable text segments.
5. Generating deterministic segment IDs.
6. Validating segment lengths and assigning processing statuses.
7. Writing the processed output as Parquet files.

**Segmentation configuration:**

| Parameter | Value |
|---|---:|
| Minimum segment length | 50 characters |
| Target segment length | 300 characters |
| Maximum segment length | 500 characters |

Long sentences are retained rather than truncated and flagged for review when they exceed the configured maximum.

**Initial processing results:**

| Metric | Result |
|---|---:|
| Total segments | 197 |
| Ready segments | 168 |
| Oversized segments for review | 19 |
| Short segments for review | 10 |

**Silver storage:**

```text
/data/silver/
    segments/
        part-*.parquet
```

**Output format:** Parquet

### M3 — Text-to-Speech Generation (Completed)

**Objective:** Convert processed Egyptian Arabic text into speech.

After evaluating available models for local execution, we selected:

**Model:** `mohammedaly22/VoiceTut-TTS`

This model is fine-tuned for Egyptian Arabic speech generation and supports multiple built-in voices.

The model was tested locally and successfully integrated into a GPU-enabled Docker container.

**Generation workflow:**

1. Read ready segments from the Silver layer.
2. Load the TTS model.
3. Generate WAV audio files.
4. Capture generation metadata.
5. Upload generated audio and metadata to HDFS.

The initial batch-generation implementation processes 20 ready segments per run.

**Generated audio format:**

- Format: WAV
- Sample rate: 24 kHz
- Channels: Mono

**Gold storage:**

```text
/data/gold/
    generated_audio/
        generation_date=YYYY-MM-DD/
            <segment_id>.wav

    metadata/
        tts_generation/
            generation_date=YYYY-MM-DD/
                generation_<run_id>.parquet
```

The generation metadata includes:

- Record and segment IDs.
- Original segment text.
- Language and dialect.
- Selected speaker.
- Model identifier.
- Audio HDFS path.
- Generation status.
- Generation duration.
- Audio duration.
- Sample rate.
- Generation timestamp.
- Error information.

### M4 — Audio Quality Assessment (Completed)

**Objective:** Evaluate generated audio by comparing its ASR transcription with the original input text.

We integrated an Egyptian Arabic Whisper model:

`Marwan101/whisper-large-v3-turbo-egyptian-arabic-ct2-int8`

The model runs locally inside the GPU-enabled Docker container using faster-whisper.

**Assessment workflow:**

1. Read generated audio metadata from HDFS.
2. Download audio files for evaluation.
3. Transcribe each audio file using Whisper.
4. Normalize the reference and recognized Arabic text.
5. Calculate WER and CER.
6. Extract technical audio metrics.
7. Store the assessment results in HDFS.

**Evaluation metrics:**

| Metric | Description |
|---|---|
| WER | Word Error Rate |
| CER | Character Error Rate |
| Clipping Ratio | Percentage of samples affected by clipping |
| RMS | Root Mean Square amplitude |
| Peak Amplitude | Maximum absolute audio amplitude |
| Silence Ratio | Proportion of audio identified as silent |
| Audio Duration | Duration of the generated audio |

Arabic text normalization includes:

- Unicode normalization.
- Removing diacritics and Arabic tatweel.
- Normalizing Alef variations.
- Normalizing Alef Maqsura.
- Converting Arabic and Persian digits to Western digits.
- Removing punctuation and redundant whitespace.

**Initial ASR experiment:**

| Metric | Raw | Normalized |
|---|---:|---:|
| WER | 0.6282 | 0.5185 |
| CER | 0.2343 | 0.1933 |

These results represent an initial experiment, not a final model benchmark.

**Quality assessment storage:**

```text
/data/gold/
    quality/
        assessment_date=YYYY-MM-DD/
            audio_quality_<run_id>.parquet
```

### M5 — Audio Quality Classification (Completed)

**Objective:** Categorize generated audio files based on their assessment results.

We implemented a classification process using normalized WER and clipping ratio.

The initial project-specific classification thresholds are:

| Category | Normalized WER | Clipping Ratio |
|---|---:|---:|
| Very Good | ≤ 0.20 | ≤ 0.001 |
| Good | ≤ 0.40 | ≤ 0.01 |
| Bad | Above the applicable thresholds or failed assessment | — |

Audio files that have missing assessment metrics or failed assessments are also assigned to the Bad category.

The classification process:

1. Reads assessment Parquet files from HDFS.
2. Determines the quality category for each audio file.
3. Copies audio files into their corresponding quality directories.
4. Generates a classification manifest.
5. Preserves the original generated audio files.

**Final classified audio structure:**

```text
/data/gold/
    classified_audio/
        very_good/
            assessment_date=YYYY-MM-DD/

        good/
            assessment_date=YYYY-MM-DD/

        bad/
            assessment_date=YYYY-MM-DD/

        metadata/
            classification_date=YYYY-MM-DD/
                classification_<run_id>.parquet
```

The original generated audio remains available under `generated_audio`.

**Note:** These thresholds are initial engineering choices and will be recalibrated after additional experiments and manual audio review. WER and CER measure transcription similarity; they do not fully capture naturalness, pronunciation, or listening quality.

---

## 5. Airflow Integration (In Progress)

**Objective:** Automate and orchestrate the pipeline stages using Apache Airflow.

Airflow 3.4.1 has been integrated into the Docker Compose environment.

The following components are running:

- Airflow API Server.
- Airflow Scheduler.
- Airflow DAG Processor.
- PostgreSQL metadata database.

We configured Airflow to use LocalExecutor.

### Docker Integration

Instead of installing Spark, TTS, and ASR dependencies directly inside Airflow, the scheduler uses the Docker SDK to execute commands inside the existing project containers.

This approach allows each workload to run in its appropriate environment:

| Workload | Container |
|---|---|
| Python ingestion | `egyptian-tts-python` |
| Spark processing | Spark container |
| TTS generation | `egyptian-tts-generator` |
| ASR assessment | `egyptian-tts-generator` |
| Quality classification | `egyptian-tts-generator` |

The Airflow scheduler has access to the Docker socket to communicate with the Docker daemon.

### Completed Airflow Work

- Airflow services successfully deployed.
- Airflow UI accessible through port `8082`.
- Smoke-test DAG executed successfully.
- Custom Airflow Docker image created with the Docker SDK.
- Docker socket integration configured.
- Successful execution of a test command inside an existing Python container.

### Remaining Airflow Work

- Implement the actual end-to-end pipeline DAG.
- Define task dependencies.
- Configure retries and failure handling.
- Add execution monitoring and logging.
- Test scheduled pipeline execution.
- Improve idempotency and recovery from failed tasks.

**Current status:** Airflow infrastructure and Docker execution have been tested. Full pipeline orchestration has not yet been completed.

---

## 6. Docker Infrastructure

The project uses Docker Compose to manage its services.

Current infrastructure includes:

- Hadoop NameNode and DataNode.
- Spark Master and Spark Worker.
- GPU-enabled TTS/ASR container.
- Python ingestion container.
- Airflow services and PostgreSQL.

The infrastructure is designed to keep data engineering workloads separated from model inference workloads.

---

## 7. Repository Structure

The main project structure is organized as follows:

```text
egyptian-arabic-tts-pipeline/
│
├── airflow/
│   ├── dags/
│   │   ├── pipeline_smoke_test.py
│   │   └── docker_container_test.py
│   └── Dockerfile
│
├── asr/
│   └── scripts/
│       ├── arabic_normalization.py
│       ├── test_asr.py
│       ├── assess_audio_quality.py
│       └── classify_audio_quality.py
│
├── data/
│   └── (Local data - excluded from Git)
│
├── docker/
│   └── python/
│       └── Dockerfile
│
├── scraper/
│   └── main.py
│
├── spark/
│   └── jobs/
│       └── build_segments.py
│
├── tts/
│   ├── scripts/
│   │   ├── benchmark_voice_generation.py
│   │   ├── generate_silver_audio.py
│   │   ├── test_hdfs_connection.py
│   │   └── test_voice_generation.py
│   ├── Dockerfile
│   └── requirements.txt
│
├── docker-compose.yml
├── .gitignore
└── README.md
```

Additional scripts and configuration files may be added as the project evolves.

---

## 8. Current Project Status

| Milestone | Description | Status |
|---|---|---|
| M1 | Data ingestion and Bronze storage | Completed |
| M2 | Spark processing and Silver storage | Completed |
| M3 | Egyptian Arabic TTS generation | Completed |
| M4 | ASR and audio quality assessment | Completed |
| M5 | Audio quality classification | Completed |
| M6 | Airflow infrastructure integration | Completed |
| M7 | End-to-end Airflow orchestration | In Progress |
| M8 | Add a second HDFS DataNode | Planned |
| M9 | Add a second Spark Worker | Planned |

The project has reached a working end-to-end MVP for the core data processing and speech generation workflow. The next major objective is automating the workflow with Airflow.

---

## 9. Future Improvements

The following improvements are planned:

### Data Engineering
- Add more Egyptian Arabic text sources.
- Improve dialect detection and validation.
- Implement incremental ingestion.
- Improve data validation and lineage.
- Make pipeline stages idempotent.
- Improve failure recovery and logging.

### Distributed Infrastructure
- Add a second HDFS DataNode.
- Add another Spark Worker.
- Experiment with larger datasets.
- Evaluate distributed processing performance.

### TTS and ASR
- Experiment with different voices and TTS parameters.
- Expand the generated speech dataset.
- Perform manual audio quality evaluation.
- Recalibrate WER and CER thresholds.
- Improve audio quality evaluation beyond transcription accuracy.
- Explore fine-tuning a voice model using the collected dataset.

### Orchestration and Monitoring
- Complete Airflow DAG implementation.
- Configure scheduled execution.
- Implement retries and task-level failure handling.
- Monitor execution duration and pipeline performance.

---

## 10. Running the Project

The project uses Docker Compose to manage its services.

Start the infrastructure:

```bash
docker compose up -d
```

Check running services:

```bash
docker compose ps
```

Access the main interfaces:

| Service | Address |
|---|---|
| Airflow UI | http://localhost:8082 |
| Hadoop NameNode UI | http://localhost:9870 |
| Spark Master UI | http://localhost:8080 |

The Airflow login credentials are generated during the initial setup and should be retrieved from the local Airflow configuration/logs.

Individual pipeline scripts can be executed inside their respective containers. The complete scheduled workflow will be documented after the Airflow orchestration DAG is implemented.

---

## 11. Important Notes

- This project is currently a development-stage MVP, not a production deployment.
- The initial dataset is collected from Egyptian Arabic Wikipedia, but the source may contain formal Arabic rather than conversational Egyptian Arabic.
- Quality classification thresholds are experimental and subject to recalibration.
- Generated audio and datasets are stored in HDFS and are excluded from the Git repository.
- Local environment files, credentials, and Airflow logs should never be committed to GitHub.

---

## 12. License and Attribution

The project source code and its individual dependencies are subject to their respective licenses.

The initial text source is Egyptian Arabic Wikipedia. Its content is distributed under the applicable Creative Commons Attribution-ShareAlike 4.0 license. Source URLs and revision metadata are retained as part of the ingestion records.

The TTS and ASR models are third-party models. Refer to their respective model cards and licenses before redistributing generated datasets or model outputs.

---

**Project:** Egyptian Arabic TTS Data Pipeline  
**Focus:** Data Engineering | Big Data | Distributed Processing | AI/ML Integration | Workflow Orchestration
