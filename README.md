# Rolling Mean Signal Pipeline

A batch processing job that reads OHLCV price data, computes a rolling mean on the closing price and generates a binary trading signal from it. The project was built as a technical assessment for an MLOps/ML Engineering internship and focuses on three things the assessment explicitly asked for: reproducible runs, clear observability through logs and metrics and a deployment setup that works the same locally and inside Docker.

## Table of Contents

- [Overview](#overview)
- [How the Pipeline Works](#how-the-pipeline-works)
- [Handling the Dataset](#handling-the-dataset)
- [Validation and Error Handling](#validation-and-error-handling)
- [Logging](#logging)
- [Project Structure](#project-structure)
- [Running Locally](#running-locally)
- [Running with Docker](#running-with-docker)
- [Output Format](#output-format)
- [Reproducibility](#reproducibility)
- [Config Reference](#config-reference)
- [Design Decisions](#design-decisions)

## Overview

The job takes a CSV of minute-level OHLCV data and a YAML config, then does the following in order: loads and validates the config, loads and validates the dataset, computes a rolling mean over the closing price, generates a signal of 1 or 0 depending on whether the close is above or below that rolling mean and writes the result out as a structured `metrics.json` alongside a detailed `run.log`. The same script runs identically whether it's invoked directly with Python or through Docker.

## How the Pipeline Works

1. `config.yaml` is loaded and checked for the required fields `seed`, `window` and `version`, along with their types.
2. `data.csv` is loaded and checked for a readable, non-empty file with a `close` column.
3. A rolling mean is computed on `close` using the `window` size from the config.
4. A binary signal is generated per row: `1` if `close` is greater than the rolling mean, otherwise `0`.
5. `metrics.json` and `run.log` are written out, whether the run succeeds or fails.

## Handling the Dataset

The provided `data.csv` has a quirk worth calling out directly rather than hiding it: each row in the file is wrapped in an extra pair of double quotes, so a plain `pandas.read_csv()` call reads the entire line as one column instead of seven. The loader strips that outer quote layer from every line before handing the text to pandas, which is why `load_dataset` reads the file manually first instead of passing the path straight to pandas.

Beyond that, the `close` column is coerced to numeric explicitly. If a row has a non-numeric value in `close`, it gets dropped and logged rather than allowed to silently break the rolling mean calculation further down the pipeline.

The first `window - 1` rows of any run do not have enough prior data points to compute a rolling mean, so they are left as `NaN` and excluded from the signal calculation rather than being filled or backfilled. Filling them would mean guessing at a value the data doesn't actually support, and backfilling would leak future information into the past. Because of this, `rows_processed` in the output will equal `total_rows - (window - 1)`.

## Validation and Error Handling

The pipeline is expected to fail cleanly rather than crash, so the following are all checked explicitly before any computation happens:

- The input file exists and is readable.
- The input file is not empty.
- The CSV parses correctly.
- The dataset contains a `close` column.
- The `close` column has at least one valid numeric value.
- The config file is valid YAML and a mapping, not a list or a scalar.
- The config contains `seed`, `window` and `version`.
- `seed` is an integer.
- `window` is a positive integer and is smaller than the dataset itself.
- `version` is a non-empty string.

Every one of these was tested manually by feeding the script a missing file, a malformed CSV, an empty file, a CSV missing the `close` column and an incomplete config, then confirming that each case produced a proper `status: error` entry in `metrics.json` with a readable `error_message`, rather than an unhandled traceback on stdout.

## Logging

`run.log` is written for every run, success or failure, and is also mirrored to the console at the same time. Each entry is timestamped and covers:

- The job start time.
- Confirmation that the config was loaded and validated, including the actual `seed`, `window` and `version` values read.
- The random seed being set.
- The number of rows loaded from the dataset, plus the close price range, after cleaning.
- How long the dataset load stage took.
- The rolling mean and signal generation steps as they happen.
- How long the signal computation stage took.
- A final metrics summary line with `rows_processed`, `signal_rate` and `latency_ms`.
- The job end status.
- On failure, the full exception and traceback, logged before the script exits.

## Project Structure

```
mlops-task/
├── run.py              main pipeline script
├── config.yaml          seed, window, version
├── data.csv             input OHLCV dataset, 10000 rows
├── requirements.txt      Python dependencies
├── Dockerfile            container build definition
├── metrics.json          sample output from a successful run
├── run.log               sample log from a successful run
└── README.md
```

## Running Locally

**1. Set up a virtual environment and install dependencies**

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `venv\Scripts\Activate.ps1` instead.

**2. Run the pipeline**

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

All four arguments are required and accept any file path, nothing is hardcoded inside the script. `--input` and `--config` must point to files that already exist, while `--output` and `--log-file` are the paths the script writes to.

**3. Check the output**

`metrics.json` holds the structured result, `run.log` holds a full timestamped record of the run and the final metrics are also printed to the console.

## Running with Docker

Docker Desktop must be running in the background before these commands will work. The `docker` CLI is just a client, it talks to the Docker engine that Docker Desktop starts, so if the engine isn't running the build and run commands will fail with a connection error rather than a build error.

The image is self-contained. It already includes `data.csv` and `config.yaml`, so no arguments or volume mounts are needed to run it.

**1. Build the image**

```bash
docker build -t mlops-task .
```

**2. Run it**

```bash
docker run --rm mlops-task
```

This executes the full pipeline inside the container using the built-in dataset and config, writes `metrics.json` and `run.log` inside the container's filesystem, prints the final metrics JSON to stdout and exits with code `0` on success or a non-zero code on failure. Because the container is removed after each run (`--rm`), the `metrics.json` and `run.log` written inside it are not persisted back to the host filesystem unless a volume is mounted, the sample copies committed to this repo are from a local run for that reason.

## Output Format

**On success**

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 23,
  "seed": 42,
  "status": "success"
}
```

`rows_processed` is the number of rows with a valid rolling mean that made it into the signal calculation. `value` is the signal rate, meaning the fraction of processed rows where `close` was above the rolling mean. `latency_ms` is the total wall-clock runtime of the job in milliseconds.

**On failure**

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

`metrics.json` is written in both cases, so a failed run never leaves this file missing or empty. The script also exits with a non-zero status code on failure, which means the exit code alone is enough to detect success or error programmatically without even opening the file.

## Reproducibility

`config.yaml` sets the random seed through `numpy.random.seed(seed)` at the start of the job. Beyond that, every computation in the pipeline, the rolling mean and the signal comparison, is deterministic pandas arithmetic with no random component involved, so repeated runs on the same input and config always produce the same `signal_rate`. This was verified directly by running the pipeline several times locally and inside Docker, and confirming the `signal_rate` in `metrics.json` stayed identical across every run, with only `latency_ms` varying slightly since it measures actual runtime rather than a result value.

## Config Reference

```yaml
seed: 42
window: 5
version: "v1"
```

`seed` sets the random seed for reproducibility. `window` sets the rolling window size in rows used for the mean. `version` is a version label that gets echoed back in `metrics.json`.

## Design Decisions

A few choices are worth explaining rather than leaving implicit:

The dataset is read line by line and cleaned before being handed to pandas, instead of relying on pandas' own quoting parameters, because the quoting issue here is inconsistent enough with standard CSV conventions that a manual pass is more predictable than trying to configure the parser around it.

Rows with an invalid `window` are rejected before any computation starts rather than allowed to silently produce zero processed rows. A `window` equal to or larger than the dataset would technically run without crashing but would produce a meaningless result, so it is treated as a configuration error.

The seed is set even though the current rolling mean and signal logic has no random component in it. It is included because the assessment specifically asks for a seeded run and because a batch job like this is a natural place to later add something that does use randomness, a bootstrapped confidence interval or a sampled backtest, for example, and it is easier to seed from the start than to retrofit it later.

Logging is written to both a file and stdout at the same time, so the same log content is visible in the terminal during local runs and captured to disk for later inspection, without needing two separate code paths.