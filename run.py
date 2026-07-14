import argparse
import io
import json
import logging
import sys
import time
import numpy as np
import pandas as pd
import yaml
def setup_logger(log_file):
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
def write_metrics(output_path, metrics_dict):
    with open(output_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
def load_config(config_path, logger):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file is not a valid YAML mapping")

    required_fields = ["seed", "window", "version"]
    missing = [field for field in required_fields if field not in config]
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    if not isinstance(config["seed"], int) or isinstance(config["seed"], bool):
        raise ValueError(f"Config field 'seed' must be an integer, got {type(config['seed']).__name__}")

    if not isinstance(config["window"], int) or isinstance(config["window"], bool) or config["window"] <= 0:
        raise ValueError(f"Config field 'window' must be a positive integer, got {config['window']!r}")

    if not isinstance(config["version"], str) or not config["version"].strip():
        raise ValueError("Config field 'version' must be a non-empty string")

    logger.info(
        f"Config loaded + validated -> seed={config['seed']}, "
        f"window={config['window']}, version={config['version']}"
    )
    return config
def load_dataset(input_path, logger):
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except FileNotFoundError:
        raise ValueError(f"Input file not found: {input_path}")

    if not lines:
        raise ValueError("Input CSV file is empty")

    cleaned_lines = [line.strip().strip('"') for line in lines]
    cleaned_text = "\n".join(cleaned_lines)

    try:
        df = pd.read_csv(io.StringIO(cleaned_text))
    except pd.errors.EmptyDataError:
        raise ValueError("Input CSV file is empty")
    except pd.errors.ParserError:
        raise ValueError("Input CSV file is not in a valid CSV format")

    if df.empty:
        raise ValueError("Input CSV file has no rows")

    if "close" not in df.columns:
        raise ValueError("Required column 'close' not found in dataset")

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    invalid_count = int(df["close"].isna().sum())

    if invalid_count == len(df):
        raise ValueError("Column 'close' contains no valid numeric values")

    if invalid_count > 0:
        logger.info(f"Dropping {invalid_count} rows with non-numeric 'close' values")
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    logger.info(f"Rows loaded: {len(df)}")
    logger.info(
        f"Close price range: min={df['close'].min():.2f}, max={df['close'].max():.2f}, "
        f"mean={df['close'].mean():.2f}"
    )
    return df
def run():
    parser = argparse.ArgumentParser(description="MLOps batch signal job")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    logger = setup_logger(args.log_file)
    start_time = time.time()
    logger.info("Job started")

    version_for_error = "unknown"

    try:
        config = load_config(args.config, logger)
        version_for_error = config.get("version", "unknown")

        seed = config["seed"]
        window = config["window"]
        version = config["version"]

        np.random.seed(seed)
        logger.info(f"Random seed set to {seed}")

        load_start = time.time()
        df = load_dataset(args.input, logger)
        logger.info(f"Dataset load completed in {int((time.time() - load_start) * 1000)}ms")

        if window >= len(df):
            raise ValueError(
                f"Window ({window}) must be smaller than dataset size ({len(df)})"
            )

        compute_start = time.time()
        logger.info(f"Computing rolling mean on 'close' with window={window}")
        df["rolling_mean"] = df["close"].rolling(window=window).mean()

        logger.info("Generating binary signal (1 if close > rolling_mean, else 0)")
        valid_rows = df.dropna(subset=["rolling_mean"]).copy()
        valid_rows["signal"] = (valid_rows["close"] > valid_rows["rolling_mean"]).astype(int)
        logger.info(f"Signal computation completed in {int((time.time() - compute_start) * 1000)}ms")

        rows_processed = len(valid_rows)
        if rows_processed == 0:
            raise ValueError(
                f"No valid rows after applying rolling window of {window}; "
                f"dataset may be too small"
            )

        signal_rate = float(valid_rows["signal"].mean())

        end_time = time.time()
        latency_ms = int((end_time - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        logger.info(
            f"Metrics summary -> rows_processed={rows_processed}, "
            f"signal_rate={metrics['value']}, latency_ms={latency_ms}"
        )

        write_metrics(args.output, metrics)
        logger.info("Job ended with status: success")
        print(json.dumps(metrics, indent=2))

    except Exception as e:
        logger.exception(f"Job failed due to error: {e}")
        error_metrics = {
            "version": version_for_error,
            "status": "error",
            "error_message": str(e),
        }
        write_metrics(args.output, error_metrics)
        logger.info("Job ended with status: error")
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    run()