# LipCommand

LipCommand recognizes a small vocabulary of silent commands from short video clips. It extracts normalized lip landmarks with MediaPipe, trains a classifier from recorded examples, stores commands and samples in SQLite, and exposes management, training, and recognition endpoints through FastAPI. A small browser interface is served at `/`.

This repository contains the Project 05 learner submission. The implementation and test suite are under `starter/`; `SUBMISSION.md` records the evaluation and exercise report.

## Requirements and setup

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/)
- A camera/video clips of a visible speaker for collecting command samples

On macOS or Linux, run the setup script from this directory. It creates the environment, downloads the pinned face-landmarker asset, verifies it, and checks the configuration:

```bash
./setup_env.sh
```

On Windows, use `setup_env.ps1`. The same steps can be run manually with `uv sync --frozen` followed by `uv run python prefetch.py`.

## Start the service

From the repository root:

```bash
cd starter
uv run uvicorn lipcmd.api.app:create_app --factory --reload
```

Open <http://127.0.0.1:8000/> for the browser UI and <http://127.0.0.1:8000/docs> for the API reference. The service needs the downloaded landmark model at startup. By default, its SQLite database is at `data/lipcmd.sqlite3`, trained models are stored in `data/models/`, and recognition logs are written to `logs/recognitions.jsonl`; these locations and recognition settings are in the root `config.toml`.

The API supports command CRUD under `/commands`, sample operations under `/commands/{command_id}/samples`, model training under `/model`, and clip recognition under `/recognize`. See the generated API documentation for request and response schemas.

## Tests and evaluation

Run the test suite from the `starter/` directory:

```bash
cd starter
uv run python -m pytest tests
```

To evaluate the recorded sample set:

```bash
uv run python evaluate.py
```

To capture a clip for evaluation or sample collection, use `uv run python record.py --help` from `starter/`. The repository intentionally does not include the full set of recorded training videos; recognition accuracy depends on the examples collected for each command.

## How it works

1. Video frames are checked for a face and lip landmarks are extracted.
2. Lip points are normalized relative to face scale and resampled to a fixed number of frames.
3. A classifier is trained from labeled command samples; the database tracks commands, samples, and model versions.
4. At recognition time, the latest trained model predicts a command, subject to the configured confidence threshold.

`SUBMISSION.md` describes the recorded evaluation and remaining manual evidence items. Results from the included sample recordings should not be interpreted as a general accuracy guarantee.
