# NFL Clip Analyzer: common tasks. Run `make help`.
PYTHON ?= python3.11
VENV   ?= .venv
BIN    := $(VENV)/bin

.PHONY: help setup setup-ml test lint synthetic demo helmet models lock clean

help:
	@echo "make setup      Create .venv (Python 3.11) and install pinned dependencies"
	@echo "make setup-ml   Also install detection/tracking extras (Milestone 2+, downloads PyTorch)"
	@echo "make test       Run the test suite"
	@echo "make lint       Run ruff"
	@echo "make synthetic  Generate synthetic test clips in tests/data/synthetic"
	@echo "make demo CLIP=path/to/clip.mp4   Analyse one clip into out/"
	@echo "make models     Download nflverse data (~240 MB) and fit/evaluate the Milestone 7 public-data models"
	@echo "make helmet     Download the NFL helmet dataset and fine-tune the helmet detector (needs ROBOFLOW_API_KEY)"

setup:
	@command -v ffmpeg >/dev/null || { echo "ffmpeg is required: brew install ffmpeg (macOS) or apt install ffmpeg"; exit 1; }
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt -r requirements-dev.txt
	$(BIN)/pip install --no-deps -e .

models:
	$(BIN)/pip install -e ".[models]"
	$(BIN)/python -m nflclip.pubmodels fetch
	$(BIN)/python -m nflclip.pubmodels train

setup-ml: setup
	$(BIN)/pip install -e ".[ml]"

test:
	$(BIN)/python -m pytest -q

lint:
	$(BIN)/ruff check nflclip tests scripts

synthetic:
	$(BIN)/python scripts/make_synthetic_clips.py --out tests/data/synthetic

demo:
	@test -n "$(CLIP)" || { echo "usage: make demo CLIP=path/to/clip.mp4"; exit 1; }
	mkdir -p out
	$(BIN)/python -m nflclip analyze "$(CLIP)" -o "out/$$(basename "$(CLIP)" | sed 's/\.[^.]*$$//')_annotated.mp4" -v

helmet:
	$(BIN)/python scripts/train_helmet_detector.py all --install-to weights/yolo26n-helmet.pt

lock:
	$(BIN)/pip freeze --exclude-editable > requirements.lock.txt
	@echo "Wrote requirements.lock.txt (full environment snapshot)"

clean:
	rm -rf .cache out .pytest_cache .ruff_cache
