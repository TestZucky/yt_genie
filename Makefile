# Convenience commands for the YouTube Shorts Generator.
# Run `make` or `make help` to see this list.

PYTHON_BIN ?= python3
VENV       := venv
PY         := $(VENV)/bin/python
PIP        := $(VENV)/bin/pip
STAMP      := $(VENV)/.installed

SCREEN     ?= input/screen.mp4
CAMERA     ?= input/camera.mp4
AUDIO      ?= input/audio.wav
PORT       ?= 8420

.DEFAULT_GOAL := help
.PHONY: help install env dev ui run clean distclean

help: ## Show this help
	@echo "YouTube Shorts Generator"
	@echo ""
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  make %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# Real file targets (not .PHONY) so make's own mtime tracking skips them when
# nothing changed — this is what stops `pip install` from re-running (and
# printing pip's cache-warning noise) on every single `make dev`.
$(PY):
	$(PYTHON_BIN) -m venv $(VENV)

$(STAMP): requirements.txt $(PY)
	@$(PIP) install -q --upgrade pip
	@$(PIP) install -q -r requirements.txt
	@touch $(STAMP)

install: $(STAMP) ## Create the virtualenv and install/update dependencies (only runs pip when requirements.txt changes)

env: ## Copy .env.example to .env if .env doesn't exist yet
	@test -f .env || cp .env.example .env
	@test -f .env && echo ".env ready — add your OPENAI_API_KEY (or ANTHROPIC_API_KEY) if you haven't."

dev: install env ## Standard way to run the project — launches the web UI (override port: make dev PORT=8080)
	$(PY) -m src.main --ui --port $(PORT)

ui: dev ## Alias for `make dev`

run: install env ## Run the CLI pipeline instead of the UI (override: make run SCREEN=... CAMERA=... AUDIO=... NUM_SHORTS=...)
	$(PY) -m src.main --screen $(SCREEN) --camera $(CAMERA) $(if $(AUDIO),--audio $(AUDIO)) $(if $(NUM_SHORTS),--num-shorts $(NUM_SHORTS))

clean: ## Remove generated temp/output files (keeps venv and input/)
	rm -rf temp/* output/*.mp4 output/clips.json
	@mkdir -p temp output && touch temp/.gitkeep output/.gitkeep
	find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete

distclean: clean ## clean, plus remove the virtualenv entirely
	rm -rf $(VENV)
