PYTHON ?= python3
MODE ?= both

.PHONY: ingest extract retrieve generate verify report run-all clean-worktrees

ingest:
	$(PYTHON) -m src.pipeline.ingest

extract:
	$(PYTHON) -m src.pipeline.extract

retrieve:
	$(PYTHON) -m src.pipeline.retrieve --mode $(MODE)

generate:
	$(PYTHON) -m src.pipeline.generate --mode $(MODE)

verify:
	$(PYTHON) -m src.pipeline.verify --mode $(MODE)

report:
	$(PYTHON) report.py

run-all: ingest extract retrieve generate verify report

clean-worktrees:
	rm -rf .worktrees/*
