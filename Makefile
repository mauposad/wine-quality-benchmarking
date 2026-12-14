.PHONY: all data run report test lint clean

# Long runs go in a memory-capped cgroup when systemd is available (Linux / WSL), so a
# runaway job is killed on its own instead of exhausting the machine. Override with
# `make run MEM_MAX=6G`, and cap threads with WINEBENCH_JOBS (default 4).
MEM_MAX ?= 4G
CAP := $(shell systemd-run --user --scope --quiet true >/dev/null 2>&1 && \
         echo systemd-run --user --scope --quiet -p MemoryMax=$(MEM_MAX) -p MemorySwapMax=0)

all:          ## download data, run every experiment, render docs/index.html
	$(CAP) uv run winebench all

data:         ## download + checksum the UCI CSVs
	uv run winebench data

run:          ## experiments only -> results/results.json
	$(CAP) uv run winebench run

report:       ## re-render docs/index.html from results/results.json (seconds)
	uv run winebench report

test:
	uv run pytest -q

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
