.PHONY: install dev test lint format clean bench

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check alignecho tests

format:
	ruff format alignecho tests examples

bench:
	alignecho bench --manifest examples/toy_manifest.tsv --output-dir bench_out

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache runs bench_out
	find . -type d -name __pycache__ -exec rm -rf {} +
