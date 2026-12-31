.PHONY: test lint demo repro-esci repro-esci-catalog charts verify

test:
	uv run pytest -q

lint:
	uv run ruff check api core offline scripts

demo:
	docker compose up --build --wait

repro-esci:
	uv run python scripts/repro_esci.py

repro-esci-catalog:
	uv run python scripts/repro_esci.py --catalog

charts:
	.venv-ml/Scripts/python.exe scripts/make_charts.py

verify: lint test
	@echo "Verified: lint + CPU test suite passed."
