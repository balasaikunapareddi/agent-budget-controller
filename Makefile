.PHONY: install test demo demo-live benchmark

install:
	python3 -m venv .venv || true
	.venv/bin/pip install -e ".[dev]"

test:
	.venv/bin/python -m pytest -q

demo:
	.venv/bin/python -m agent_budget_controller.demo

demo-live:
	.venv/bin/python -m agent_budget_controller.demo --live

benchmark:
	.venv/bin/python -m agent_budget_controller.cli benchmark --out benchmark.json
	.venv/bin/python -m agent_budget_controller.cli report benchmark.json
