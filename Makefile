.PHONY: setup lint format typecheck test download-data train api app clean

PYTHON ?= .venv/Scripts/python.exe

setup:
	uv pip install --python $(PYTHON) -e ".[dev]"

lint:
	$(PYTHON) -m ruff check src tests app.py

format:
	$(PYTHON) -m ruff format src tests app.py

typecheck:
	$(PYTHON) -m mypy src

test:
	$(PYTHON) -m pytest --cov=attrition_predictor --cov-report=term-missing

download-data:
	$(PYTHON) -m attrition_predictor.cli download-data

train:
	$(PYTHON) -m attrition_predictor.cli train

api:
	$(PYTHON) -m uvicorn attrition_predictor.api.main:app --reload --port 8000

app:
	$(PYTHON) -m streamlit run app.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
