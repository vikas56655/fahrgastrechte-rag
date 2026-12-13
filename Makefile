PY ?= python

.PHONY: install test lint data index ask eval app offline-demo

install:
	$(PY) -m pip install -e '.[dev,app]'

test:
	$(PY) -m pytest -q

lint:
	ruff check . && ruff format --check .

data:
	$(PY) -m fahrgast.cli download

index:
	$(PY) -m fahrgast.cli ingest

eval:
	$(PY) -m fahrgast.cli eval

app:
	streamlit run app/app.py

## Runs on the bundled test fixtures with no API key (quality is NOT representative)
offline-demo:
	$(PY) -m fahrgast.cli --offline --index data/index-offline ingest --raw tests/fixtures
	$(PY) -m fahrgast.cli --offline --index data/index-offline ask "Mein Zug war 80 Minuten zu spät. Wie viel Entschädigung bekomme ich?"
