PYTHON := venv/bin/python

.PHONY: test hooks key

test:
	@PYTHONPATH=. $(PYTHON) -m pytest

hooks:
	git config core.hooksPath .githooks

key:
	PYTHONPATH=. $(PYTHON) eval/benchmark_key.py --pdfs
	PYTHONPATH=. $(PYTHON) eval/benchmark_key.py --spare --pdfs
