PYTHON := venv/bin/python

.PHONY: test hooks key key-preview

test:
	@PYTHONPATH=. $(PYTHON) -m pytest

hooks:
	git config core.hooksPath .githooks

key:
	PYTHONPATH=. $(PYTHON) scripts/update_key.py

key-preview:
	PYTHONPATH=. $(PYTHON) scripts/update_key.py --preview
