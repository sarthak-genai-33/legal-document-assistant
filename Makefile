.PHONY: install run test eval lint

install:
	pip install -r requirements-dev.txt

run:
	uvicorn app:app --reload

test:
	pytest

eval:
	python -m evaluation.legal_eval

lint:
	ruff check .
