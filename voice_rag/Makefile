.PHONY: install up down index eval clean

install:
	pip install -e .
	python -m spacy download en_core_web_sm

up:
	docker compose up -d

down:
	docker compose down

index:
	python -m scripts.index_docs ./docs

eval:
	python -m scripts.eval_golden data/golden_set.sample.jsonl

clean:
	rm -rf qdrant_storage eval/turns.jsonl
