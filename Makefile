.PHONY: help install lint corpus ingest doctor search eval gold test serve clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## install pinned dependencies + the insight-rag command (editable)
	pip install -r requirements.txt
	pip install -e .

lint:  ## ruff check
	ruff check src tests scripts

corpus:  ## download 10-K filings from SEC EDGAR (set INSIGHT_RAG_CORPUS__USER_AGENT first)
	python scripts/fetch_corpus.py

ingest:  ## build the vector index from the downloaded filings
	insight-rag ingest

doctor:  ## environment / corpus / index health check
	insight-rag doctor

search:  ## example retrieval query (no API key needed)
	insight-rag search "How does Apple describe single-source component risk?" -k 5

eval:  ## run the eval harness with the dense/MMR ablation (no API key needed)
	insight-rag eval --compare

gold:  ## regenerate evals/gold_set.json from the authored specs
	python scripts/build_gold_set.py

test:  ## run the unit suite
	pytest

serve:  ## run the FastAPI service on :8000
	insight-rag serve

clean:  ## delete the built index only; corpus and gold set are kept
	rm -rf .cache/
