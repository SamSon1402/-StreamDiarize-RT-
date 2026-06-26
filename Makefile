.PHONY: install dev test stream eval bench clean

install:
	pip install -e .

dev:
	pip install -e ".[dev,neural]"

test:
	pytest -q

stream:
	streamdiarize stream --config configs/clinic.yaml

eval:
	streamdiarize eval --config configs/deposition.yaml

bench:
	streamdiarize bench

clean:
	rm -rf .pytest_cache **/__pycache__
