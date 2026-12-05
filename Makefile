.PHONY: run test benchmark docker-build docker-run clean

PYTHONPATH := src

run:
	PYTHONPATH=$(PYTHONPATH) python3 -m illiquid_val.pipeline

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -v

benchmark:
	PYTHONPATH=$(PYTHONPATH) python3 -m illiquid_val.pipeline --n-train 3000 --n-cal 1000 --n-test 2000 --seed 42

docker-build:
	docker build -t yubi-illiquid-val .

docker-run: docker-build
	docker run --rm yubi-illiquid-val

clean:
	rm -rf artifacts/ __pycache__ src/**/__pycache__ tests/**/__pycache__ .pytest_cache
