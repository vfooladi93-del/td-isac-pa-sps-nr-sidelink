.PHONY: smoke quick main all verify test

test:
	PYTHONPATH=. python3 tests/run_tests.py

smoke:
	bash scripts/run_all.sh smoke

quick:
	bash scripts/run_all.sh quick

main:
	bash scripts/run_all.sh main

all:
	bash scripts/run_all.sh all

verify:
	PYTHONPATH=. python3 analysis/verify_numbers.py --data-dir data/results
