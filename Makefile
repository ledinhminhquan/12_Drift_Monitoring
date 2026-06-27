.PHONY: help install install-all test lint compile data baseline train build-reference evaluate tune demo serve dashboard report slides autopilot grade clean

PY ?= python
PYTHONPATH := src

help:
	@echo "driftwatch — common targets:"
	@echo "  install         core install (no torch)        install-all   everything (.[all])"
	@echo "  test            run the offline test suite      lint          ruff check"
	@echo "  data            dataset streaming probes         baseline      train TF-IDF baseline"
	@echo "  train           fine-tune the reference model    build-reference  cache the reference window"
	@echo "  evaluate        detector TPR/FPR/balanced-acc    tune          calibrate alpha vs control"
	@echo "  demo            play induced drift windows       serve         FastAPI (+ --ui)"
	@echo "  dashboard       Gradio drift dashboard           report/slides generate report.pdf/slides.pptx"
	@echo "  autopilot       one-button full pipeline         grade         rubric self-check"

install:
	pip install -e .
install-all:
	pip install -e ".[all]"
test:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m pytest -q
lint:
	ruff check src
compile:
	$(PY) -m compileall -q src/driftwatch

data:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli data
baseline:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli train-baseline
train:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli train-reference
build-reference:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli build-reference
evaluate:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli evaluate
tune:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli tune
demo:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli demo-agent
serve:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli serve --ui
dashboard:
	PYTHONPATH=$(PYTHONPATH) $(PY) app/gradio_app.py
report:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli generate-report
slides:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli generate-slides
autopilot:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli autopilot
grade:
	PYTHONPATH=$(PYTHONPATH) $(PY) -m driftwatch.cli grade

clean:
	rm -rf artifacts .pytest_cache .ruff_cache **/__pycache__
