.PHONY: all check-assets figures bundle clean

PYTHON ?= python
PDFLATEX ?= pdflatex

all: check-assets
	mkdir -p build
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	cp build/main.pdf 2026_FederatedLPV_identification_draft.pdf
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=build implementation_details.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=build implementation_details.tex
	cp build/implementation_details.pdf implementation_details.pdf

check-assets:
	$(PYTHON) prepare_continuous_time_manuscript.py --check

figures:
	$(PYTHON) prepare_continuous_time_manuscript.py --write

bundle: all
	$(PYTHON) package_continuous_time_overleaf.py

clean:
	rm -rf build
