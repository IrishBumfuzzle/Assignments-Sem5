# Build the report. Tables and figures are regenerated from results/ first, so a rerun of
# any experiment propagates into the PDF with `make`.
.PHONY: all tables clean
all: tables report.pdf

tables:
	../.venv/bin/python make_tables.py
	../.venv/bin/python make_figures.py

report.pdf: report.tex refs.bib $(wildcard tables/*.tex) $(wildcard figures/*.png)
	tectonic -X compile report.tex

clean:
	rm -f report.pdf report.aux report.log report.out report.toc report.bbl report.blg
