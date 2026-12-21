.PHONY: all pdf clean

all: pdf

pdf: main.pdf

main.pdf: main.tex refs.bib sections/*.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C
	rm -f main.bbl main.blg main.run.xml
