MAIN = tfg
LATEX = pdflatex
LATEXFLAGS = -shell-escape -interaction=nonstopmode
BIBTEX = bibtex
MAKEINDEX = makeindex
MAKEGLOSSARIES = makeglossaries

.PHONY: all re clean distclean

all: $(MAIN).pdf

TEX_SOURCES := $(wildcard *.tex chapters/*/*.tex inicio/*.tex) $(MAIN).bib

$(MAIN).pdf: $(TEX_SOURCES)
	$(LATEX) $(LATEXFLAGS) $(MAIN)
	$(BIBTEX) $(MAIN)
	-$(MAKEINDEX) -s $(MAIN).ist $(MAIN).idx
	-$(MAKEGLOSSARIES) $(MAIN)
	$(LATEX) $(LATEXFLAGS) $(MAIN)
	$(LATEX) $(LATEXFLAGS) $(MAIN)

quick:
	$(LATEX) $(LATEXFLAGS) $(MAIN)

re: distclean all

clean:
	rm -f $(MAIN).aux $(MAIN).toc $(MAIN).lof $(MAIN).lot \
	       $(MAIN).out $(MAIN).bbl $(MAIN).blg $(MAIN).idx \
	       $(MAIN).ilg $(MAIN).ind $(MAIN).glo $(MAIN).gls \
	       $(MAIN).glg $(MAIN).acn $(MAIN).acr $(MAIN).alg \
	       $(MAIN).log $(MAIN).mw $(MAIN).ist $(MAIN).xdy \
	       *.aux

distclean: clean
	rm -f $(MAIN).pdf
