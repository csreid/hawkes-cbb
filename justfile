# Convert a document (e.g. markdown) to PDF with pandoc, next to the input
build-doc input:
    pandoc "{{input}}" --citeproc --resource-path="{{parent_directory(input)}}" -o "{{without_extension(input)}}.pdf"

# Build the reveal.js slides (preso/slides.html) and their figures
build-preso:
    uv run python preso/make_figures.py
    cd preso && pandoc slides.md -t revealjs -s --columns=200 --mathjax=https://cdn.jsdelivr.net/npm/mathjax@2.7.9/MathJax.js --citeproc -o slides.html

# Build preso/slides.pdf as beamer (needs rsvg-convert: apt install librsvg2-bin)
build-preso-pdf:
    uv run python preso/make_figures.py
    cd preso && pandoc slides.md -t beamer --columns=200 --pdf-engine=lualatex --citeproc -V theme=default -V aspectratio=169 -o slides.pdf

# Present over http: YouTube embeds refuse to play from file:// pages
serve-preso: build-preso
    cd preso && python3 -m http.server 8000
