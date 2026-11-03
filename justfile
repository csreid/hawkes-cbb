# Convert a document (e.g. markdown) to PDF with pandoc, next to the input
build-doc input:
    pandoc "{{input}}" --citeproc --resource-path="{{parent_directory(input)}}" -o "{{without_extension(input)}}.pdf"
