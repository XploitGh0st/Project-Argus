"""Text pipeline (WP6): name-free Verilog, line embeddings and text-only features.

* :mod:`argus.text.normalize` strips comments and layout and renames every identifier.
* :mod:`argus.text.embed` turns a design into one vector per code line and per module.
* :mod:`argus.text.features` builds the input of the text-only baseline.
"""
