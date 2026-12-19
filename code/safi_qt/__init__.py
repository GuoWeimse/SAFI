"""Qt desktop panel for the SAFI analysis pipeline.

The view layer is new; the analysis contract is not. `model.Model` is a port of
the tkinter panel's logic and produces the same configuration JSON, so the step
scripts -- the single source of truth for the science -- see no change.

Importing the package bootstraps the UTF-8 console: the panel's status text
carries ⚠ ✓ ▶ ◀ and relayed step output carries µ, and a GBK Windows console
would otherwise die on the first such glyph -- after the work, at the print.
"""
import safi_console

safi_console.setup()
