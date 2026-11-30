Liberation Sans 2.1.5 (Regular, Bold, Italic, Bold Italic), unchanged files of the Liberation Fonts project
(https://github.com/liberationfonts), licensed under the SIL Open Font License 1.1: see LICENSE_LIBERATION.txt.

Why they are here: the figures are set in Arial or a typeface with the same character widths, so that a figure drawn on
one machine has the same line breaks and label positions on another. A compute node often has neither. figkit.py registers
these files with matplotlib when it starts (figkit._fonts) and uses them when the machine has no Arial or Helvetica;
Liberation Sans has the widths of Arial. The EPS files embed the glyphs they use as TrueType outlines (Type 42).
