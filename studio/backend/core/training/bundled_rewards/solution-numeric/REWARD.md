---
name: solution-numeric
kind: rule
description: The number inside <SOLUTION> matches the dataset's answer (reasoning format).
---
type: numeric
# The first number in the last <SOLUTION>, like the notebooks, so 72 apples or \boxed{72} count.
extract: {regex: '.*<SOLUTION>(?:(?!</SOLUTION>)\D)*?(-?\d[\d,]*(?:\.\d+)?)'}
compare_to: answer
reference_extract: {regex: '####[ \t]*([^\n]+?)\s*\Z'}
bands:
  - {within: 0.0, score: 3.5}
else: -1.5
missing: -2.5
