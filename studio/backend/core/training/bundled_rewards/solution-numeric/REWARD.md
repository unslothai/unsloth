---
name: solution-numeric
kind: rule
description: The number inside <SOLUTION> matches the dataset's answer (reasoning format).
---
type: numeric
# The first number in the last <SOLUTION>, like the notebooks, so 72 apples or \boxed{72} count.
# -$72, .5, 3/4 and \frac{3}{4} are one number each.
extract:
  regex: >-
    .*<SOLUTION>(?!.*<SOLUTION>)(?:(?!</SOLUTION>)\D)*?((?:(?<![\w)}])[-−])?(?:[$€£¥₹]\s*)?(?:\\[dt]?frac\s*\{\s*[-+−]?\d+(?:,\d{3})*\s*\}\s*\{\s*[-+−]?\d+(?:,\d{3})*\s*\}|-?\d[\d,]*\s*/\s*[-+−]?\d+(?:,\d{3})*(?![\d.,]*\d|\s*/)|-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?|-?(?<![\w.)])\.\d+))
compare_to: answer
reference_extract: {regex: '####[ \t]*([^\n]+?)\s*\Z'}
bands:
  - {within: 0.0, score: 3.5}
else: -1.5
missing: -2.5
