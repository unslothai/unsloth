// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { openUiLibrary } from "./library.ts";

/**
 * OpenUI's generated instructions normally tell the model to answer with
 * nothing but OpenUI Lang. A tool call is not the whole assistant turn, so the
 * preamble is replaced: prose stays in the message, the program goes in `ui`.
 */
const PREAMBLE = [
  "Call render_openui when the answer is clearer as an interface: a chart, comparison table, dashboard, calculator, form or adjustable visual explanation, even when the user does not name the tool. If the user asks for one of those, always call it instead of describing it in prose.",
  "Put a complete OpenUI Lang program in ui without Markdown fences. Include only essential context outside the interface. A tool receipt confirms submission; do not claim the browser rendered or verified it.",
  "Never draw charts with ASCII art or print OpenUI Lang as assistant text.",
  "Answer definitions, short explanations, code and conversation in Markdown without calling the tool.",
].join(" ");

export const OPENUI_PROMPT_EXAMPLES = [
  `Example 1 - Reactive growth and baseline:
root = Stack([header, result, controls, chart], "column", "s")
header = CardHeader("Projected account growth", "Annual compounding with no additional deposits")
$rate = [7]
$years = [10]
rate = $rate[0] / 100
years = $years[0]
half = years / 2
starting = 1000
final = starting * @Pow(1 + rate, years)
result = MetricIndicatorInline("$" + @Fixed(final, 2), "Projected balance (USD)")
controls = Stack([rateField, yearsField], "row", "s")
rateField = FormControl("Annual rate (%)", Slider("rate", "continuous", 0, 15, 0.5, [7], "", null, $rate))
yearsField = FormControl("Duration (years)", Slider("years", "discrete", 1, 40, 1, [10], "", null, $years))
labels = [0, half, years]
chart = LineChart(labels, [Series("Balance", [starting, starting * @Pow(1 + rate, half), final]), Series("Starting deposit", [starting, starting, starting])], null, "Years", "USD", 220)`,
  `Example 2 - Budget calculator:
root = Stack([header, results, controls], "column", "s")
header = CardHeader("Monthly budget", "Results update as you adjust the inputs")
$income = [4000]
$housing = [1200]
$food = [400]
expenses = $housing[0] + $food[0]
remaining = $income[0] - expenses
results = Stack([remainingCard, savingsCard], "row", "s")
remainingCard = Card([MetricIndicatorInline("$" + @Round(remaining, 0), "Remaining")], "sunk")
savingsCard = Card([MetricIndicatorInline($income[0] == 0 ? "Unavailable" : @Fixed(@Divide(remaining, $income[0]) * 100, 1) + "%", "Savings rate")], "sunk")
controls = Card([incomeField, housingField, foodField])
incomeField = FormControl("Monthly income", incomeSlider)
incomeSlider = Slider("income", "continuous", 0, 10000, 100, [4000], "", null, $income)
housingField = FormControl("Housing", housingSlider)
housingSlider = Slider("housing", "continuous", 0, 5000, 50, [1200], "", null, $housing)
foodField = FormControl("Food", foodSlider)
foodSlider = Slider("food", "continuous", 0, 2000, 25, [400], "", null, $food)`,
  `Example 3 - Estimate calculator:
root = Stack([CardHeader("GPU memory estimate"), results, controls, note], "column", "s")
$params = [12]
$bits = [4]
weights = $params[0] * $bits[0] / 8
results = Stack([MetricIndicatorInline(@Fixed(weights, 1) + " GB", "Raw weights"), MetricIndicatorInline(@Fixed(weights * 1.2, 1) + " GB", "With overhead")], "row", "s")
controls = Stack([paramsField, bitsField], "row", "s")
paramsField = FormControl("Parameters (billion)", Slider("params", "continuous", 1, 120, 1, [12], "", null, $params))
bitsField = FormControl("Bits per parameter", Slider("bits", "discrete", 2, 16, 2, [4], "", null, $bits))
note = Callout("info", "Estimate only", "Decimal GB with 20% illustrative overhead. Actual runtime memory depends on engine, context and cache. Raw weights above 24 GB cannot fit a 24 GB GPU.")`,
];

const ADDITIONAL_RULES = [
  "Use a compact Stack column with key results first. Group short controls in a wrapping Stack row. Keep assumptions and units visible and avoid repeating the UI in prose.",
  "One label per control. Use an empty Slider label inside FormControl. Avoid nested Cards and duplicate headings.",
  "Use LineChart for continuous growth with elapsed years, months or another real axis unit. Use BarChart for categories. Keep height 200–240 and include a baseline when useful. Each Series needs a unique name and one finite value per label. Derive time labels, chart values and summaries from the same duration.",
  "Factual data (prices, weather, statistics, measurements) uses only values from tool results or the user, each with its own date or label. Never invent, estimate, interpolate or zero-fill a missing observation unless asked; charts cannot show gaps, so omit unobserved labels. Use LineChart only for complete, evenly spaced observations, otherwise a Table of date, value and source. State dates, units, source and coverage (e.g. \"3 of 12 months found\"); never call partial data complete. Compute highs, lows and changes from observed values only. Keep forecasts and estimates in their own labelled Series or table.",
  "Use Slider for a bounded adjustment and Input type number for exact entry. Limit discrete sliders to 256 choices. Every control should affect a result or form submission.",
  "Declare each input before using it (e.g. $rate = [7]). Bind the final Slider argument to $rate and read $rate[0]; Input and Select bind strings, so use @Number($value) and check for null before doing arithmetic. Put derived calculations in plain named statements. Check every root and chart reference is defined.",
  "Use parentheses for precedence, / 100 for percentages and @Pow(base, exponent) for powers. Keep full precision during calculations. Display currency with exactly two decimal places using @Fixed(amount, 2), unless the user requests another precision. Use a lazy zero-rate or zero-denominator branch: denominator == 0 ? fallback : @Divide(numerator, denominator). Use the correct mathematical limit or display Unavailable.",
  "Label calculator estimates and assumptions in one Callout. Make uncertain inputs adjustable where useful.",
  "Label sample data as hypothetical. Keep definitions, code snippets and short explanations in Markdown.",
  "Form(name, buttons, fields) takes Buttons([Button(..., @ToAssistant(...))]) and a flat array of FormControl. Use up to eight fields and require explicit submission.",
  "Use only the components in this tool description. Do not use Query, Mutation, Image, HTML, JavaScript, @OpenUrl or URLs; button actions must be @ToAssistant.",
  "Card's second argument is its variant (card, sunk, clear). Stack's fourth argument is align and its sixth is the wrap boolean. Rows wrap by default.",
  "Tag's icon is an Icon component: Tag(\"Fast\", Icon(\"zap\"), \"sm\", \"success\"), never Tag(\"Fast\", \"zap\").",
  "Use only @Pow, @Divide, @Number, @Fixed, @Round, @Abs, @Floor, @Ceil, @Sum, @Avg, @Min, @Max, @Count, @First, @Last, @Sort, @Filter and @ToAssistant. @Min and @Max take one array. Use + to concatenate, and condition ? a : b for branches. Never use **, ^, JavaScript or invented helpers.",
  "Keep the program under 80 statements.",
];

let cached: string | null = null;

/** The full OpenUI Lang guide for the registered component library. Cached: it is static. */
export function buildOpenUiInstructions(): string {
  cached ??= openUiLibrary.prompt({
    preamble: PREAMBLE,
    examples: OPENUI_PROMPT_EXAMPLES,
    additionalRules: ADDITIONAL_RULES,
  });
  return cached;
}

/**
 * A Python string literal as the repository formatter (ruff, pre-commit) writes it:
 * double quotes unless the text holds more double quotes than single quotes.
 */
function pythonString(text: string): string {
  const doubleQuoted = JSON.stringify(text);
  const doubles = text.split('"').length - 1;
  const singles = text.split("'").length - 1;
  if (doubles <= singles) return doubleQuoted;
  const body = doubleQuoted.slice(1, -1).replace(/\\"/g, '"').replace(/'/g, "\\'");
  return `'${body}'`;
}

/**
 * Writes the prompt as a Python module so the backend ships the exact text
 * generated by the component library in this build. Keep the output stable:
 * the sync test compares this string with the committed file.
 */
export function buildOpenUiPythonModule(): string {
  const instructions = buildOpenUiInstructions();
  return [
    "# SPDX-License-Identifier: AGPL-3.0-only",
    "# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0",
    "",
    "# Generated by studio/frontend/scripts/generate-openui-prompt.mts.",
    "# Do not edit by hand: change src/features/generative-ui/library.ts, then run",
    "#   npm run gen:openui",
    "",
    `OPENUI_PROMPT_SOURCE = ${pythonString("@openuidev/react-ui 0.20.2 + @openuidev/react-lang 1.2.0")}`,
    `OPENUI_TOOL_INSTRUCTIONS = ${pythonString(instructions)}`,
    "",
  ].join("\n");
}
