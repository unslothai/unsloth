# Native Generative UI (experimental)

Unsloth Studio can let a model render an interactive interface inside a normal
assistant reply. The model calls `render_openui` with an OpenUI Lang program, and
the chat renders it with React components from
[Thesys OpenUI](https://github.com/thesysdev/openui).

The feature is off by default. Settings -> Chat -> Tool calls -> **Generative UI**
offers three modes:

| Mode | Behavior |
| --- | --- |
| Off | No tool schema, no prompt, no renderer. Standard Studio chat. |
| On demand | The tool is available, but the model is told to use it only when the user explicitly asks for an interface. |
| Automatic | The model may call it whenever an interface communicates the answer better than Markdown. |

## Architecture

```
chat request
  -> enabled_tools includes render_openui        (frontend, only when enabled)
  -> backend appends RENDER_OPENUI_TOOL           (tools.py)
  -> model returns a tool call: { ui: "<program>" }
  -> backend checks the declarative subset and returns an acceptance or error receipt
  -> assistant-ui renders the tool part with GenerativeUiToolUI
  -> lazy chunk loads the OpenUI Renderer + allow-listed library
  -> OpenUI parses the program and renders React components
```

Why a tool call instead of fenced ` ```openui ` blocks:

- Tool arguments stream through the existing assistant-ui pipeline, so the
  renderer gets progressive updates with no new parser in the Markdown path.
- The call, its arguments and its result persist with the message, so reopening
  a saved chat re-renders the interface.
- The tool is absent when the feature is off, so there is no prompt or schema
  cost and no change to ordinary Markdown.
- The UI is a tool row, not raw assistant text, so syntax never leaks into the
  reply during a successful render.

`@openuidev/assistant-ui` was evaluated but not used: it requires
`@assistant-ui/react ^0.15`, while Studio pins `0.12.28`. Its renderer is a thin
wrapper over `@openuidev/react-lang`, so Studio integrates that package directly
and keeps the existing assistant-ui version.

## Component allow-list

The renderer validates against one `createLibrary()` instance in
`src/features/generative-ui/library.ts`. Components come from
`@openuidev/react-ui`:

- Layout: `Stack`, `Card`, `CardHeader`, `Tag`, `Icon`
- Content: `TextContent`, `MarkDownRenderer`, `Callout`
- Data: `Table`, `Col`, `BarChart`, `LineChart`, `Series`,
  `MetricIndicatorInline`, `Progress`
- Interaction: `Form`, `FormControl`, `Input`, `TextArea`, `Select`, `SelectItem`,
  `DatePicker`, `Slider`, `CheckBoxGroup`, `CheckBoxItem`, `RadioGroup`,
  `RadioItem`, `Chips`, `ChipItem`, `OptionCards`, `OptionCard`, `Button`,
  `Buttons`

`Stack`, `Card`, `MetricIndicatorInline` and `Progress` are local definitions.
`Stack` wraps the upstream flex layout with responsive row wrapping, `Card`
reuses the library renderer with a restricted child union, `MetricIndicatorInline`
gives calculated results a prominent value, and `Progress` has no equivalent in
the installed library. Everything else is the upstream component.

## Model instructions

`openUiLibrary.prompt()` generates the syntax guide and component signatures
from the same allow-list the renderer uses. The generated text is committed as
`studio/backend/core/inference/openui_prompt.py` so the Python backend can ship
it without duplicating prose by hand.

Regenerate after changing the library:

```bash
cd studio/frontend
npm run gen:openui
```

A test fails when the committed file and the generated prompt differ. The
prompt is roughly 18 KB, included only while the tool is
enabled. It carries the design rules used by the polish pass: results before
controls, one label per control, compact groups, distinguishable chart series,
explicit estimate caveats, and Markdown for plain definitions.

The library registers four pure calculation functions: `@Pow`, `@Divide`,
`@Number`, and `@Fixed`. Read slider bindings as arrays, keep derived values
numeric until display, and use a lazy conditional for zero denominators. The
installed engine's plain `/` returns zero when the denominator is zero.
Chart schemas take one finite numeric value per label and retain valid series
when another series has invalid data.

## Security model

- The model emits declarative OpenUI Lang, never JavaScript, HTML or shell.
- Only the allow-listed components above can be instantiated; unknown names are
  dropped by the OpenUI parser.
- No `Query` or `Mutation` tools are registered, so a generated interface cannot
  fetch data or call tools by itself.
- `@OpenUrl` is ignored by the action handler. The only accepted action is
  `@ToAssistant`, which appends a user turn when the composer is empty.
- The allow-list excludes Image and the text components neutralize Markdown
  image syntax after evaluating their arguments. The renderer strips link
  destinations, including automatic links in nested Markdown.
- Both sides cap payload size and structural complexity. The browser also
  bounds repeated references and discrete slider options before rendering.
- A React error boundary contains render failures. Settled parser and runtime
  diagnostics preserve usable components where possible. The source is
  available behind a disclosure on the fallback card.
- The server allows one retry after a rejected program and closes the tool
  after acceptance or a second rejection. An acceptance receipt reports initial
  server checks only. Browser diagnostics stay local.
- OpenUI assets are bundled; there is no CDN or telemetry.

## Persistence and interaction

The OpenUI Lang program lives in the tool-call arguments, which Studio already
persists. Reopening a saved conversation re-renders it. Form values live in the
renderer's memory and reset when the conversation is reloaded; the generated
interface itself remains.

Clicking a generated button or submitting a form sends its `@ToAssistant`
message through the existing composer runtime. Actions are ignored while the
thread is running to avoid racing an in-flight answer.

## Local testing

Frontend checks:

```bash
cd studio/frontend
npm ci
npm run typecheck
npx eslint src/features/generative-ui tests/generative-ui-examples.test.ts
node --experimental-strip-types --test tests/generative-ui-*.test.ts
npm run build
npm run bundle:check
```

Browser E2E (real Studio + real local model):

```bash
cd studio/frontend
$env:UNSLOTH_E2E_AUTH_TOKEN=(python C:\path\to\mint_token.py).Trim()
npx playwright test --config playwright.generative-ui.config.ts
```

Generation waits default to 120 s. A slow local server (this workspace's Qwen4
runs at roughly 5 tok/s and needs 235-519 s for a full interface) needs a larger
budget; only the generation waits grow, and rendering, numerical and interaction
assertions keep their fast defaults:

```bash
$env:UNSLOTH_E2E_GENERATION_TIMEOUT_MS=600000
```

Visual harness:

```bash
cd studio/frontend
npm run dev
# open http://localhost:5173/smoke-generative-ui.html
# add ?theme=dark for the dark palette
```

Backend checks:

```bash
cd studio/backend
python -m pytest tests/test_render_openui_tool.py -q
```

Manual prompts to try with a local model:

1. `Show a bar chart comparing 4-bit, 8-bit and 16-bit model memory requirements.`
2. `Create a line chart showing hypothetical training loss over ten epochs.`
3. `Build an interactive GPU memory calculator with model size and quantization controls.`
4. `Generate a dashboard comparing several local models.`
5. `Explain what LoRA is without generating an interface.`

The fifth prompt is the fallback check: with On demand enabled, a local model
should answer in Markdown and not call `render_openui`.

A real-model tool call was not run in this workspace when the feature was first
built. It has since been exercised end to end: a local Qwen model served through
Studio's OpenAI-compatible provider made real `render_openui` calls, and the
interfaces rendered in the chat UI. See Verified run below.

## Screenshots

The smoke harness rendered with the light and dark app themes:

![Generative UI, light theme](docs/images/generative-ui-light.png)

![Generative UI, dark theme](docs/images/generative-ui-dark.png)

## Polish pass

Date: 2026-12-09. The integration was kept, and the generation guide, visual
system and failure handling were tightened:

- **Compact hierarchy.** The prompt puts results before controls, uses `gap s`,
  allows one heading, hides decorative wrapper cards, and caps a form at eight
  fields. `MetricIndicatorInline` is a local component with a 26 px value.
- **No duplicate labels.** A `Slider` inside `FormControl` hides its own label in
  CSS, so a model that supplies one anyway still shows a single label.
- **Native theme.** `ThemeProvider` now receives Unsloth's light and dark
  palettes, fonts and radii. The categorical chart ramp is teal/blue/orange/
  violet/rose/lime, ordered so a single-series chart uses the Unsloth accent and
  a two-series chart gets two clearly different colors.
- **Responsive layout.** Local `Stack` wraps rows on narrow screens; the
  interface root is checked for horizontal overflow at 420 px.
- **Estimate integrity.** The GPU example distinguishes raw weights, adjustable
  runtime overhead, KV cache and the 24 GB GPU limit. The budget example guards
  a zero denominator with `@Max(...)`.
- **Reliability.** Non-fatal OpenUI parser notices no longer hide a working
  interface, superseded failed retries stay hidden, and the backend rejects
  `Card(..., "column")`, `Stack(..., "wrap")`, `Tag("text", "zap")`,
  `Form(..., [button], fields)`, undefined form fields and `Form` fields passed
  as a `Stack` before the user sees a failed card.

Regression fixtures cover the budget arithmetic (4000/1200 -> 1900 remaining,
47.5% savings; housing 1500 -> 1600, 40%; zero income and overspend) and the GPU
weights (7B FP16 14 GB, 14B FP16 28 GB, 32B INT8 32 GB, 70B INT4 35 GB, 12B INT4
6 GB, 20% overhead 7.2 GB). See
`studio/frontend/tests/generative-ui-examples.test.ts`.

## Verified run

Date: 2026-12-09. Source build of Studio (`run.py --frontend studio/frontend/dist`)
on an isolated `UNSLOTH_STUDIO_HOME`, no external API keys. Model: a local
Qwen4 35B A3B GGUF (IQ3_XXS) served by llama.cpp with `--jinja`, registered as an
OpenAI-compatible provider pointed at `http://127.0.0.1:8090/v1`.

What was observed:

- Automatic mode: a bar chart, a line chart and a table with metric cards
  rendered from real tool calls; the model's prose stayed outside the UI.
- On demand mode: a plain "explain LoRA" prompt produced Markdown only; the
  request still advertised `render_openui` and the mode sentence.
- Off mode: the request contained no `render_openui` schema, no mode sentence
  and no guide; the answer was Markdown.
- A slider calculator hydrated with 7B -> 14/7/3.5 GB and, after dragging to
  17B, showed 34/17/8.5 GB without a new request.
- A malformed program (invalid `gap` value) produced the error card with the
  parser message and the source disclosure; the chat did not crash.
- Reopening a saved chat with Generative UI switched Off still rendered the
  stored interface; only new calls are suppressed.

![Real model bar chart](docs/images/generative-ui-live-bar.png)

![Real model line chart](docs/images/generative-ui-live-line.png)

![Real model table and metrics](docs/images/generative-ui-live-table.png)

![Real model reactive slider calculator](docs/images/generative-ui-live-slider.png)

![Malformed program fallback](docs/images/generative-ui-live-malformed.png)

## Final validation

Date: 2026-12-09, consolidated tree. Deterministic browser checks against an
isolated Studio instance on `http://127.0.0.1:8890` serving the production
build, with Qwen4 35B on `http://127.0.0.1:8090/v1`:

- 5/5 numerical Playwright tests and 4/4 saved-payload replays (GPU calculator
  in dark mode, reactive budget calculator, Markdown-only LoRA answer, LoRA
  form); the settings reload test passes separately.
- 32/32 frontend unit tests, typecheck, changed-file eslint, production build
  and bundle budget pass. 242 backend tests pass, Ruff is clean.
- Fresh real-model runs on this tree produced a compound-interest calculator
  (final balance 343,778.24 at 8%) and a mortgage calculator (2,201.29 monthly
  at 8%), both with reactive charts and no renderer diagnostics.

The live acceptance suite against the default 120 s generation budget could not
finish on this machine: 1/11 tests passed and the rest hit generation deadlines
at roughly 5 tok/s, before any interface could render. The failures were empty
assistant messages, not assertion failures. Raise
`UNSLOTH_E2E_GENERATION_TIMEOUT_MS` to give generation more time; the extended
`generative-ui-model-eval` harness uses a 750 s per-test budget for the same
reason. Earlier cohort results (11/11 interface selection, some strict
calculation failures) predate this build and are not final-build scores.

Model selection is still stochastic. In earlier runs, Qwen4 sometimes answered a
form request in prose or added an interface to a definition prompt; the mode
sentence now states both rules explicitly, and repeated runs of the two flaky
prompts passed. Small models remain less reliable than Qwen4.

## Known limitations

- `@openuidev/react-ui` peers on `zustand ^4.5.5` while Studio uses v5. The
  lockfile pins v5 through `overrides`; the APIs OpenUI uses are compatible, but
  this is a temporary workaround until upstream widens the peer range.
- OpenUI also pulls newer `@radix-ui/react-label` and `@radix-ui/react-separator`
  releases than Studio's pinned `@radix-ui/react-primitive 2.1.4` supports, so
  both are pinned back to the versions Studio already uses. The repo's
  `radix-helper-dedupe` test guards this.
- The renderer chunk is about 1.6 MB raw / 460 KB gzip. It is lazy, so a chat
  that never renders generative UI does not download it.
- Form state is not persisted across reloads.
- Small models may emit invalid programs. They fall back to a readable error
  card, and the model keeps the normal Markdown path.
- Only `@ToAssistant` interactions are accepted; custom actions and navigation
  are intentionally disabled, and the prompt now tells the model not to emit
  `@OpenUrl`.
- On demand and Automatic rely on the model following the mode sentence. The
  tool description itself is identical in both modes.
- The guide asks for at most eight form fields; a model can still exceed it, and
  the form will be taller than ideal.
- The chart palette is distinguishable, but it is not a formal colorblind
  certification; labels and legends carry the same information.

## Suggested pull request

**Title:** Studio: native Generative UI with OpenUI (experimental)

**Body:** Closes #22257, addresses #16850. Adds an experimental, opt-in
`render_openui` tool backed by Thesys OpenUI. Generated interfaces render
natively with assistant-ui tool rows, stay in saved conversations, and stream
progressively. Off by default; three modes; allow-listed React components; no
cloud dependency, iframe, arbitrary HTML or JavaScript. Includes prompt
generation, backend validation, renderer error boundaries, settings UI, tests
and a visual harness.
