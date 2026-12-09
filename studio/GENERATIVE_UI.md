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
  -> backend validates size and returns a short receipt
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
- Interaction: `Form`, `FormControl`, `Input`, `Select`, `SelectItem`, `Slider`,
  `CheckBoxGroup`, `CheckBoxItem`, `Button`, `Buttons`

`Progress` and the narrowed `Card` are the only local definitions. `Progress`
has no equivalent in the installed library; `Card` reuses the library's
renderer with a restricted child union so unknown components are rejected.
Everything else is the upstream component.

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
prompt is roughly 11 KB (about 3k tokens), included only while the tool is
enabled.

## Security model

- The model emits declarative OpenUI Lang, never JavaScript, HTML or shell.
- Only the allow-listed components above can be instantiated; unknown names are
  dropped by the OpenUI parser.
- No `Query` or `Mutation` tools are registered, so a generated interface cannot
  fetch data or call tools by itself.
- `@OpenUrl` is ignored by the action handler. The only accepted action is
  `@ToAssistant`, which sets the composer text and sends a normal user turn.
- Image components are not in the allow-list, so generated UI cannot beacon to
  a remote host.
- Payloads over 120,000 characters are rejected before parsing.
- A React error boundary and `onError` fallback keep a malformed program from
  crashing the chat. The raw program is available only behind a disclosure.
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
npm run lint
npm test -- generative-ui
npm run build
npm run bundle:check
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

Environment blocker, unrelated to this feature: after a tool call, Studio's
OpenAI-compatible relay sends the follow-up turn in a shape this llama.cpp build
rejects with `item['content'] is not an array`. The same 400 happens with the
built-in `python` tool, so it is a provider round-trip issue, not Generative UI.
The interface still renders because the tool call arrives before the failed
follow-up; the chat shows a normal retry banner after it.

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
  are intentionally disabled.
- On demand and Automatic rely on the model following the mode sentence. The
  tool description itself is identical in both modes.

## Suggested pull request

**Title:** Studio: native Generative UI with OpenUI (experimental)

**Body:** Closes #22257, addresses #16850. Adds an experimental, opt-in
`render_openui` tool backed by Thesys OpenUI. Generated interfaces render
natively with assistant-ui tool rows, stay in saved conversations, and stream
progressively. Off by default; three modes; allow-listed React components; no
cloud dependency, iframe, arbitrary HTML or JavaScript. Includes prompt
generation, backend validation, renderer error boundaries, settings UI, tests
and a visual harness.
