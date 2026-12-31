// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Visual harness for the generative UI renderer. Run `npm run dev`, then open
// /smoke-generative-ui.html. ?theme=dark starts in dark mode.

import "@/index.css";

import GenerativeUiRenderer from "./src/features/generative-ui/renderer";
import { useTheme } from "@/features/settings";
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";

const FIXTURES: { name: string; ui: string }[] = [
  {
    name: "Bar chart",
    ui: `root = Stack([title, chart])
title = TextContent("Model memory by quantization", "large-heavy")
chart = BarChart(labels, [series], "grouped")
labels = ["4-bit", "8-bit", "16-bit"]
series = Series("Memory (GB)", [4.1, 7.8, 15.6])`,
  },
  {
    name: "Line chart",
    ui: `root = Stack([title, chart])
title = TextContent("Training loss over ten epochs", "large-heavy")
chart = LineChart(labels, [series], "natural")
labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
series = Series("Loss", [2.4, 1.9, 1.55, 1.31, 1.14, 1.02, 0.94, 0.88, 0.84, 0.81])`,
  },
  {
    name: "Table and metrics",
    ui: `root = Stack([heading, cards, table])
heading = TextContent("Local model comparison", "large-heavy")
cards = Stack([cardA, cardB], "row")
cardA = Card([cardALabel, cardAValue])
cardALabel = TextContent("Fastest", "small")
cardAValue = MetricIndicatorInline("42 tok/s", "Qwen 4B", { direction: "up", value: 12 })
cardB = Card([cardBLabel, cardBValue])
cardBLabel = TextContent("Largest context", "small")
cardBValue = MetricIndicatorInline("128K", "Qwen 14B")
table = Table([nameCol, speedCol, memoryCol])
nameCol = Col("Model", ["Qwen 4B", "Qwen 14B"])
speedCol = Col("Tokens/s", [42, 18], "number")
memoryCol = Col("Memory (GB)", [3.2, 9.6], "number")`,
  },
  {
    name: "Progress",
    ui: `root = Stack([title, first, second])
title = TextContent("Loading checkpoints", "large-heavy")
first = Card([firstBar])
firstBar = Progress("Weights", 72, 100, true)
second = Card([secondBar])
secondBar = Progress("KV cache", 18, 64, true)`,
  },
  {
    name: "Reactive calculator",
    ui: `root = Stack([heading, calcCard])
$modelSize = [7]
heading = TextContent("GPU memory calculator", "large-heavy")
calcCard = Card([sizeField, resultLabel, resultValue])
sizeField = FormControl("Model size (billion parameters)", sizeSlider)
sizeSlider = Slider("modelSize", "continuous", 1, 120, 1, [7], "Model size", null, $modelSize)
resultLabel = TextContent("Approx. 4-bit weights", "small")
resultValue = TextContent("" + @Round($modelSize[0] * 0.6, 1) + " GB", "large-heavy")`,
  },
  {
    name: "Form",
    ui: `root = Stack([heading, form])
heading = TextContent("Quantization preference", "large-heavy")
form = Form("prefs", Buttons([saveButton]), [quantField, notesField])
quantField = FormControl("Quantization", quantSelect)
quantSelect = Select("quant", [q4, q8], "Choose a level")
q4 = SelectItem("4", "4-bit")
q8 = SelectItem("8", "8-bit")
notesField = FormControl("Notes", notesInput)
notesInput = Input("notes", "Anything else?")
saveButton = Button("Apply", @ToAssistant("Apply these settings"), "primary")`,
  },
];

export function App() {
  const { setTheme } = useTheme();
  const [lastAction, setLastAction] = useState("");

  useEffect(() => {
    const theme = new URLSearchParams(window.location.search).get("theme");
    if (theme === "dark" || theme === "light") setTheme(theme);
  }, [setTheme]);

  return (
    <main className="mx-auto grid max-w-3xl gap-8 px-6 py-10">
      <header className="flex items-center justify-between">
        <h1 className="text-xl font-semibold">Generative UI smoke</h1>
        <div className="flex gap-2">
          <button
            type="button"
            className="rounded-md border px-3 py-1.5 text-sm"
            onClick={() => setTheme("light")}
          >
            Light
          </button>
          <button
            type="button"
            className="rounded-md border px-3 py-1.5 text-sm"
            onClick={() => setTheme("dark")}
          >
            Dark
          </button>
        </div>
      </header>
      {FIXTURES.map((fixture) => (
        <section key={fixture.name} className="grid gap-2">
          <h2 className="text-sm font-medium text-muted-foreground">
            {fixture.name}
          </h2>
          <GenerativeUiRenderer
            ui={fixture.ui}
            isStreaming={false}
            onAction={setLastAction}
            onError={(errors) => console.warn(fixture.name, errors)}
          />
        </section>
      ))}
      <output className="text-sm text-muted-foreground">
        Last follow-up: {lastAction || "none"}
      </output>
    </main>
  );
}

const root = document.getElementById("root");
if (root) {
  createRoot(root).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
