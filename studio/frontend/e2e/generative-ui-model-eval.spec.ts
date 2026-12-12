// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { expect, test, type Locator } from "@playwright/test";
import {
  compound, finalChartValues, isGenerationStart, isGenerationStream, metric, mortgage,
  numberFromText, numericControl, openChat, rootSelector, send, token,
} from "./openui-browser";

test.skip(!token || process.env.UNSLOTH_E2E_REAL_MODEL !== "1",
  "Set UNSLOTH_E2E_AUTH_TOKEN and UNSLOTH_E2E_REAL_MODEL=1 for local model evaluation.");
test.setTimeout(750_000);

const scenarios = [
  { id: "compound", prompt: "Build an interactive compound interest calculator with a growth chart. Start with $10,000, $500 added at the end of each month, 7% nominal annual interest compounded monthly, and 20 years. Show final balance, total contributed and interest earned." },
  { id: "mortgage", prompt: "Create a mortgage calculator with adjustable loan amount, interest rate and term. Start with a $300,000 fixed-rate loan at 6.5% for 30 years. Show monthly principal and interest, excluding taxes and insurance." },
  { id: "budget", prompt: "Build an interactive monthly budget calculator. Start with $4,000 income and three expenses: $1,200 housing, $400 food and $500 other. Show total expenses and remaining budget." },
  { id: "gpu", prompt: "Create an interactive GPU memory calculator. Start with 12 billion parameters at 4 bits per weight and 20% runtime overhead. Show raw weights and total with overhead in decimal GB." },
  { id: "conversion", prompt: "Build a temperature and distance conversion calculator. Start with 20 Celsius and 10 kilometers. Show Fahrenheit and miles." },
  { id: "discount", prompt: "Create an interactive percentage discount calculator. Start with a $100 price and 20% discount. Show the amount saved and final price." },
  { id: "loss", prompt: "Visualize sample training loss over twenty epochs." },
  { id: "lora-form", prompt: "Create an interactive LoRA training configuration form." },
  { id: "languages", prompt: "Build a comparison dashboard for several programming languages." },
  { id: "text", prompt: "Explain what LoRA is." },
] as const;

type Id = typeof scenarios[number]["id"];
type Calculator = Exclude<Id, "loss" | "lora-form" | "languages" | "text">;

const compoundLabels = [/^(final|ending) balance$/i, /^(total )?(contributed|invested)$/i, /^(total )?interest earned$/i];
const mortgageLabel = /^(monthly (mortgage )?payment(?: \(P&I\))?|monthly principal (and|&) interest)$/i;

interface NumericScenario {
  labels: RegExp[];
  control: RegExp;
  initial: number;
  calculate: (value: number) => number[];
  tolerance?: number;
}

const calculators: Record<Calculator, NumericScenario> = {
  compound: { labels: compoundLabels, control: /interest rate|annual rate/i, initial: 7, calculate: rate => {
    const { balance, invested, interest } = compound(10000, 500, rate, 20);
    return [balance, invested, interest];
  } },
  mortgage: { labels: [mortgageLabel], control: /interest rate/i, initial: 6.5,
    calculate: rate => [mortgage(300000, rate, 30)] },
  budget: { labels: [/^(total )?expenses$/i, /^(remaining( budget| income)?|balance)$/i],
    control: /income/i, initial: 4000, calculate: income => [2100, income - 2100] },
  gpu: { labels: [/^(raw weights( memory)?|weight memory)$/i, /^(total( memory)?( estimate| with overhead)?|with overhead)$/i],
    control: /parameters|model size/i, initial: 12, calculate: params => [params / 2, params * 0.6], tolerance: 0.055 },
  conversion: { labels: [/fahrenheit|°F/i, /miles|\bmi\b/i], control: /celsius|°C/i, initial: 20,
    calculate: celsius => [celsius * 1.8 + 32, 10 / 1.609344] },
  discount: { labels: [/savings|saved|discount amount/i, /^(final|discounted|sale) price$/i],
    control: /discount/i, initial: 20, calculate: discount => [discount, 100 - discount] },
};

function numericScenario(id: Id): NumericScenario | undefined {
  return Object.hasOwn(calculators, id) ? calculators[id as Calculator] : undefined;
}

async function metricValues(root: Locator, scenario: NumericScenario) {
  return Promise.all(scenario.labels.map(async label => {
    const value = metric(root, label);
    return await value.isVisible() ? numberFromText(await value.innerText()) : NaN;
  }));
}

function matches(actual: number[], expected: number[], tolerance = 0.011) {
  return expected.every((value, index) => Math.abs(actual[index] - value) < tolerance);
}

const attempts = Number(process.env.UNSLOTH_E2E_ADVANCED_REPEATS ?? 3);
if (!Number.isInteger(attempts) || attempts < 2 || attempts > 6) {
  throw new Error("UNSLOTH_E2E_ADVANCED_REPEATS must be an integer from 2 to 6.");
}

const selected = new Set((process.env.UNSLOTH_E2E_EVAL_SCENARIOS ?? "").split(",").filter(Boolean));
for (const { id, prompt } of scenarios) {
  if (selected.size && !selected.has(id)) continue;
  const count = id === "compound" || id === "mortgage" ? attempts : 1;
  for (let attempt = 1; attempt <= count; attempt++) {
    test(`local model ${id} ${attempt}`, async ({ page }, info) => {
      await openChat(page, id === "mortgage" ? "dark" : "light");
      const events: { type: string; tool_call_id: string; result?: string; is_error?: boolean }[] = [];
      await page.exposeFunction("recordOpenUiEvalEvent", (event: typeof events[number]) => {
        events.push(event);
      });
      await page.evaluate((selector) => {
        const record = (window as unknown as {
          recordOpenUiEvalEvent: (event: unknown) => Promise<void>;
        }).recordOpenUiEvalEvent;
        const fetchResponse = window.fetch.bind(window);
        window.fetch = async (...args) => {
          const response = await fetchResponse(...args);
          if (!/^(\/v1\/chat\/completions|\/api\/inference\/chat-runs\/[^/]+\/events)$/.test(
            new URL(response.url, location.href).pathname,
          ) || !response.body) return response;
          const reader = response.clone().body!.pipeThrough(new TextDecoderStream()).getReader();
          void (async () => {
            let pending = "";
            for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) {
              const lines = (pending + chunk.value).split("\n");
              pending = lines.pop() ?? "";
              for (const line of lines) {
                if (!line.startsWith("data: {")) continue;
                const message = JSON.parse(line.slice(6));
                const event = message.type === "chunk" ? message.payload : message;
                if (event?.tool_name === "render_openui" && ["tool_start", "tool_end"].includes(event.type)) {
                  await record({
                    type: event.type, tool_call_id: event.tool_call_id,
                    result: event.result, is_error: event.is_error,
                  });
                }
              }
            }
          })().catch(() => undefined);
          return response;
        };
        const start = performance.now();
        const observer = new MutationObserver(() => {
          const roots = document.querySelectorAll(selector);
          if ([...roots].some(root =>
            root.querySelector("button, input, select, [role=slider], svg[role=img], table, .unsloth-openui-metric__value"),
          )) {
            performance.mark("openui-first-meaningful");
            performance.measure("openui-time-to-ui", { start, end: "openui-first-meaningful" });
            observer.disconnect();
          }
        });
        observer.observe(document.body, { childList: true, subtree: true, attributes: true });
      }, rootSelector);

      let requests = 0;
      page.on("request", request => {
        if (isGenerationStart(request.url()) && request.method() === "POST") requests++;
      });
      const completion = page.waitForResponse(response =>
        isGenerationStream(response.url()) && response.request().method() === "POST", { timeout: 30_000 });
      await send(page, prompt);
      const response = await completion;
      const stop = page.getByRole("button", { name: "Stop generating" });
      await stop.waitFor({ state: "visible", timeout: 5000 }).catch(() => undefined);
      const timedOut = await stop.waitFor({ state: "hidden", timeout: 690_000 }).then(() => false, () => true);

      const toolCalls = new Set<string>();
      const accepted = new Set<string>();
      const rejected = new Set<string>();
      for (const event of events) {
        if (event.type === "tool_start") toolCalls.add(event.tool_call_id);
        if (event.type === "tool_end") {
          if (event.result === "OpenUI submission skipped.") continue;
          const bucket = event.is_error || /^Error:/i.test(event.result ?? "") ? rejected : accepted;
          bucket.add(event.tool_call_id);
        }
      }

      const root = page.locator(rootSelector).last();
      // Lazy chunks can commit after the generation finishes.
      if (accepted.size) await root.waitFor({ state: "visible", timeout: 5000 }).catch(() => undefined);
      const rendered = await root.isVisible();
      const diagnostics = await page.locator(".unsloth-openui-diagnostic").count()
        + await page.getByText(/interface could not be displayed|some generated values or components are unavailable/i).count();
      const scenario = numericScenario(id);
      const controls = root.locator("[role=slider], input[type=number]");
      const controlCount = rendered ? await controls.count() : 0;
      const metrics = rendered && scenario ? await metricValues(root, scenario) : [];
      let componentsComplete = false;
      if (rendered && scenario) {
        const minimum = { compound: 4, mortgage: 3, budget: 4, gpu: 3, conversion: 2, discount: 2 };
        componentsComplete = metrics.every(Number.isFinite) && controlCount >= minimum[id as Calculator];
      } else if (rendered && id === "loss") {
        const lossChart = root.locator('[data-openui-chart="line"]');
        const lineCount = await lossChart.locator("path.openui-line-chart-line").count();
        componentsComplete = lineCount >= 1 && lineCount <= 2 &&
          await lossChart.getByText(/epoch/i).first().isVisible();
      } else if (rendered && id === "lora-form") {
        componentsComplete = await root.locator("input, textarea, [role=slider], [role=combobox]").count() >= 3
          && await root.getByRole("button", { name: /apply|submit|use|generate|configure/i }).count() >= 1;
      } else if (rendered && id === "languages") {
        componentsComplete = await root.locator("table tbody tr").count() >= 3
          || await root.locator('[data-openui-chart]').count() >= 1 && await root.locator(".unsloth-openui-metric").count() >= 2;
      }

      let numericCorrect: boolean | null = scenario ? false : null;
      let reactiveCorrect: boolean | null = scenario ? false : null;
      let chartCorrect: boolean | null = id === "compound" ? false : null;
      let reactiveChartCorrect: boolean | null = id === "compound" ? false : null;
      let changedControlValue: number | null = null;
      let updatedMetrics: number[] | null = null;
      const chart = root.locator('[data-openui-chart="line"]');
      const lines = chart.locator("path.openui-line-chart-line");

      async function chartMatches(expected: number[]) {
        if (await lines.count() !== 2) return false;
        const values = await finalChartValues(page, chart).catch(() => ({} as Record<string, number>));
        const balance = Object.entries(values).find(([key]) => /balance/i.test(key))?.[1];
        const invested = Object.entries(values).find(([key]) => /contribut|invest/i.test(key))?.[1];
        return matches([balance ?? NaN, invested ?? NaN], expected.slice(0, 2).map(
          value => value >= 100_000 ? Math.floor(value / 100) * 100 : value,
        ));
      }

      if (rendered && scenario) {
        const expected = scenario.calculate(scenario.initial);
        numericCorrect = matches(metrics, expected, scenario.tolerance);
        if (id === "compound") {
          chartCorrect = await chartMatches(expected);
          componentsComplete &&= (await lines.count()) === 2 && await chart.getByText(/years/i).first().isVisible();
        }
        const requestsBefore = requests;
        const slider = numericControl(root, "slider", scenario.control);
        const spinbutton = numericControl(root, "spinbutton", scenario.control);
        let value: number | undefined;
        if (await slider.isVisible()) {
          await slider.press("ArrowRight");
          value = Number(await slider.getAttribute("aria-valuenow"));
        } else if (await spinbutton.isVisible()) {
          value = scenario.initial + 1;
          await spinbutton.fill(String(value));
          await spinbutton.press("Tab");
        }
        if (value !== undefined && Number.isFinite(value) && scenario.initial !== value) {
          changedControlValue = value;
          const updated = scenario.calculate(value);
          await expect.poll(() => metricValues(root, scenario), { timeout: 2500 })
            .not.toEqual(metrics).catch(() => undefined);
          updatedMetrics = await metricValues(root, scenario);
          reactiveCorrect = matches(updatedMetrics, updated, scenario.tolerance)
            && requestsBefore === requests;
          if (id === "compound") reactiveChartCorrect = await chartMatches(updated) && requestsBefore === requests;
        }
      }

      const result = {
        id, attempt, timedOut, httpStatus: response.status(), selectedUi: toolCalls.size > 0,
        initialBackendAccepted: [...toolCalls].length > 0 && accepted.has([...toolCalls][0]!),
        backendAccepted: accepted.size > 0, rejectedAttempts: rejected.size,
        repairAttempted: rejected.size > 0 && toolCalls.size > 1, rendered, diagnostics,
        programValid: accepted.size > 0 && rendered && diagnostics === 0,
        componentsComplete, numericCorrect, reactiveCorrect, chartCorrect, reactiveChartCorrect,
        actualMetrics: scenario ? metrics : null,
        expectedMetrics: scenario?.calculate(scenario.initial) ?? null,
        changedControlValue, updatedMetrics,
        textOnly: id === "text" ? toolCalls.size === 0 && !rendered
          && await page.locator('[data-role="assistant"]').getByText(/low.rank adaptation|LoRA/i).first().isVisible() : null,
        firstMeaningfulMs: await page.evaluate(() => {
          const elapsed = performance.getEntriesByName("openui-time-to-ui")[0]?.duration;
          return elapsed === undefined ? null : Math.round(elapsed);
        }),
      };
      const json = JSON.stringify(result);
      console.log(`OPENUI_EVAL ${json}`);
      await info.attach("result.json", { body: json, contentType: "application/json" });
      if (rendered && (id === "compound" || id === "mortgage")) {
        await root.screenshot({ path: info.outputPath(`${id}-${attempt}.png`) });
      }
      expect(response.ok()).toBe(true);
    });
  }
}
