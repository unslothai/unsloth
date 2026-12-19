// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { expect, type Locator, type Page } from "@playwright/test";

export const token = process.env.UNSLOTH_E2E_AUTH_TOKEN ?? "";
const model = process.env.UNSLOTH_E2E_MODEL ?? "external::00e5421ff523403e::qwen4";

// Only waits on live model generation use this budget; rendering, numerical and
// interaction assertions keep the fast default timeouts so a product defect
// still fails quickly. Raise it for slow local servers, as the model-eval
// harness does: UNSLOTH_E2E_GENERATION_TIMEOUT_MS=600000 npm run test:e2e:generative-ui
export const generationTimeout = Number(
  process.env.UNSLOTH_E2E_GENERATION_TIMEOUT_MS ?? 120_000,
);
if (!Number.isInteger(generationTimeout) || generationTimeout < 120_000) {
  throw new Error(
    "UNSLOTH_E2E_GENERATION_TIMEOUT_MS must be an integer of at least 120000.",
  );
}

export const completionUrl = "**/v1/chat/completions";
export const rootSelector = "[data-generative-ui-root]";
export const isGenerationStart = (url: string) =>
  ["/v1/chat/completions", "/api/inference/chat-runs"].includes(new URL(url).pathname);
export const isGenerationStream = (url: string) =>
  /^(\/v1\/chat\/completions|\/api\/inference\/chat-runs\/[^/]+\/events)$/.test(new URL(url).pathname);

const baseURL = process.env.UNSLOTH_E2E_BASE_URL ?? "http://127.0.0.1:8889";

// The app syncs a saved profile theme over localStorage, so a fixture that only
// writes localStorage is dark or light depending on the test home. Set the saved
// theme first; the tests then assert the same theme they requested.
async function setSavedTheme(page: Page, theme: "light" | "dark") {
  const headers = { Authorization: `Bearer ${token}` };
  const current = await page.request.get(`${baseURL}/api/settings/personalization`, { headers });
  if (!current.ok()) return;
  const profile = (await current.json()) as { appearance?: { theme?: string } };
  if (!profile.appearance || profile.appearance.theme === theme) return;
  profile.appearance.theme = theme;
  const saved = await page.request.put(`${baseURL}/api/settings/personalization`, {
    headers,
    data: profile,
  });
  expect(saved.ok(), `save the test theme (${saved.status()})`).toBe(true);
}

export async function openChat(page: Page, theme: "light" | "dark" = "light") {
  await setSavedTheme(page, theme);
  await page.addInitScript(([token, model, theme, reasoning]) => {
    localStorage.setItem("unsloth_auth_token", token);
    localStorage.setItem("unsloth_chat_last_external_checkpoint", model);
    localStorage.setItem("theme", theme);
    if (reasoning === "off") localStorage.setItem("unsloth_chat_reasoning_enabled", "false");
    localStorage.setItem("unsloth_chat_preferences", JSON.stringify({
      state: { generativeUi: "auto", sendShortcut: "enter" },
      version: 1,
    }));
  }, [token, model, theme, process.env.UNSLOTH_E2E_REASONING ?? "default"]);
  await page.goto("/chat");
  await expect(page.getByRole("textbox", { name: "Message input" })).toBeVisible();
  await expect(page.locator("html")).toHaveClass(new RegExp(`\\b${theme}\\b`));
}

export async function send(page: Page, prompt: string) {
  const composer = page.getByRole("textbox", { name: "Message input" });
  await composer.fill(prompt);
  await composer.press("Enter");
}

export function compound(principal: number, monthly: number, rate: number, years: number) {
  let balance = principal;
  for (let month = 0; month < 12 * years; month++) {
    balance += balance * rate / 1200 + monthly;
  }
  const invested = principal + monthly * years * 12;
  return { balance, invested, interest: balance - invested };
}

export function mortgage(principal: number, rate: number, years: number) {
  // Find the payment that pays off the loan by simulating monthly accrual.
  let lower = 0;
  let upper = principal * (1 + rate / 1200);
  for (let attempt = 0; attempt < 64; attempt++) {
    const payment = (lower + upper) / 2;
    let outstanding = principal;
    for (let month = 0; month < 12 * years; month++) {
      outstanding += outstanding * rate / 1200 - payment;
    }
    if (outstanding > 0) lower = payment;
    else upper = payment;
  }
  return (lower + upper) / 2;
}

export function metric(root: Locator, label: string | RegExp) {
  return root.locator(".unsloth-openui-metric")
    .filter({ has: root.page().getByText(label, { exact: typeof label === "string" }) })
    .locator(".unsloth-openui-metric__value").first();
}

export function numericControl(root: Locator, role: "slider" | "spinbutton", label: RegExp) {
  const named = root.getByRole(role, { name: label });
  const field = root.locator(".openui-form-control").filter({ has: root.page().getByText(label) });
  return named.or(field.getByRole(role)).first();
}

export function numberFromText(text: string) {
  const match = /-?\d[\d,]*(?:\.\d+)?\s*[KMBT]?/.exec(text);
  if (!match) return NaN;
  const scale = { K: 1e3, M: 1e6, B: 1e9, T: 1e12 };
  const unit = match[0].trim().at(-1) as keyof typeof scale;
  return Number(match[0].replace(/[^0-9.-]/g, "")) * (scale[unit] ?? 1);
}

export async function finalChartValues(page: Page, chart: Locator) {
  const line = chart.locator("path.openui-line-chart-line").first();
  await line.scrollIntoViewIfNeeded();
  const point = await line.evaluate((element: SVGPathElement) => {
    const end = element.getPointAtLength(element.getTotalLength());
    const screen = end.matrixTransform(element.getScreenCTM()!);
    const svg = element.ownerSVGElement!.getBoundingClientRect();
    return { x: Math.min(screen.x - 1, svg.right - 1), y: svg.top + svg.height / 2 };
  });
  await page.mouse.move(point.x, point.y);
  const tooltip = page.locator(".openui-chart-tooltip");
  await expect(tooltip).toBeVisible({ timeout: 3000 });
  const items = await tooltip.locator(".openui-chart-tooltip-content-item").evaluateAll(elements =>
    elements.map(element => [
      element.querySelector(".openui-chart-tooltip-content-label")?.textContent ?? "",
      element.querySelector(".openui-chart-tooltip-content-value")?.textContent ?? "",
    ]),
  );
  return Object.fromEntries(items.map(([name, value]) => [name, numberFromText(value)]));
}
