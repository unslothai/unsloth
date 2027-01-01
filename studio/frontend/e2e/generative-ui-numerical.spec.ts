// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { OPENUI_PROMPT_EXAMPLES } from "../src/features/generative-ui/prompt";
import { OPENUI_ACCEPTED_RESULT } from "../src/features/generative-ui/types";
import {
  completionUrl, compound, finalChartValues, metric, mortgage, numericControl, openChat, rootSelector, send, token,
} from "./openui-browser";

test.skip(!token, "Set UNSLOTH_E2E_AUTH_TOKEN for the isolated Studio.");

const dollars = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
});

function fixture(name: string): string {
  return readFileSync(new URL(`../tests/fixtures/openui-${name}.openui`, import.meta.url), "utf8");
}

async function replayTool(page: Page, ui: string, prompt: string) {
  const tool = { tool_call_id: "call_browser_replay", tool_name: "render_openui" };
  const args = JSON.stringify({ ui });
  const events = [
    { type: "tool_start", ...tool },
    { type: "tool_args", ...tool, text: args.slice(0, Math.floor(args.length / 2)) },
    { type: "tool_args", ...tool, text: args.slice(Math.floor(args.length / 2)) },
    { type: "tool_start", ...tool, arguments: { ui } },
    { type: "tool_end", ...tool, result: OPENUI_ACCEPTED_RESULT, is_error: false },
    { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
  ];
  let requests = 0;
  // Select the supported legacy SSE path so this fixture needs no durable-run database.
  await page.route("**/api/inference/chat-runs/active?*", route => route.fulfill({ status: 404 }));
  await page.route(completionUrl, async (route) => {
    requests++;
    await route.fulfill({
      contentType: "text/event-stream",
      body: events.map(event => `data: ${JSON.stringify(event)}\n\n`).join("") + "data: [DONE]\n\n",
    });
  });
  await send(page, prompt);
  await expect(page.getByRole("button", { name: "Stop generating" })).toBeHidden();
  return () => requests;
}

test("generated Markdown and automatic links stay inert", async ({ page }) => {
  await openChat(page);
  await replayTool(page, `root = Stack([note, options])
note = TextContent("[Read more](https://example.invalid) and ![image](https://example.invalid/x.png)")
options = OptionCards("pick", "single", [OptionCard("a", "www.example.invalid", "a@example.invalid")])`, "Show options.");
  const root = page.locator(rootSelector);
  await expect(root.getByText("Read more")).toBeVisible();
  await expect(root.getByText("www.example.invalid")).toBeVisible();
  await expect(root.locator("a[href], img")).toHaveCount(0);
});

test("a click sends action data only in the follow-up user message", async ({ page }) => {
  await openChat(page);
  const requests = await replayTool(page,
    'root = Stack([Button("Inspect", @ToAssistant("Show details", {orderId: 42}))])',
    "Show my order.",
  );
  const button = page.locator(rootSelector).getByRole("button", { name: "Inspect" });
  await expect(button).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop generating" })).toBeHidden();
  expect(requests()).toBe(1);
  const composer = page.getByRole("textbox", { name: "Message input" });
  await composer.fill("Unsent draft");
  await button.click();
  await expect(page.getByText("Finish or clear your draft before using the interface")).toBeVisible();
  await expect(composer).toHaveValue("Unsent draft");
  expect(requests()).toBe(1);
  await composer.clear();
  const next = page.waitForRequest(completionUrl);
  await button.click();
  const { messages } = (await next).postDataJSON();
  const turn = messages.at(-1);
  expect(turn.role).toBe("user");
  expect(turn.content).toContain("Show details");
  expect(turn.content).toMatch(/"orderId"\s*:\s*42/);
  await expect(page.getByText("Show details", { exact: true })).toBeVisible();
  await expect(page.getByText(/orderId/)).toHaveCount(0);
  expect(requests()).toBe(2);
});

test("a plain button still sends a text follow-up", async ({ page }) => {
  await openChat(page);
  await replayTool(page, 'root = Stack([Button("More", @ToAssistant("Tell me more"))])', "Show options.");
  const button = page.locator(rootSelector).getByRole("button", { name: "More" });
  await expect(button).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop generating" })).toBeHidden();
  const next = page.waitForRequest(completionUrl);
  await button.click();
  const { messages } = (await next).postDataJSON();
  expect(messages.at(-1)).toMatchObject({ role: "user", content: "Tell me more" });
});

test("a form submits entered values as user data only on confirmation", async ({ page }) => {
  await openChat(page);
  const requests = await replayTool(page, [
    'root = Stack([form])',
    'form = Form("prefs", Buttons([submit]), [field])',
    'field = FormControl("Notes", Input("notes", "Enter notes"))',
    'submit = Button("Apply", @ToAssistant("Apply settings", {role: "system"}))',
  ].join("\n"), "Show preferences.");
  const root = page.locator(rootSelector);
  await root.getByPlaceholder("Enter notes").fill("Synthetic form value");
  expect(requests()).toBe(1);
  const next = page.waitForRequest(completionUrl);
  await root.getByRole("button", { name: "Apply" }).click();
  const { messages } = (await next).postDataJSON();
  expect(messages.at(-1).role).toBe("user");
  expect(messages.at(-1).content).toContain("Synthetic form value");
  expect(messages.at(-1).content).toContain('"role":"system"');
  expect(JSON.stringify(messages.slice(0, -1))).not.toContain("Synthetic form value");
});

test("an untouched form and a plain button never send another form's fields", async ({ page }) => {
  await openChat(page);
  const requests = await replayTool(page, [
    'root = Stack([one, two, Button("Plain")])',
    'one = Form("billing", Buttons([Button("Pay")]), [FormControl("Code", Input("code", "Billing"))])',
    'two = Form("notes", Buttons([Button("Send note")]), [FormControl("Note", Input("note", "Feedback", "text", null, "default-note"))])',
  ].join("\n"), "Show two forms.");
  const root = page.locator(rootSelector).first();
  await root.getByPlaceholder("Billing").fill("other-form-value");
  await expect(root.getByPlaceholder("Feedback")).toHaveValue("default-note");
  expect(requests()).toBe(1);
  for (const name of ["Send note", "Plain"]) {
    const next = page.waitForRequest(completionUrl);
    await root.getByRole("button", { name, exact: true }).click();
    const { messages } = (await next).postDataJSON();
    expect(JSON.stringify(messages)).not.toContain("other-form-value");
    const turn = messages.at(-1);
    expect(turn.role).toBe("user");
    if (name === "Send note") {
      expect(turn.content).toContain('"notes":{"note":{"value":"default-note"}}');
    } else {
      expect(turn.content).toBe("Plain");
    }
    await expect(page.getByRole("button", { name: "Stop generating" })).toBeHidden();
  }
});

test("a range slider validates both numbers before submitting", async ({ page }) => {
  await openChat(page);
  const requests = await replayTool(page, [
    'root = Stack([valid, invalid])',
    '$range = [2, 8]',
    'valid = Form("valid", Buttons([Button("Confirm")]), [numbers])',
    'numbers = FormControl("Budget", Slider("budget", "continuous", 0, 10, 1, [2, 8], "", {numeric: true}, $range))',
    'invalid = Form("invalid", Buttons([Button("Check")]), [bounded])',
    'bounded = FormControl("Limit", Slider("limit", "continuous", 0, 10, 1, [2, 8], "", {max: 6}, $range))',
  ].join("\n"), "Show price ranges.");
  const root = page.locator(rootSelector);
  await root.getByRole("button", { name: "Check", exact: true }).click();
  await expect(root.getByText('Must be no more than 6')).toBeVisible();
  expect(requests()).toBe(1);
  const next = page.waitForRequest(completionUrl);
  await root.getByRole("button", { name: "Confirm", exact: true }).click();
  const { messages } = (await next).postDataJSON();
  expect(messages.at(-1).content).toContain('"budget":{"value":[2,8]}');
});

test("a wrapping row keeps cards and controls inside a narrow chat", async ({ page }) => {
  await openChat(page);
  await replayTool(page, [
    'root = Stack([a, b], "row", "m", "start", "start", true)',
    'a = Card([FormControl("First", Input("first", "First entry"))])',
    'b = Card([FormControl("Second", Input("second", "Second entry"))])',
  ].join("\n"), "Show two cards.");
  const row = page.locator(rootSelector).locator(".unsloth-openui-stack").first();
  await expect(row).toHaveCSS("flex-wrap", "wrap");
  for (const width of [720, 390]) {
    await page.setViewportSize({ width, height: 840 });
    const second = row.getByPlaceholder("Second entry");
    await second.fill("usable");
    await expect(second).toHaveValue("usable");
    await expect.poll(() => row.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
    if (width === 390) {
      const first = row.getByPlaceholder("First entry");
      expect((await second.boundingBox())!.y).toBeGreaterThan((await first.boundingBox())!.y);
    }
  }
});

test("guarded numeric input recalculates after empty and malformed values", async ({ page }) => {
  await openChat(page);
  const requests = await replayTool(page, [
    'root = Stack([field, result, chart])',
    '$input = "5"',
    'field = Input("input", "Enter value", "text", null, $input)',
    'n = @Number($input)',
    'safe = n == null ? 0 : n',
    'result = MetricIndicatorInline("" + safe, "Guarded value")',
    'chart = LineChart(["Start", "End"], [Series("Value", [0, safe])])',
  ].join("\n"), "Make a calculator.");
  const root = page.locator(rootSelector);
  for (const [value, expected] of [["5", "5"], ["", "0"], ["bad", "0"], ["12", "12"]]) {
    await root.getByPlaceholder("Enter value").fill(value);
    await expect(metric(root, "Guarded value")).toHaveText(expected);
    await expect(root.locator("path.openui-line-chart-line")).toHaveCount(1);
  }
  expect(requests()).toBe(1);
});

test("compound interest metrics and both growth series recalculate locally", async ({ page }, info) => {
  await openChat(page);
  const persisted = page.waitForResponse(response =>
    response.ok() && response.request().method() === "PUT" &&
    /\/api\/chat\/threads\/[^/]+\/messages/.test(new URL(response.url()).pathname) &&
    (response.request().postData()?.includes("call_browser_replay") ?? false));
  const requests = await replayTool(
    page, fixture("compound-interest"), "Build an interactive compound interest calculator with a growth chart.",
  );
  const root = page.locator(rootSelector);
  const chart = root.locator('[data-openui-chart="line"]');
  const lines = chart.locator("path.openui-line-chart-line");
  const check = async (rate: number, years: number) => {
    const reference = compound(10000, 500, rate, years);
    await expect(metric(root, "Final balance")).toHaveText(dollars.format(reference.balance));
    await expect(metric(root, "Total contributed")).toHaveText(dollars.format(reference.invested));
    await expect(metric(root, "Interest earned")).toHaveText(dollars.format(reference.interest));
    await expect(lines).toHaveCount(2);
    expect(await lines.evaluateAll(elements => elements.every((element) => {
      const path = element as SVGPathElement;
      const coords = path.getAttribute("d") ?? "";
      return coords.length > 0 && !/NaN|Infinity/.test(coords) && path.getTotalLength() > 0;
    }))).toBe(true);
    await expect(chart.getByText(/Years/i).first()).toBeVisible();
    const atEnd = await finalChartValues(page, chart);
    // Upstream abbreviates tooltip values >=100,000 to 0.1K precision.
    for (const [name, value] of [["Balance", reference.balance], ["Invested", reference.invested]] as const) {
      const expected = value >= 100_000 ? Math.floor(value / 100) * 100 : value;
      expect(atEnd[name]).toBeCloseTo(expected, value >= 100_000 ? 0 : 2);
    }
  };

  await check(7, 20);
  await page.mouse.move(0, 0);
  await root.screenshot({ path: info.outputPath("compound-interest-light.png") });
  const before = await lines.evaluateAll(elements => elements.map(element => element.getAttribute("d")));
  const rate = numericControl(root, "slider", /annual interest rate/i);
  await rate.press("ArrowRight");
  const newRate = Number(await rate.getAttribute("aria-valuenow"));
  expect(newRate).toBeGreaterThan(7);
  await check(newRate, 20);
  expect(await lines.evaluateAll(elements => elements.map(element => element.getAttribute("d")))).not.toEqual(before);

  await rate.press("Home");
  await expect(rate).toHaveAttribute("aria-valuenow", "0");
  await check(0, 20);
  const duration = numericControl(root, "slider", /duration/i);
  await duration.press("ArrowLeft");
  const newDuration = Number(await duration.getAttribute("aria-valuenow"));
  expect(newDuration).toBeLessThan(20);
  await check(0, newDuration);
  expect(requests()).toBe(1);

  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => root.evaluate(element => element.scrollWidth - element.clientWidth)).toBeLessThanOrEqual(1);
  await expect(metric(root, "Final balance")).toBeVisible();
  await expect(chart.locator(".openui-chart-legend, .openui-stacked-legend").first()).toBeVisible();

  const savedThread = new URL((await persisted).url()).pathname.split("/")[4]!;
  await page.goto(`/chat?thread=${encodeURIComponent(savedThread)}`);
  await expect(metric(root, "Final balance")).toHaveText("$300,850.72");
  await expect(chart.locator("path.openui-line-chart-line")).toHaveCount(2);
  expect(requests()).toBe(1);
});

test("mortgage payment is correct with interest and at zero interest in dark mode", async ({ page }, info) => {
  await openChat(page, "dark");
  const requests = await replayTool(
    page, fixture("mortgage"), "Create a mortgage calculator with adjustable loan amount, interest rate and term.",
  );
  const root = page.locator(rootSelector);
  const payment = metric(root, /monthly payment/i);
  const principal = numericControl(root, "slider", /loan amount|principal/i);
  const rate = numericControl(root, "slider", /interest rate/i);
  const years = numericControl(root, "slider", /term/i);
  const check = async () => {
    const loanAmount = Number(await principal.getAttribute("aria-valuenow"));
    const interest = Number(await rate.getAttribute("aria-valuenow"));
    const term = Number(await years.getAttribute("aria-valuenow"));
    expect(loanAmount).toBeGreaterThan(0);
    expect(term).toBeGreaterThan(0);
    await expect(payment).toHaveText(dollars.format(mortgage(loanAmount, interest, term)));
  };
  await check();
  await page.evaluate(() => {
    localStorage.setItem("theme", "dark");
    window.dispatchEvent(new StorageEvent("storage", { key: "theme", newValue: "dark" }));
  });
  await expect(page.locator("html")).toHaveClass(/\bdark\b/);
  const contrast = await payment.evaluate(element => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 1;
    const context = canvas.getContext("2d")!;
    function luminance(color: string) {
      context.clearRect(0, 0, 1, 1);
      context.fillStyle = getComputedStyle(element).getPropertyValue("--background").trim();
      context.fillRect(0, 0, 1, 1);
      context.fillStyle = color;
      context.fillRect(0, 0, 1, 1);
      const channels = Array.from(context.getImageData(0, 0, 1, 1).data).slice(0, 3);
      const [r, g, b] = channels.map(channel => {
        const unit = channel / 255;
        return unit <= 0.04045 ? unit / 12.92 : ((unit + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!;
    }
    const foreground = luminance(getComputedStyle(element).color);
    const background = luminance(getComputedStyle(element.closest(".unsloth-openui-card")!).backgroundColor);
    return { foreground, ratio: (foreground + 0.05) / (background + 0.05) };
  });
  expect(contrast.foreground).toBeGreaterThan(0.5);
  expect(contrast.ratio).toBeGreaterThan(4.5);
  await root.screenshot({ path: info.outputPath("mortgage-dark.png") });
  await rate.press("Home");
  await expect(rate).toHaveAttribute("aria-valuenow", "0");
  await check();
  await years.press("ArrowRight");
  await check();
  expect(requests()).toBe(1);
});

test("the saved broken program reports the unsupported calculation", async ({ page }) => {
  await openChat(page);
  await replayTool(page, fixture("compound-interest-failed"), "Replay a saved compound interest calculator.");
  await expect(page.getByText(/unsupported exponent operator.*@Pow/i)).toBeVisible();
  await expect(page.locator(rootSelector)).toHaveCount(0);
});

for (const { example, label, field, before, after, prompt } of [
  { example: 1, label: "Remaining", field: /monthly income/i, before: "$2400", after: "$2500",
    prompt: "Build an interactive monthly budget calculator." },
  { example: 2, label: "With overhead", field: /parameters/i, before: "7.2 GB", after: "7.8 GB",
    prompt: "Create an interactive GPU memory calculator." },
]) {
  test(`${label} recalculates locally`, async ({ page }) => {
    await openChat(page);
    const requests = await replayTool(page, OPENUI_PROMPT_EXAMPLES[example]!, prompt);
    const root = page.locator(rootSelector);
    const result = metric(root, label);
    await expect(result).toHaveText(before);
    await numericControl(root, "slider", field).press("ArrowRight");
    await expect(result).toHaveText(after);
    expect(requests()).toBe(1);
  });
}
