// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { expect, test, type Page } from "@playwright/test";
import { generationTimeout } from "./openui-browser";

const TOKEN = process.env.UNSLOTH_E2E_AUTH_TOKEN ?? "";
const MODEL =
  process.env.UNSLOTH_E2E_MODEL ?? "external::00e5421ff523403e::qwen4";

test.skip(
  !TOKEN,
  "Set UNSLOTH_E2E_AUTH_TOKEN and point UNSLOTH_E2E_BASE_URL at a running Studio.",
);

async function openChat(
  page: Page,
  theme: "light" | "dark" | "system" = "light",
) {
  await page.addInitScript(
    ([token, model, selectedTheme]) => {
      localStorage.setItem("unsloth_auth_token", token);
      localStorage.setItem("unsloth_chat_last_external_checkpoint", model);
      localStorage.setItem("theme", selectedTheme);
      localStorage.setItem(
        "unsloth_chat_preferences",
        JSON.stringify({
          state: { generativeUi: "auto", sendShortcut: "enter" },
          version: 1,
        }),
      );
    },
    [TOKEN, MODEL, theme],
  );
  await page.goto("/chat");
  await expect(page.getByRole("textbox", { name: "Message input" })).toBeVisible();
}

async function send(page: Page, prompt: string) {
  const composer = page.getByRole("textbox", { name: "Message input" });
  await composer.fill(prompt);
  await composer.press("Enter");
}

function root(page: Page) {
  return page.locator("[data-generative-ui-root]").first();
}

test("budget calculator: results first, unique labels, reactive updates", async ({
  page,
}) => {
  await openChat(page);
  let requests = 0;
  page.on("request", (request) => {
    if (request.url().includes("/v1/chat/completions")) requests += 1;
  });

  await send(
    page,
    "Create an interactive monthly budget calculator with adjustable income and expenses.",
  );
  const ui = root(page);
  await expect(ui).toBeVisible({ timeout: generationTimeout });
  await expect(ui.getByRole("slider").first()).toBeVisible();

  const labels = (await ui.locator(".openui-label").allInnerTexts())
    .map((label) => label.trim())
    .filter(Boolean);
  expect(labels.length).toBeGreaterThanOrEqual(2);
  expect(new Set(labels).size).toBe(labels.length);

  const metric = ui.locator(".unsloth-openui-metric__value").first();
  if ((await metric.count()) > 0) {
    const metricBox = await metric.boundingBox();
    const sliderBox = await ui.getByRole("slider").first().boundingBox();
    expect(metricBox!.y).toBeLessThan(sliderBox!.y);
  }

  const before = await ui.innerText();
  const requestsBefore = requests;
  const slider = ui.getByRole("slider").first();
  await slider.focus();
  await slider.press("ArrowRight");
  await page.waitForTimeout(400);
  expect(await ui.innerText()).not.toEqual(before);
  expect(requests).toEqual(requestsBefore);

  await page.screenshot({
    path: "e2e/artifacts/after-budget-light.png",
    fullPage: true,
  });

  await page.setViewportSize({ width: 420, height: 900 });
  await page.waitForTimeout(300);
  const overflow = await ui.evaluate(
    (element) => element.scrollWidth - element.clientWidth,
  );
  expect(overflow).toBeLessThanOrEqual(1);
  await page.screenshot({
    path: "e2e/artifacts/after-budget-narrow.png",
    fullPage: true,
  });
});

test("GPU comparison: chart plus calculator, readable in dark mode", async ({
  page,
}) => {
  await openChat(page);
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("button", { name: "Appearance", exact: true }).click();
  await dialog.getByRole("button", { name: "Dark", exact: true }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await send(
    page,
    "Compare GPU memory requirements for 7B, 14B, 32B and 70B models using charts and an interactive calculator.",
  );
  const ui = root(page);
  await expect(ui).toBeVisible({ timeout: generationTimeout });
  await expect(ui.locator("svg").first()).toBeVisible();
  await expect(ui.getByRole("slider").first()).toBeVisible();
  await expect(ui.getByText(/GB/i).first()).toBeVisible();
  await page.screenshot({
    path: "e2e/artifacts/after-gpu-dark.png",
    fullPage: true,
  });
});

test("language dashboard renders a native comparison", async ({ page }) => {
  await openChat(page);
  await send(page, "Create a dashboard comparing Python, JavaScript, Rust, Go and C++.");
  const ui = root(page);
  await expect(ui).toBeVisible({ timeout: generationTimeout });
  await expect(ui.getByText("Python", { exact: false }).first()).toBeVisible();
  await expect(ui.getByText("Rust", { exact: false }).first()).toBeVisible();
  const chart = ui.locator("svg").first();
  const table = ui.locator("table").first();
  expect((await chart.count()) + (await table.count())).toBeGreaterThan(0);
  await page.screenshot({
    path: "e2e/artifacts/after-dashboard.png",
    fullPage: true,
  });
});

test("LoRA configuration form renders fields and an explicit action", async ({
  page,
}) => {
  await openChat(page);
  await send(page, "Create an interactive form to help me configure LoRA training.");
  const ui = root(page);
  await expect(ui).toBeVisible({ timeout: generationTimeout });
  await expect(ui.locator(".openui-label").first()).toBeVisible();
  await expect(ui.getByRole("button").first()).toBeVisible();
  await page.screenshot({
    path: "e2e/artifacts/after-lora-form.png",
    fullPage: true,
  });
});

test("training loss is a real line chart", async ({ page }) => {
  await openChat(page);
  await send(page, "Visualize sample training loss over ten epochs.");
  const ui = root(page);
  await expect(ui).toBeVisible({ timeout: generationTimeout });
  await expect(ui.locator("svg").first()).toBeVisible();
  expect(await ui.locator("svg path, svg rect").count()).toBeGreaterThan(0);
  await page.screenshot({
    path: "e2e/artifacts/after-training-loss.png",
    fullPage: true,
  });
});

test("an ordinary LoRA explanation stays Markdown", async ({ page }) => {
  await openChat(page);
  await send(page, "Explain what LoRA is.");
  await expect(page.getByText(/low-rank adaptation/i).first()).toBeVisible({
    timeout: generationTimeout,
  });
  await page.waitForTimeout(1500);
  await expect(page.locator("[data-generative-ui-root]")).toHaveCount(0);
});
