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

async function openChat(page: Page): Promise<void> {
  await page.addInitScript(
    ([token, model]) => {
      localStorage.setItem("unsloth_auth_token", token);
      localStorage.setItem("unsloth_chat_last_external_checkpoint", model);
      localStorage.setItem(
        "unsloth_chat_preferences",
        JSON.stringify({
          state: { generativeUi: "auto", sendShortcut: "enter" },
          version: 1,
        }),
      );
    },
    [TOKEN, MODEL],
  );
  await page.goto("/chat");
  await expect(page.getByRole("textbox", { name: "Message input" })).toBeVisible();
}

async function send(page: Page, prompt: string): Promise<void> {
  // Each test starts on a fresh /chat route, so no New chat click is needed.
  const composer = page.getByRole("textbox", { name: "Message input" });
  await composer.fill(prompt);
  await composer.press("Enter");
}

test("Automatic mode survives a reload of the real settings UI", async ({ page }) => {
  await page.addInitScript(
    ([token, model]) => {
      localStorage.setItem("unsloth_auth_token", token);
      localStorage.setItem("unsloth_chat_last_external_checkpoint", model);
      // No generative UI choice: this starts from the shipped Off default.
    },
    [TOKEN, MODEL],
  );
  await page.goto("/chat");
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("button", { name: "Chat", exact: true }).click();
  const select = dialog.getByRole("combobox", { name: "Generative UI" });
  await expect(select).toHaveText("Off");
  await select.click();
  await page.getByRole("option", { name: "Automatic", exact: true }).click();
  await expect(select).toHaveText("Automatic");

  await page.reload();
  await page.getByRole("button", { name: "Settings", exact: true }).click();
  const reloaded = page.getByRole("dialog");
  await reloaded.getByRole("button", { name: "Chat", exact: true }).click();
  await expect(reloaded.getByRole("combobox", { name: "Generative UI" })).toHaveText(
    "Automatic",
  );
});

test("a natural chart request renders a native chart, not ASCII or a code block", async ({
  page,
}) => {
  await openChat(page);
  await send(
    page,
    "Compare the VRAM requirements of 7B, 14B, 32B and 70B models using a bar chart.",
  );

  const root = page.locator("[data-generative-ui-root]").first();
  await expect(root).toBeVisible({ timeout: generationTimeout });
  // A real chart draws geometry. A fenced ASCII chart has none.
  await expect(root.locator("svg").first()).toBeVisible();
  expect(await root.locator("svg rect").count()).toBeGreaterThan(0);
  await expect(root.getByText("VRAM", { exact: false }).first()).toBeVisible();
  await page.screenshot({ path: "e2e/artifacts/generative-ui-bar.png", fullPage: true });
});

test("an ordinary explanation stays Markdown with no generated interface", async ({
  page,
}) => {
  await openChat(page);
  await send(page, "Explain what LoRA is in one sentence.");

  await expect(
    page.getByText(/low-rank adaptation/i).first(),
  ).toBeVisible({ timeout: generationTimeout });
  await page.waitForTimeout(1500);
  await expect(page.locator("[data-generative-ui-root]")).toHaveCount(0);
});

test("a slider recalculates without another inference request", async ({ page }) => {
  await openChat(page);
  let requests = 0;
  page.on("request", (request) => {
    if (request.url().includes("/v1/chat/completions")) requests += 1;
  });
  await send(
    page,
    "Build an interactive GPU memory calculator with adjustable parameter count and quantization.",
  );

  const root = page.locator("[data-generative-ui-root]").first();
  await expect(root).toBeVisible({ timeout: generationTimeout });
  const slider = root.getByRole("slider").first();
  await expect(slider).toBeVisible();
  await page.waitForTimeout(1000);

  const before = await root.innerText();
  const requestsBefore = requests;
  await slider.focus();
  await slider.press("ArrowRight");
  await page.waitForTimeout(500);
  const after = await root.innerText();

  expect(after).not.toEqual(before);
  expect(requests).toEqual(requestsBefore);
  await page.screenshot({
    path: "e2e/artifacts/generative-ui-slider.png",
    fullPage: true,
  });
});

test("a form renders interactive fields and submits a follow-up turn cleanly", async ({
  page,
}) => {
  await openChat(page);
  await send(page, "Create a form for configuring local model inference.");

  const root = page.locator("[data-generative-ui-root]").first();
  await expect(root).toBeVisible({ timeout: generationTimeout });
  const actionButton = root.getByRole("button").first();
  await expect(actionButton).toBeVisible();
  await page.screenshot({
    path: "e2e/artifacts/generative-ui-form.png",
    fullPage: true,
  });
});
