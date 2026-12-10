// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { defineConfig } from "@playwright/test";
import { generationTimeout } from "./e2e/openui-browser";

/**
 * Browser end-to-end checks for Generative UI. They drive a real Unsloth Studio
 * instance and a real local model: ASCII art, Markdown tables and fenced code
 * blocks never count as a pass, only the rendered OpenUI components do.
 *
 *   npm run build
 *   UNSLOTH_E2E_AUTH_TOKEN=... \
 *   UNSLOTH_E2E_MODEL=external::<provider>::<model> \
 *   npm run test:e2e:generative-ui
 *
 * UNSLOTH_E2E_BASE_URL defaults to http://127.0.0.1:8889.
 * UNSLOTH_E2E_CHANNEL picks an installed browser channel (msedge by default).
 */
export default defineConfig({
  testDir: "./e2e",
  // The per-test ceiling tracks the generation budget plus room for the
  // post-generation rendering assertions; deterministic specs finish in seconds.
  timeout: generationTimeout + 90_000,
  expect: { timeout: 90_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: process.env.UNSLOTH_E2E_BASE_URL ?? "http://127.0.0.1:8889",
    headless: true,
    viewport: { width: 1400, height: 1000 },
    channel: process.env.UNSLOTH_E2E_CHANNEL ?? "msedge",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
});
