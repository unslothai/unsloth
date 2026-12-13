// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import test from "node:test";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const options = { cwd: process.cwd(), timeout: 90_000, maxBuffer: 1_000_000 };

const TRANSFORM = String.raw`
import { createServer } from "vite";
const server = await createServer({
  appType: "custom",
  logLevel: "silent",
  server: { middlewareMode: true },
});
try {
  const result = await server.transformRequest("/src/lib/utils.ts");
  console.log(JSON.stringify({
    cacheDir: server.config.cacheDir,
    hmr: server.config.server.hmr,
    ws: server.config.server.ws,
    watch: server.config.server.watch,
    noDiscovery: server.config.optimizeDeps.noDiscovery,
    transformed: Boolean(result?.code),
  }));
} finally {
  await server.close();
}
`;

test("parallel test workers transform modules without sharing Vite caches or HMR listeners", async () => {
  const env = { ...process.env };
  delete env.VITE_TEST_CACHE_DIR;
  const workers = await Promise.all(
    [0, 1].map(() =>
      execFileAsync(
        process.execPath,
        ["--input-type=module", "--eval", TRANSFORM],
        { ...options, env },
      ),
    ),
  );
  const results = workers.map(({ stdout, stderr }) => {
    assert.doesNotMatch(stderr, /WebSocket server error|EADDRINUSE|ENOENT/);
    return JSON.parse(stdout);
  });
  assert.notEqual(results[0].cacheDir, results[1].cacheDir);
  for (const result of results) {
    assert.equal(result.hmr, false);
    assert.equal(result.ws, false);
    assert.equal(result.watch, null);
    assert.equal(result.noDiscovery, true);
    assert.equal(result.transformed, true);
  }
});

test("normal development keeps dependency discovery and HMR enabled", async () => {
  const env = { ...process.env };
  delete env.NODE_TEST_CONTEXT;
  delete env.VITE_TEST_CACHE_DIR;
  const { stdout } = await execFileAsync(
    process.execPath,
    [
      "--input-type=module",
      "--eval",
      String.raw`
    import { resolveConfig } from "vite";
    const config = await resolveConfig({ logLevel: "silent" }, "serve");
    console.log(JSON.stringify({
      cacheDir: config.cacheDir,
      hmr: config.server.hmr !== false,
      ws: config.server.ws !== false,
      watch: config.server.watch !== null,
      noDiscovery: config.optimizeDeps.noDiscovery,
      includesScroll: config.optimizeDeps.include.includes("react-remove-scroll/UI"),
    }));
  `,
    ],
    { ...options, env },
  );
  const result = JSON.parse(stdout);
  assert.match(result.cacheDir.replaceAll("\\", "/"), /node_modules\/\.vite$/);
  assert.equal(result.hmr, true);
  assert.equal(result.ws, true);
  assert.equal(result.watch, true);
  assert.equal(result.noDiscovery, false);
  assert.equal(result.includesScroll, true);
});
