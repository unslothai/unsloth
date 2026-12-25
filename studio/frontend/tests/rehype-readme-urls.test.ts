// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { resolveReadmeUrl } from "../src/features/hub/lib/rehype-readme-urls.ts";

const HF_BASE = "https://huggingface.co/unsloth/flint-GGUF/resolve/main/";
const PROXY_BASE =
  "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/";
const PROXY_DATASET_BASE =
  "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/datasets/org/ds/resolve/main/";
const MODELSCOPE_BASE =
  "http://localhost:8888/api/hub/modelscope/unsloth/Qwen3-8B-GGUF/resolve/main/";
const SUBPATH_MIRROR_BASE =
  "https://mirror.corp.internal/hf/unsloth/Qwen3-8B-GGUF/resolve/main/";

test("root-relative README URLs keep proxy, ModelScope, and subpath mirror prefixes", () => {
  assert.equal(
    resolveReadmeUrl(
      "/unsloth/Qwen3-8B-GGUF/resolve/main/assets/plot.png",
      PROXY_BASE,
      true,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/assets/plot.png",
  );
  assert.equal(
    resolveReadmeUrl("/unsloth/Qwen3-8B-GGUF", MODELSCOPE_BASE, false),
    "http://localhost:8888/api/hub/modelscope/unsloth/Qwen3-8B-GGUF",
  );
  assert.equal(
    resolveReadmeUrl(
      "/datasets/org/ds/resolve/main/chart.png",
      PROXY_DATASET_BASE,
      true,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/datasets/org/ds/resolve/main/chart.png",
  );
  assert.equal(
    resolveReadmeUrl(
      "/unsloth/Qwen3-8B-GGUF/resolve/main/logo.png",
      SUBPATH_MIRROR_BASE,
      true,
    ),
    "https://mirror.corp.internal/hf/unsloth/Qwen3-8B-GGUF/resolve/main/logo.png",
  );
});

test("dot-segment traversal cannot escape the Hub proxy or ModelScope mount prefix", () => {
  assert.equal(
    resolveReadmeUrl("/../api/settings", PROXY_BASE, true),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/api/settings",
  );
  assert.equal(
    resolveReadmeUrl("../../../../../../api/settings", PROXY_BASE, true),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/api/settings",
  );
  assert.equal(
    resolveReadmeUrl(
      "/api/hub/proxy/a1b2c3d4e5f6/../../../../api/settings",
      PROXY_BASE,
      true,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/api/settings",
  );
});

test("blob media URLs rewrite to resolve under proxy, ModelScope, and subpath mirror mounts", () => {
  assert.equal(
    resolveReadmeUrl(
      "/unsloth/Qwen3-8B-GGUF/blob/main/assets/x.png",
      PROXY_BASE,
      true,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/assets/x.png",
  );
  assert.equal(
    resolveReadmeUrl(
      "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/blob/main/assets/x.png",
      PROXY_BASE,
      true,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/assets/x.png",
  );
  assert.equal(
    resolveReadmeUrl(
      "https://mirror.corp.internal/hf/datasets/org/ds/blob/main/x.png",
      SUBPATH_MIRROR_BASE,
      true,
    ),
    "https://mirror.corp.internal/hf/datasets/org/ds/resolve/main/x.png",
  );
  // Links keep /blob/ rather than rewriting to /resolve/.
  assert.equal(
    resolveReadmeUrl(
      "/unsloth/Qwen3-8B-GGUF/blob/main/config.json",
      PROXY_BASE,
      false,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/blob/main/config.json",
  );
});

test("already-prefixed, protocol-relative, default HF, and unsafe URLs stay well-behaved", () => {
  assert.equal(
    resolveReadmeUrl(
      "/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/a.png",
      PROXY_BASE,
      true,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/a.png",
  );
  assert.equal(
    resolveReadmeUrl("//cdn.example.com/img.png", PROXY_BASE, true),
    "http://cdn.example.com/img.png",
  );
  assert.equal(
    resolveReadmeUrl(
      "https://huggingface.co/o/r/blob/main/x.png",
      HF_BASE,
      true,
    ),
    "https://huggingface.co/o/r/resolve/main/x.png",
  );
  assert.equal(
    resolveReadmeUrl("javascript:alert(1)", PROXY_BASE, false),
    "javascript:alert(1)",
  );
  assert.equal(
    resolveReadmeUrl("java\tscript:alert(1)", PROXY_BASE, false),
    "java\tscript:alert(1)",
  );
  assert.equal(
    resolveReadmeUrl("\u0001javascript:alert(1)", PROXY_BASE, false),
    "\u0001javascript:alert(1)",
  );
  assert.equal(
    resolveReadmeUrl("\u0001https://cdn.example.com/img.png", PROXY_BASE, true),
    "https://cdn.example.com/img.png",
  );
  assert.equal(
    resolveReadmeUrl("/\\cdn.example.com/img.png", PROXY_BASE, true),
    "http://cdn.example.com/img.png",
  );
  assert.equal(
    resolveReadmeUrl("\\\\cdn.example.com/img.png", PROXY_BASE, true),
    "http://cdn.example.com/img.png",
  );
  assert.equal(
    resolveReadmeUrl("data:image/png;base64,AA==", PROXY_BASE, true),
    "data:image/png;base64,AA==",
  );
  assert.equal(
    resolveReadmeUrl("mailto:team@example.com", PROXY_BASE, false),
    "mailto:team@example.com",
  );
  assert.equal(
    resolveReadmeUrl("#usage", PROXY_BASE, false),
    "#usage",
  );
  assert.equal(
    resolveReadmeUrl(
      "/api/hub/proxy/a1b2c3d4e5f6?dl=1",
      PROXY_BASE,
      false,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6?dl=1",
  );
  assert.equal(
    resolveReadmeUrl(
      "/./api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/a.png",
      PROXY_BASE,
      true,
    ),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/a.png",
  );
  assert.equal(
    resolveReadmeUrl("assets/plot.png?raw=1#top", PROXY_BASE, true),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/assets/plot.png?raw=1#top",
  );
  assert.equal(
    resolveReadmeUrl("assets/plot.png", PROXY_BASE.slice(0, -1), true),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/unsloth/Qwen3-8B-GGUF/resolve/main/assets/plot.png",
  );
  // A model repo whose owner is literally named "datasets" keeps the full proxy prefix.
  const datasetsOwnerBase =
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/datasets/my-model/resolve/main/";
  assert.equal(
    resolveReadmeUrl("/datasets/my-model/resolve/main/a.png", datasetsOwnerBase, true),
    "http://localhost:8888/api/hub/proxy/a1b2c3d4e5f6/datasets/my-model/resolve/main/a.png",
  );
  // A subpath mirror whose mount name matches the repo owner still attaches the mount on relative URLs.
  const matchingMountBase =
    "https://mirror.example/unsloth/unsloth/Qwen3-8B/resolve/main/";
  assert.equal(
    resolveReadmeUrl("assets/plot.png", matchingMountBase, true),
    "https://mirror.example/unsloth/unsloth/Qwen3-8B/resolve/main/assets/plot.png",
  );
  assert.equal(
    resolveReadmeUrl("../other/plot.png", matchingMountBase, true),
    "https://mirror.example/unsloth/unsloth/Qwen3-8B/resolve/other/plot.png",
  );
});
