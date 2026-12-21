// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { formatAboutDiagnostics } from "../src/features/settings/lib/about-diagnostics.ts";

test("formats the full About diagnostics snapshot", () => {
  const text = formatAboutDiagnostics({
    studioVersion: "2026.1.0",
    packageVersion: "1.4.0",
    desktopAppVersion: { status: "ready", version: "2.0.1" },
    hardware: {
      gpus: [
        { name: "RTX 4090", vramTotalGb: 24 },
        { name: "Radeon 780M", vramTotalGb: 16, sharedMemory: true },
      ],
      torch: "2.5.1",
      transformers: "4.50.0",
      cuda: "12.8",
      rocm: null,
      xpu: null,
      mlx: "0.25.0",
      llamaCpp: "b7000",
      audioCpp: "a2",
    },
    llamaStatus: {
      llama: { installed_tag: "b6999" },
      whisper: { installed_tag: "w1.2" },
      audio: { installed_tag: "a9" },
    },
    npuStatus: {
      hardware: { present: true },
      versions: { fastflowlm: "1.0.12", lemonade: "2.0.0" },
    },
    system: {
      status: "ready",
      platform: "macOS 15.2",
      device_backend: "cuda",
      python_version: "3.13.1",
      ml_packages: { torch: "2.4.0", transformers: "4.49.0" },
    },
  });

  assert.equal(
    text,
    [
      "Unsloth: 2.0.1",
      "Package: 1.4.0",
      "Backend Version: 2026.1.0",
      "Unsloth optimized llama.cpp: b7000",
      "whisper.cpp: w1.2",
      "audio.cpp: a2",
      "MLX: 0.25.0",
      "FastFlowLM: v1.0.12",
      "Lemonade: v2.0.0",
      "OS: macOS 15.2",
      "Backend: CUDA",
      "GPU: RTX 4090 (24 GiB)",
      "GPU: Radeon 780M (16 GiB, integrated)",
      "CUDA: 12.8",
      "Python: 3.13.1",
      "Torch: 2.5.1",
      "Transformers: 4.50.0",
    ].join("\n"),
  );
});

test("keeps the desktop Unsloth line when copying before a version is available", () => {
  const backend = { studioVersion: "v0.1.926-beta", packageVersion: "2026.11.13" };
  for (const [status, label] of [
    ["loading", "Loading"],
    ["unavailable", "Unavailable"],
  ] as const) {
    assert.equal(
      formatAboutDiagnostics({ ...backend, desktopAppVersion: { status } }),
      `Unsloth: ${label}\nPackage: 2026.11.13\nBackend Version: v0.1.926-beta`,
    );
  }
});

test("omits missing and empty fields", () => {
  const text = formatAboutDiagnostics({
    studioVersion: "dev",
    packageVersion: null,
    hardware: {
      gpus: [],
      torch: null,
      transformers: "",
      llamaCpp: "b7000",
    },
    llamaStatus: {
      llama: { installed_tag: null },
      whisper: null,
      audio: null,
    },
    npuStatus: {
      hardware: { present: false },
      versions: { fastflowlm: "1.0.12", lemonade: null },
    },
    system: {
      status: "ready",
      platform: "",
      device_backend: "cpu",
      python_version: "3.13.1",
      ml_packages: {},
    },
  });

  assert.equal(
    text,
    ["Unsloth: dev", "Unsloth optimized llama.cpp: b7000", "Backend: CPU", "Python: 3.13.1"].join(
      "\n",
    ),
  );
  assert.equal(formatAboutDiagnostics({}), "");
});

test("uses engine status fallbacks and environment package versions", () => {
  const text = formatAboutDiagnostics({
    hardware: { gpus: [{ name: "Arc", vramTotalGb: null }], xpu: "2025.1" },
    llamaStatus: {
      llama: { installed_tag: "b7000" },
      whisper: { installed_tag: "w1.2" },
      audio: { installed_tag: "a9" },
    },
    system: {
      status: "ready",
      platform: "Linux",
      device_backend: "xpu",
      python_version: "3.12.0",
      ml_packages: { torch: "2.6.0", transformers: "4.51.0" },
    },
  });

  assert.equal(
    text,
    [
      "Unsloth optimized llama.cpp: b7000",
      "whisper.cpp: w1.2",
      "audio.cpp: a9",
      "OS: Linux",
      "Backend: XPU",
      "GPU: Arc",
      "XPU: 2025.1",
      "Python: 3.12.0",
      "Torch: 2.6.0",
      "Transformers: 4.51.0",
    ].join("\n"),
  );
});

test("drops a system reading that has not landed", () => {
  const placeholder = {
    platform: "Unknown",
    device_backend: "cpu",
    python_version: "Unknown",
    ml_packages: {},
  };
  for (const status of ["pending", "unavailable", undefined]) {
    assert.equal(
      formatAboutDiagnostics({
        studioVersion: "dev",
        system: { ...placeholder, status },
      }),
      "Unsloth: dev",
    );
  }
});
