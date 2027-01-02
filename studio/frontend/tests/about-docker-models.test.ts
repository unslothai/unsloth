// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { type Element, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const named = (...names: string[]) =>
  Object.fromEntries(names.map((name) => [name, name]));
const nothing = () => undefined;

function aboutTab() {
  const { AboutTab } = loadWithStubs<{ AboutTab: () => unknown }>(
    new URL("../src/features/settings/tabs/about-tab.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/components/monitor-cards": { extraVramCards: () => [] },
      "@/components/shutdown-dialog": named("ShutdownDialog"),
      "@/components/ui/button": named("Button"),
      "@/config/env": { usePlatformStore: () => "linux" },
      "@/features/auth": { getAuthToken: () => "token" },
      "@/features/npu": { useNpuStatus: () => [null] },
      "@/features/onboarding/store": { openOnboarding: nothing },
      "@/features/training": { removeTrainingUnloadGuard: nothing },
      "@/hooks/gpu-vram": { hardwareGpuMemoryGb: nothing },
      "@/hooks/use-copy-feedback": { useCopyFeedback: () => ({ copied: false, copy: nothing }) },
      "@/hooks/use-hardware-info": { useHardwareInfo: () => ({ gpus: [] }) },
      "@/hooks/use-system": { useSystemInfo: () => null },
      "@/i18n": { useT: () => (key: string) => key },
      "@/lib/api-base": { apiUrl: (path: string) => path, isTauri: false },
      "@/lib/copy-icon": {},
      "@/lib/tick-icon": {},
      "@/lib/toast": {},
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": named("HugeiconsIcon"),
      "@/features/model-picker/components/inference-engines": named("InferenceEnginesSection"),
      "../components/engine-versions-section": named("EngineVersionsSection"),
      "./resources-tab": named("StandaloneEnvironmentSection"),
      "../components/settings-row": named("SettingsRow"),
      "@/features/settings/components/settings-page-header": { SETTINGS_PAGE_HEADER: "" },
      "../components/settings-section": named("SettingsSection"),
      "../components/studio-version-section": {
        ...named("StudioVersionSection"),
        fetchStudioVersions: async () => ({ packageVersion: null, studioVersion: null }),
      },
      "../lib/about-diagnostics": {},
      "../components/update-studio-instructions": named("UpdateStudioInstructions"),
      "../use-desktop-app-version": { useDesktopAppVersion: () => null },
      "../stores/settings-dialog-store": {
        useSettingsDialogStore: (select: (state: object) => unknown) =>
          select({ scrollTarget: null, consumeScrollTarget: nothing }),
      },
    },
  );
  return AboutTab;
}

test("the volumes the server offers for downloaded models reach the update steps", async (t) => {
  const modelVolumes = ["unsloth-models:/workspace/.cache/huggingface/hub"];
  t.mock.method(globalThis, "fetch", async () =>
    Response.json({
      install_source: "docker",
      docker_image: "unsloth/unsloth",
      docker_updater: true,
      docker_model_volumes: modelVolumes,
    }),
  );
  const view = open(aboutTab());
  await view.settle();
  const [steps] = view.find("UpdateStudioInstructions") as Element[];
  assert.deepEqual(steps.props.docker.modelVolumes, modelVolumes);
});
