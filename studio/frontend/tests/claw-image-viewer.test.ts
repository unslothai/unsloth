// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs, stubJsxRuntime, type StubElement } from "./helpers/module-stubs.ts";

type Component = (props: Record<string, unknown>) => StubElement;
type Opened = { key: string; title: string; fileName: string; load: () => Promise<Blob> }[];

const hooks: Record<string, unknown> = {};

/** Just enough React to run a tile: state that lasts between renders, and effects that run once. */
function mount(component: Component, props: Record<string, unknown>) {
  const slots: unknown[] = [];
  const cleanups: (() => void)[] = [];
  return {
    render() {
      let cursor = 0;
      hooks.useState = (initial?: unknown) => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = typeof initial === "function" ? initial() : initial;
        return [slots[i], (value: unknown) => (slots[i] = value)];
      };
      hooks.useEffect = (effect: () => () => void) => {
        const i = cursor++;
        if (!(i in slots)) slots[i] = cleanups.push(effect());
      };
      return component(props);
    },
    unmount: () => cleanups.forEach((cleanup) => cleanup()),
  };
}

test("an agent's image opens in the viewer with the message's other readable images", async () => {
  const file = (id: string, caption?: string) => ({ id, name: `${id}.png`, mime: "image/png", caption });
  const message = {
    metadata: { custom: { claw: { files: [file("a"), file("gone"), file("b", "Route map"), file("slow")] } } },
  };
  const requests: string[] = [];
  let opened: { images: Opened; index: number } | undefined;
  const { ClawSentFiles } = loadWithStubs<{ ClawSentFiles: Component }>(
    new URL("../src/features/claw/chat/message-parts.tsx", import.meta.url),
    {
      react: hooks,
      "react/jsx-runtime": stubJsxRuntime(),
      "@assistant-ui/react": { useAuiState: (select: (s: unknown) => unknown) => select({ message }) },
      "@hugeicons/core-free-icons": {},
      "@hugeicons/react": {},
      "@/lib/chevron-icons": {},
      "@/lib/hugeicons-derived": {},
      "@/components/assistant-ui/audio-player": {},
      "@/components/image-viewer": {
        openImageViewer: (images: Opened, index: number) => (opened = { images, index }),
        useImageViewerStore: { subscribe: () => () => {} },
      },
      "@/features/auth": {
        authFetch: async (url: string) => {
          requests.push(url);
          return { ok: url !== "gone", status: 404, blob: async () => new Blob([url], { type: "image/png" }) };
        },
      },
      "@/i18n": { useT: () => (key: string) => key, useLocale: () => "en" },
      "@/lib/time-format": {},
      "@/lib/utils": { cn: () => "" },
      "../telegram-logo": {},
      "../api": { clawSentFileUrl: (id: string) => id },
      "../claw-thread-context": { useInClawThread: () => true },
      "../jobs/job-name": {},
      "./job-notice": {},
      "../file-download": { sizeLabel: () => "" },
      "../store": {},
      "../time-zone": {},
    },
  );

  const tiles = (mount(ClawSentFiles, {}).render().props.children as StubElement[]).map(({ type, props }) =>
    mount(type as Component, props),
  );
  // All but the last have loaded.
  for (const tile of tiles.slice(0, 3)) tile.render();
  await new Promise((resolve) => setTimeout(resolve));
  const figure = tiles[2].render();
  const [button] = figure.props.children as StubElement[];
  (button.props.onClick as (event: unknown) => void)({ currentTarget: null });

  assert.deepEqual(
    opened?.images.map(({ title, fileName }) => [title, fileName]),
    [["a.png", "a.png"], ["Route map", "b.png"], ["slow.png", "slow.png"]],
  );
  assert.equal(opened?.index, 1);
  // The message can go away under the viewer: what was read is kept, the rest is fetched.
  for (const tile of tiles) tile.unmount();
  const texts = await Promise.all(opened!.images.map(async (image) => (await image.load()).text()));
  assert.deepEqual(texts, ["a", "b", "slow"]);
  assert.deepEqual(requests, ["a", "gone", "b", "slow"]);
});
