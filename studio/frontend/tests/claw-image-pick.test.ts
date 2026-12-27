// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { buildExternalModelId } from "../src/features/chat/external-providers.ts";
import * as imageStore from "../src/features/chat/stores/create-image-store.ts";
import { type StubElement, loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";

const { useCreateImageConfirmStore, useCreateImagePickerStore, useCreateImageStore } = imageStore;
const settle = () => new Promise((resolve) => setTimeout(resolve));
const nodes = (node: unknown): StubElement[] =>
  Array.isArray(node)
    ? node.flatMap(nodes)
    : node && typeof node === "object" && "props" in node
      ? [node as StubElement, ...nodes((node as StubElement).props.children)]
      : [];

function harness(chatModel: string) {
  const settings = {
    model: chatModel, images: { model: null as string | null }, knowledge: { base: null },
    web: { chat: true }, browser: { chat: true }, skills: { enabled: true }, mcp: { chat: [] },
  };
  const saved: unknown[] = [];
  const save = async (patch: { images?: { model: string } }) => {
    saved.push(patch);
    Object.assign(settings, patch);
  };
  const cleanups: (() => void)[] = [];
  const react = {
    useState: (initial: unknown) => [initial, () => undefined],
    useRef: (current: unknown) => ({ current }),
    useEffect: (effect: () => (() => void) | void) => void cleanups.push(effect() ?? (() => undefined)),
  };
  const chat = {
    ...imageStore,
    useCreateImageStore: Object.assign(
      (select: (state: imageStore.CreateImageState) => unknown) => select(useCreateImageStore.getState()),
      useCreateImageStore,
    ),
    listMcpServers: async () => [],
    readyImageModel: async () => ({ ready: false, name: null }),
  };
  const pick = loadWithStubs<typeof import("../src/features/claw/chat/use-claw-image-pick.ts")>(
    new URL("../src/features/claw/chat/use-claw-image-pick.ts", import.meta.url),
    { react, "@/features/chat": chat, "../api": { patchClawSettings: save } },
  );
  const stubs: Record<string, unknown> = {
    react,
    "react/jsx-runtime": stubJsxRuntime(),
    "@/features/chat": chat,
    "@/features/rag": { listKnowledgeBases: async () => [] },
    "@/i18n": { useT: () => (key: string) => key },
    "../settings/use-claw-settings": { useClawSettings: () => ({ settings, save }) },
    "../menu-prefs-store": { useAgentMenuPrefsStore: () => ({ order: [], pins: { createImage: true }, headingLabels: {} }) },
    "../settings/menu-section": { useAgentMenuHeadings: () => ({}) },
    "./use-claw-image-pick": pick,
    "./use-claw-view": { useClawView: () => ({ setPane: () => undefined }) },
  };
  // The rows of the menu are drawn by the module under test, the parts around them are names.
  const others = new Proxy({}, { get: (_, name) => (name === "plusMenuGroups" ? () => [{ heading: null, items: ["createImage"] }] : String(name)) });
  const { ClawMenuGroups } = loadWithStubs<{ ClawMenuGroups: (props: object) => StubElement }>(
    new URL("../src/features/claw/chat/claw-menu-tools.tsx", import.meta.url),
    new Proxy(stubs, { has: () => true, get: (known, name: string) => known[name] ?? others }),
  );
  const inserted: string[] = [];
  const row = () => {
    const menu = nodes(ClawMenuGroups({ query: "", insert: (text: string) => inserted.push(text), own: {}, onRows: () => undefined }));
    const element = menu.find(({ props }) => "onModel" in props) as StubElement;
    return nodes((element.type as (props: object) => StubElement)(element.props));
  };
  let picks = 0;
  pick.useClawImagePick(() => (picks += 1));
  return {
    settings, saved, inserted, row,
    picks: () => picks,
    pickerOpen: () => useCreateImagePickerStore.getState().open,
    shown: () => row().find(({ props }) => props.className === "truncate")?.props.children,
    choose: () => (row()[0].props.onSelect as (event: object) => void)({ preventDefault: () => undefined }),
    openPicker: pick.openClawImagePicker,
    close: () => cleanups.forEach((cleanup) => cleanup()),
  };
}

// What the picker does for a row under Connected.
function pickConnected(id: string, label: string) {
  useCreateImageStore.getState().setGenerator(id, label);
  useCreateImageStore.getState().setEnabled(true);
}

const CLOUD_IMAGE = buildExternalModelId("conn-2", "black-forest/flux-pro");

for (const chatModel of ["unsloth/Qwen3.5-4B-GGUF", buildExternalModelId("conn-1", "big-model")]) {
  test(`a connected image model picked in the agent's menu is the agent's, with ${chatModel} as its chat model`, async (t) => {
    useCreateImageStore.setState({ enabled: false, generator: null });
    const h = harness(chatModel);
    t.after(h.close);
    h.choose();
    assert.equal(h.pickerOpen(), true);
    pickConnected(CLOUD_IMAGE, "FLUX Pro");
    await settle();
    assert.deepEqual(h.saved, [{ images: { model: CLOUD_IMAGE } }]);
    assert.equal(h.settings.model, chatModel);
    assert.equal(h.picks(), 1);
    assert.equal(useCreateImageStore.getState().enabled, false, "the normal chat's Create image stays off");

    // It stays: the row shows it, and using it keeps it, whatever the normal chat picks later.
    useCreateImageStore.getState().setGenerator("unsloth/FLUX.3-GGUF:flux3-Q4.gguf");
    assert.equal(h.shown(), "black-forest/flux-pro");
    h.choose();
    assert.deepEqual([h.saved.length, h.settings.images.model, h.inserted.length], [1, CLOUD_IMAGE, 1]);
  });
}

test("a model on the device is still taken over only once it was picked", async (t) => {
  useCreateImageStore.setState({ enabled: true, generator: CLOUD_IMAGE });
  const h = harness("unsloth/Qwen3.5-4B-GGUF");
  t.after(h.close);
  h.openPicker();
  useCreateImageStore.getState().setGenerator("unsloth/FLUX.3-GGUF:flux3-Q4.gguf");
  assert.deepEqual(h.saved, []);
  useCreateImageConfirmStore.setState({ latest: { repoId: "unsloth/FLUX.3-GGUF", name: "FLUX.3", kind: "gguf" } });
  useCreateImageStore.getState().setGenerator("unsloth/FLUX.3-GGUF:flux3-Q4.gguf");
  await settle();
  assert.deepEqual(h.saved, [{ images: { model: "unsloth/FLUX.3-GGUF:flux3-Q4.gguf" } }]);
  assert.equal(useCreateImageStore.getState().enabled, true);
});
