// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  installLocalStorageFake,
  readSrc,
  registerBundlerResolver,
} from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
installLocalStorageFake();
const {
  createImageTurnTools,
  deferImageLoadToTurn,
  ensureUnslothToolsServer,
  findUnslothToolsServer,
  deviceModelChoices,
  imageModelChoices,
  imageQuantRows,
  quantPartsKey,
  quantsToPlan,
  namesModel,
  splitDownloaded,
  withLocalCreateImage,
} = await import("../src/features/chat/create-image-mode.ts");
const { UNSLOTH_STUDIO_TOOLS_MCP_URL } = await import(
  "../src/features/chat/mcp-server-url.ts"
);
const { PLUS_MENU_ORDER, plusMenuGroups, usePlusMenuPrefsStore } = await import(
  "../src/features/chat/stores/plus-menu-prefs-store.ts"
);

const { IMAGE_CATALOG } = await import(
  "../src/features/model-picker/components/model-selector/model-catalog.ts"
);

type Row = Parameters<typeof findUnslothToolsServer>[0][number];

function row(id: string, url: string, is_enabled: boolean): Row {
  return {
    id,
    builtin_id: null,
    display_name: id,
    url,
    headers: {},
    is_enabled,
    use_oauth: false,
    created_at: "",
    updated_at: "",
  };
}

test("the built-in tools row is found under any loopback port, an enabled duplicate first", () => {
  const rows = [
    row("other", "https://example.test/mcp", true),
    row("stale", "http://127.0.0.1:8888/mcp/studio-tools", false),
    row("live", "http://localhost:9000/mcp/studio-tools/", true),
  ];
  assert.equal(findUnslothToolsServer(rows)?.id, "live");
  assert.equal(findUnslothToolsServer(rows.slice(0, 2))?.id, "stale");
  assert.equal(findUnslothToolsServer(rows.slice(0, 1)), undefined);
});

test("ensure adds the row when missing, enables a disabled one, leaves an enabled one", async () => {
  const calls: string[] = [];
  const api = (rows: Row[]) => ({
    list: async () => rows,
    create: async (payload: {
      displayName: string;
      url: string;
      isEnabled: boolean;
    }) => {
      calls.push(
        `create ${payload.displayName} ${payload.url} ${payload.isEnabled}`,
      );
      return row("new", payload.url, true);
    },
    enable: async (id: string) => {
      calls.push(`enable ${id}`);
      return row(id, UNSLOTH_STUDIO_TOOLS_MCP_URL, true);
    },
  });
  assert.equal(await ensureUnslothToolsServer(api([])), "new");
  assert.equal(
    await ensureUnslothToolsServer(
      api([row("off", UNSLOTH_STUDIO_TOOLS_MCP_URL, false)]),
    ),
    "off",
  );
  assert.equal(
    await ensureUnslothToolsServer(
      api([row("on", UNSLOTH_STUDIO_TOOLS_MCP_URL, true)]),
    ),
    "on",
  );
  assert.deepEqual(calls, [
    `create Unsloth ${UNSLOTH_STUDIO_TOOLS_MCP_URL} true`,
    "enable off",
  ]);
});

test("two sends at once share one ensure, so the row is added once", async () => {
  let creates = 0;
  const api = {
    list: async () => [],
    create: async () => {
      creates += 1;
      await new Promise((resolve) => setTimeout(resolve, 5));
      return row("one", UNSLOTH_STUDIO_TOOLS_MCP_URL, true);
    },
    enable: async () => row("one", UNSLOTH_STUDIO_TOOLS_MCP_URL, true),
  };
  const ids = await Promise.all([
    ensureUnslothToolsServer(api),
    ensureUnslothToolsServer(api),
  ]);
  assert.deepEqual(ids, ["one", "one"]);
  assert.equal(creates, 1);
});


test("Create image never forces the image tool; the chat model decides, like Gemini", () => {
  assert.doesNotMatch(readSrc("features/chat/create-image-mode.ts"), /tool_choice:/);
  assert.doesNotMatch(readSrc("features/chat/api/chat-adapter.ts"), /withCreateImageToolChoice/);
});

test("Create image is a Tools item, shown by default", () => {
  assert.ok(PLUS_MENU_ORDER.includes("createImage"));
  const { pins, order } = usePlusMenuPrefsStore.getInitialState();
  assert.equal(pins.createImage, true);
  const tools =
    plusMenuGroups(order).find((group) => group.heading === "heading:tools")
      ?.items ?? [];
  assert.equal(tools[tools.indexOf("deepResearch") - 1], "createImage");
});

test("the row, pill and Settings entry are wired in both composers", () => {
  const parts = readSrc("components/assistant-ui/plus-menu-parts.tsx");
  assert.match(parts, /createImage: "Create image"/);
  assert.match(parts, /createImage: "Visualize anything"/);
  for (const file of [
    "components/assistant-ui/thread.tsx",
    "features/chat/shared-composer.tsx",
  ]) {
    const src = readSrc(file);
    assert.match(src, /createImage: <CreateImageMenuItem \/>/, file);
    assert.match(src, /<CreateImagePill \/>/, file);
  }
  const toggle = readSrc("features/chat/create-image-toggle.tsx");
  assert.match(toggle, /data-pill-label=/);
  assert.match(
    readSrc("features/settings/tabs/chat-tab.tsx"),
    /id: "createImage",/,
  );
  assert.match(readSrc("i18n/locales/en.ts"), /createImage: "Create image"/);
});


test("a send with Create image on offers the image tool; a hosted image model keeps its own", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /let createImageEnabled =[^;]*?\(queuedRunSettings\?\.createImageEnabled \?\? true\) &&\s*useCreateImageStore\.getState\(\)\.enabled &&\s*!deepResearchArmed;/,
  );
  // An Eject during the MCP setup drops the server and its image tool.
  assert.match(
    adapter,
    /createImageServerId = await ensureUnslothToolsServer\([\s\S]{0,700}?if \(!useCreateImageStore\.getState\(\)\.enabled\) \{\s*createImageEnabled = false;\s*createImageServerId = null;\s*\}/,
  );
  // An Eject that wins the generator read drops the resident media tools too.
  assert.match(
    adapter,
    /createImageGenerator = await createImageGeneratorForTurn\(\);[^\n]*\n[^\n]*\n\s*if \(!useCreateImageStore\.getState\(\)\.enabled\) createImageEnabled = false;\s*else if \(!createImageGenerator\) createImageHasNoModel\(\);[\s\S]*?localMediaToolsForTurn\(\{\s*createImageEnabled,/,
  );
  assert.match(
    adapter,
    /const createImageOn =\s*createImageEnabled &&\s*supportsStudioToolsForThisTurn &&\s*!hostedImageGenerationForThisTurn;/,
  );
  assert.match(
    adapter,
    /const imageGenerationEnabledForThisTurn =\s*\(createImageEnabled \|\| selectedImageEditReference !== null\) &&\s*hostedImageGenerationForThisTurn &&\s*!deepResearchArmed;/,
  );
  assert.match(
    adapter,
    /const mcpEnabledForChat = mcpPillOn \|\| createImageServerId !== null;/,
  );
  assert.match(
    adapter,
    /const localMediaTools = createImageTurnTools\(residentMediaTools, \{\s*serverId: createImageServerId,\s*modelMissing: createImageModelMissing,\s*generator: createImageGenerator,\s*\}\);/,
  );
});

test("a Create image turn's media tools: MCP and no-model drop generate_image, the swap adds it", () => {
  const none = { serverId: null, modelMissing: false, generator: null };
  assert.deepEqual(createImageTurnTools(["generate_image", "generate_video"], none), [
    "generate_image",
    "generate_video",
  ]);
  // No image model: text only, but a resident video model still renders.
  assert.deepEqual(
    createImageTurnTools(["generate_image", "generate_video"], { ...none, modelMissing: true }),
    ["generate_video"],
  );
  // The MCP path brings its own generate_image.
  assert.deepEqual(createImageTurnTools(["generate_image"], { ...none, serverId: "abc" }), []);
  // The swap path offers generate_image before the image model is resident, once.
  assert.deepEqual(createImageTurnTools([], { ...none, generator: "org/flux" }), ["generate_image"]);
  assert.deepEqual(
    createImageTurnTools(["generate_image"], { ...none, generator: "org/flux" }),
    ["generate_image"],
  );
  assert.deepEqual(createImageTurnTools(["generate_video"], { ...none, generator: "org/flux" }), [
    "generate_video",
    "generate_image",
  ]);
});

test("Create image and Deep Research are exclusive, as the Images pill and Deep Research were", () => {
  const store = readSrc("features/chat/stores/chat-runtime-store.ts");
  assert.match(
    store,
    /if \(deepResearchEnabled\) \{[\s\S]{0,400}?useCreateImageStore\.getState\(\)\.setEnabled\(false\);/,
  );
  const ready = readSrc("features/chat/create-image-ready.ts");
  assert.match(
    ready,
    /export function turnOnCreateImage\(\): void \{\s*useCreateImageStore\.getState\(\)\.setEnabled\(true\);\s*const runtime = useChatRuntimeStore\.getState\(\);\s*if \(runtime\.deepResearchEnabled\) runtime\.setDeepResearchEnabled\(false\);/,
  );
  // Every place that turns Create image on goes through it.
  for (const file of [
    "features/chat/create-image-toggle.tsx",
    "features/chat/create-image-model-picker.tsx",
    "features/chat/create-image-download-dialog.tsx",
  ]) {
    const src = readSrc(file);
    assert.doesNotMatch(src, /setEnabled\(true\)/, file);
    assert.match(src, /turnOnCreateImage\(\);/, file);
  }
});

test("Create image with no image model answers in text instead of blocking the send", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /createImageGenerator = await createImageGeneratorForTurn\(\);[\s\S]{0,200}?if \(!useCreateImageStore\.getState\(\)\.enabled\) createImageEnabled = false;\s*else if \(!createImageGenerator\) createImageHasNoModel\(\);/,
  );
  assert.match(
    adapter,
    /if \(\(await createImageModelReady\(\)\) === false\) \{\s*(?:\/\/[^\n]*\n\s*)?if \(!useCreateImageStore\.getState\(\)\.enabled\) createImageEnabled = false;\s*else createImageHasNoModel\(\);/,
  );
  assert.match(
    adapter,
    /const createImageHasNoModel = \(\) => \{\s*createImageModelMissing = true;\s*if \(runtime\.localVideoModelReady\) return;\s*toast\.info\("No image model is loaded for Create image"/,
  );
});

test("the built-in MCP server still offers generate_image to chats", () => {
  const read = (path: string) =>
    readFileSync(new URL(`../../backend/${path}`, import.meta.url), "utf8");
  const images = read("studio_mcp/tools/images.py");
  assert.match(images, /^async def generate_image\(/m);
  assert.match(images, /^TOOLS = \(\(generate_image,/m);
  assert.doesNotMatch(images, /^FACTS = /m);
  assert.match(
    read("core/inference/studio_tools_mcp.py"),
    /create_studio_mcp\(CHAT\)/,
  );
});

test("the picker lists every offerable text-to-image artifact, pinned first, with chips and params", () => {
  const art = (
    repoId: string,
    loadKind: "gguf" | "pipeline",
    totalParams?: number,
  ) => ({
    repoId,
    format: loadKind === "gguf" ? ("gguf" as const) : ("bf16" as const),
    loadKind,
    label: loadKind === "gguf" ? "GGUF" : "BF16",
    ...(totalParams ? { totalParams } : {}),
  });
  const group = (
    id: string,
    description: string,
    artifacts: ReturnType<typeof art>[],
    extra = {},
  ) => ({
    canonicalId: id,
    displayName: id.toUpperCase(),
    description,
    scope: "image" as const,
    artifacts,
    ...extra,
  });
  const catalog = [
    group("a", "Text-to-image", [
      art("a/A", "pipeline", 6_150_000_000),
      art("a/A-GGUF", "gguf"),
    ]),
    group("e", "Image editing", [art("e/E-GGUF", "gguf")]),
    group(
      "p",
      "Text-to-image and image editing",
      [art("p/P", "pipeline", 20_100_000_000)],
      {
        pinToTop: true,
      },
    ),
    {
      ...group("v", "Text-to-image", [art("v/V", "pipeline")]),
      scope: "video" as const,
    },
  ];
  const label = (id: string) =>
    id === "a/A"
      ? { name: "A", tags: ["BF16"] }
      : { name: `${id.split("/")[1]}-row`, tags: [] };
  const rows = imageModelChoices(
    catalog,
    new Set(["a/A", "a/A-GGUF", "e/E-GGUF", "p/P", "v/V"]),
    label,
  );
  assert.deepEqual(
    rows.map((r) => [
      r.repoId,
      r.name,
      r.tags.join(","),
      r.format,
      r.totalParams,
    ]),
    [
      ["p/P", "P-row", "", "checkpoint", 20_100_000_000],
      ["a/A", "A", "BF16", "checkpoint", 6_150_000_000],
      ["a/A-GGUF", "A-GGUF-row", "", "gguf", undefined],
    ],
  );
  const { onDevice, recommended } = splitDownloaded(
    rows,
    new Set(["a/a-gguf"]),
    [],
  );
  assert.deepEqual(
    onDevice.map((r) => r.repoId),
    ["a/A-GGUF"],
  );
  assert.deepEqual(
    recommended.map((r) => r.repoId),
    ["p/P", "a/A"],
  );
});

test("the picker shows the server's on-device models, less the repos its catalog rows cover", () => {
  const file = (path: string, filename: string | null, extra = {}) => ({
    name: (filename ?? path).replace(/\.\w+$/, ""),
    repo_id: null,
    model_path: path,
    model_kind: "single_file" as const,
    gguf_filename: filename,
    quant: null,
    loaded: false,
    ...extra,
  });
  const gguf = { model_kind: "gguf" as const, name: "someone/Merge-GGUF", repo_id: "someone/Merge-GGUF" };
  const catalog = [
    { artifacts: [{ repoId: "unsloth/Z-Image-Turbo-GGUF" }] },
  ] as unknown as Parameters<typeof deviceModelChoices>[1];
  const rows = deviceModelChoices(
    [
      file("D:\\ComfyUI\\checkpoints", "a.safetensors"),
      file("D:\\ComfyUI\\checkpoints", "b.safetensors", { loaded: true }),
      file("someone/Merge-GGUF", "m-Q4_K_M.gguf", { ...gguf, quant: "Q4_K_M" }),
      file("someone/Merge-GGUF", "m-Q8_0.gguf", { ...gguf, quant: "Q8_0" }),
      file("/cache/snapshots/abc", null, { model_kind: "pipeline", name: "org/Pipe", repo_id: "org/Pipe" }),
      file("unsloth/Z-Image-Turbo-GGUF", "z-Q4_0.gguf", { ...gguf, repo_id: "unsloth/z-image-turbo-gguf" }),
    ],
    catalog,
  );
  assert.deepEqual(
    rows.map((r) => [r.name, r.tags.join(), r.repoId, r.kind, r.filename, r.displayRepoId, r.localLoaded]),
    [
      ["a", "", "D:\\ComfyUI\\checkpoints", "single_file", "a.safetensors", undefined, false],
      ["b", "", "D:\\ComfyUI\\checkpoints", "single_file", "b.safetensors", undefined, true],
      ["Merge-GGUF", "Q4_K_M", "someone/Merge-GGUF", "gguf", "m-Q4_K_M.gguf", "someone/Merge-GGUF", false],
      ["Merge-GGUF", "Q8_0", "someone/Merge-GGUF", "gguf", "m-Q8_0.gguf", "someone/Merge-GGUF", false],
      ["Pipe", "", "/cache/snapshots/abc", "pipeline", undefined, "org/Pipe", false],
    ],
  );
  assert.deepEqual(splitDownloaded(rows, new Set(), []), { onDevice: rows, recommended: [] });
});

test("a model downloaded from its mirror repo is on device, once", () => {
  for (const group of IMAGE_CATALOG) {
    for (const { repoId, fetchedFrom } of group.artifacts) {
      if (!fetchedFrom || !group.description.startsWith("Text-to-image")) continue;
      const rows = imageModelChoices(IMAGE_CATALOG, new Set([repoId]), () => null);
      const cached = {
        name: fetchedFrom, repo_id: fetchedFrom, model_path: "/cache/snapshots/abc",
        model_kind: "pipeline" as const, gguf_filename: null, quant: null, loaded: false,
      };
      assert.deepEqual(deviceModelChoices([cached], IMAGE_CATALOG), []);
      const single = { ...cached, model_kind: "single_file" as const, gguf_filename: "m-FP8.safetensors" };
      assert.equal(deviceModelChoices([single], IMAGE_CATALOG).length, 1);
      const cachedIds = new Set([fetchedFrom.toLowerCase()]);
      assert.deepEqual(splitDownloaded(rows, cachedIds, [cached]), { onDevice: rows, recommended: [] });
      // One file of the source repo, or a download that stopped half way.
      for (const models of [[single], []])
        assert.deepEqual(splitDownloaded(rows, cachedIds, models), { onDevice: [], recommended: rows });
      assert.ok(namesModel(rows[0], { repoId: fetchedFrom, filename: null }));
      assert.ok(namesModel(rows[0], { repoId, filename: null }));
      assert.ok(!namesModel(rows[0], { repoId: fetchedFrom, filename: "m-FP8.safetensors" }));
    }
  }
});

test("a turn with no saved pick uses the model the server would swap in", async () => {
  const store = {
    enabled: true,
    generator: null as string | null,
    setGenerator: (generator: string | null) => {
      store.generator = generator;
    },
  };
  let reads: boolean[] = [];
  let swapModel: string | null = "/comfy:a.safetensors";
  let onSwapRead = () => {};
  const { createImageGeneratorForTurn } = loadWithStubs<{
    createImageGeneratorForTurn: () => Promise<string | null>;
  }>(new URL("../src/features/chat/create-image-ready.ts", import.meta.url), {
    "@/features/images/api": {
      getDiffusionStatus: async (_signal: unknown, options?: { explicitImage?: boolean }) => {
        const explicit = options?.explicitImage === true;
        reads.push(explicit);
        if (explicit) onSwapRead();
        return { loaded: false, chat_swap_model: explicit ? swapModel : null };
      },
    },
    "@/lib/model-lifecycle-events": {},
    "@/lib/toast": {},
    "@/features/auth/login-client": {},
    "@/features/auth/account-session": {},
    "./stores/chat-runtime-store": {},
    "./stores/create-image-store": {
      useCreateImageStore: { getState: () => store },
      isConnectedGenerator: (name: string | null) => name?.startsWith("external::") === true,
    },
    "./stores/external-providers-store": {},
    "./external-providers": {},
  });
  assert.equal(await createImageGeneratorForTurn(), "/comfy:a.safetensors");
  assert.equal(store.generator, null);
  swapModel = null;
  assert.equal(await createImageGeneratorForTurn(), null);
  store.generator = "org/flux";
  reads = [];
  assert.equal(await createImageGeneratorForTurn(), "org/flux");
  assert.deepEqual(reads, [false]);
  store.generator = null;
  swapModel = "org/flux";
  onSwapRead = () => {
    store.enabled = false;
  };
  assert.equal(await createImageGeneratorForTurn(), null);
});

test("without an image model, Create image swaps the panel for the model picker", () => {
  const toggle = readSrc("features/chat/create-image-toggle.tsx");
  assert.match(
    toggle,
    /useCreateImagePickerStore\.getState\(\)\.setOpen\(true\)/,
  );
  assert.match(toggle, /icon=\{ImageIcon\}/);
  assert.doesNotMatch(toggle, /AiImageIcon/);
  for (const file of [
    "components/assistant-ui/thread.tsx",
    "features/chat/shared-composer.tsx",
  ]) {
    const src = readSrc(file);
    assert.match(
      src,
      /\{imagePickerOpen \? <CreateImageModelPicker onClose=\{\(\) => setPlusMenuOpen\(false\)\} \/> : \(/,
      file,
    );
    assert.match(
      src,
      /\{imagePickerOpen \? null : <PlusMenuFooter \/>\}/,
      file,
    );
    // The pill and a send without a model open the panel from the foreground composer, compare included.
    assert.match(
      src,
      /if \(imagePickerOpen && !plusOpen && chatActive\) setPlusMenuOpen\(true\);/,
      file,
    );
  }
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(picker, /Pick a model to create images\n/);
  assert.match(picker, /useLayoutEffect\(\(\) => \{[^}]*viewport\.scrollTop = 0;\n  \}, \[\]\);/);
  assert.match(
    picker,
    /\{loadedChoice \? <PickerSection icon=\{CheckmarkCircle02Icon\}>Loaded<\/PickerSection> : null\}/,
  );
  assert.match(picker, /<PickerSection icon=\{Navigation05Icon\}>Discover models<\/PickerSection>/);
  assert.match(picker, /choices\.filter\(\(c\) => !isLoaded\(c\)\)/);
  assert.doesNotMatch(picker, /<div className="create-image-picker">/);
  assert.match(
    picker,
    /curatedRowLabelFor\(id, catalog, host, denseQuantSchemes, slowRows, mediaOffers\)/,
  );
  assert.match(picker, /bg-format-gguf/);
  assert.match(picker, /formatCompact\(choice\.totalParams\)/);
  assert.match(picker, /listCachedModels\(token\),\s+listCachedGguf\(token\)/);
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /\(await createImageModelReady\(\)\) === false/);
  // The forced MCP call cannot swap the chat model out, so a swap alone is not ready.
  assert.match(
    readSrc("features/chat/create-image-ready.ts"),
    /localMediaReadyFromStatus\(\{ \.\.\.status, chat_swap_available: false \}, null\)\.image/,
  );
});

test("a GGUF row expands to every quantization, the repo default marked", () => {
  const v = (quant: string, size: number, downloaded = false) => ({
    filename: `m-${quant}.gguf`,
    quant,
    size_bytes: size,
    downloaded,
  });
  const rows = imageQuantRows(
    [
      v("BF16", 12),
      v("Q4_K_M", 4, true),
      { filename: "mmproj.bin", quant: "x" },
      v("Q2_K", 2),
    ],
    "Q4_K_M",
  );
  assert.deepEqual(
    rows.map((r) => [r.quant, r.sizeBytes, r.downloaded, r.isDefault]),
    [
      ["BF16", 12, false, false],
      ["Q4_K_M", 4, true, true],
      ["Q2_K", 2, false, false],
    ],
  );
  assert.deepEqual(imageQuantRows([], "Q4_K_M"), []);
});

test("the size of a quantization includes its text encoder and VAE, asked once for each set of them", () => {
  const v = (quant: string, key?: string) => ({ filename: `m-${quant}.gguf`, quant, size_bytes: 4, dependency_key: key });
  const plans = (rows: ReturnType<typeof imageQuantRows>) => quantsToPlan(rows).map((r) => r.quant);
  const keyed = imageQuantRows([v("Q2_K", "a"), v("Q4_K_M", "a"), v("Q8_0", "b")], "Q4_K_M");
  assert.deepEqual(plans(keyed), ["Q2_K", "Q8_0"]);
  assert.equal(quantPartsKey(keyed[0]), quantPartsKey(keyed[1]));
  const plain = imageQuantRows([v("Q2_K"), v("Q4_K_M")], "Q4_K_M");
  assert.deepEqual(plans(plain), ["Q4_K_M"]);
  assert.notEqual(quantPartsKey(plain[0]), quantPartsKey(plain[1]));
});

test("the image picker uses the inventory cache and distinguishes on-device files from loaded models", () => {
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(picker, /Image models on device/);
  assert.match(picker, /Additional files may be needed/);
  assert.match(picker, /listGgufVariants\(repoId,/);
  assert.doesNotMatch(picker, /const quantCache/);
});

test("a pick asks first, with the size, then downloads with the Images toast and loads", () => {
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(
    picker,
    /useCreateImageConfirmStore\.getState\(\)\.setPending\(\{ \.\.\.pick, replacingImage: loaded !== null \}\)/,
  );
  assert.match(picker, /if \(gguf && !loaded\) \{\s+onToggle\(\);/);
  assert.match(picker, /filename: quant\.filename/);
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /getDiffusionDownloadPlan\(/);
  assert.match(dialog, /useStagedDownload\(\{\s+scopeId: "diffusion"/);
  assert.match(dialog, /useDiffusionPickToast\(\)/);
  assert.match(
    dialog,
    /stage\(entries\);\s+pickToast\.setPhase\(toastId, "downloading", name\)/,
  );
  assert.match(dialog, /void loadPick\(done\.pick, done\.plan, done\.encoder, pickToast\.take\(done\.toastId\)\)/);
  // One host in the root layout, outside the per-thread composers.
  assert.match(readSrc("app/routes/__root.tsx"), /<Suspense fallback=\{null\}>\s*<CreateImageDownloads \/>/);
  for (const file of [
    "components/assistant-ui/thread.tsx",
    "features/chat/shared-composer.tsx",
  ]) {
    assert.doesNotMatch(readSrc(file), /<CreateImageDownloads \/>/, file);
  }
});

test("clicking Create image or its pill while on reopens the picker; Eject turns it off and unloads", () => {
  const toggle = readSrc("features/chat/create-image-toggle.tsx");
  assert.match(
    toggle,
    /if \(!enabled && \(runtime\.localImageModelReady \|\| runtime\.localVideoModelReady\)\) \{\s*turnOnCreateImage\(\);/,
  );
  assert.match(
    toggle,
    /if \(hosted\) turnOff\(\);\s*else useCreateImagePickerStore\.getState\(\)\.setOpen\(true\);/,
  );
  assert.match(
    toggle,
    /\{on && !hosted \? \(\s*<span className="ml-auto flex shrink-0">\s*<CreateImageEject \/>/,
  );
  // A hosted image model has nothing to pick or eject: the row and pill just switch it.
  assert.match(
    toggle,
    /if \(hosted\) \{\s*if \(enabled\) useCreateImageStore\.getState\(\)\.setEnabled\(false\);\s*else turnOnCreateImage\(\);\s*return;\s*\}/,
  );
  assert.match(
    toggle,
    /if \(hosted\) useCreateImageStore\.getState\(\)\.setEnabled\(false\);\s*else void ejectCreateImage\(\);/,
  );
  assert.match(
    readSrc("features/chat/create-image-model-picker.tsx"),
    /\{loaded && !connectedPicked \? \(?\s*<CreateImageEject \/>\s*\)? : downloaded \? \(?\s*<OnDeviceDot \/>/,
  );
  const ready = readSrc("features/chat/create-image-ready.ts");
  assert.match(ready, /setEnabled\(false\);/);
  assert.match(ready, /await unloadDiffusionModel\(\);/);
  assert.match(ready, /Unloaded \$\{name\} to free memory/);
});

test("nothing to download loads at once, the loaded model just turns on, one quant picks itself", () => {
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /if \(!pending \|\| plan\.status === "loading" \|\| loadsNow\) return null/);
  assert.match(
    dialog,
    /const loadsNow =\s+pending !== null &&\s+plan\.status === "ready" &&\s+!instead &&\s+!refusal &&\s+!unverified &&\s+!offer &&\s+entries\.length === 0;/,
  );
  assert.match(dialog, /planned && planned\.pick === pending/);
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(
    picker,
    /if \(same\) \{\s+useCreateImageConfirmStore\.setState\(\{ latest: pick \}\);\s*useCreateImageStore\.getState\(\)\.setGenerator\([^;]+\);\s*turnOnCreateImage\(\);/,
  );
  assert.match(picker, /known\.rows\.length === 1/);
  assert.match(
    picker,
    /if \(listing\.rows\.length === 1\)\s+onPickRef\.current\(quantPick\(waiting, listing\.rows\[0\]\)\)/,
  );
  assert.match(picker, /gguf && quantCount !== null && quantCount > 1/);
  assert.match(picker, /icon=\{ChevronRightStandardIcon\}/);
  assert.match(picker, /w-\[calc\(42px\*var\(--ui-space-scale,1\)\)\]/);
  const toggle = readSrc("features/chat/create-image-toggle.tsx");
  assert.doesNotMatch(
    toggle,
    /<CreateImageEject label|"Loaded"|CheckmarkCircle/,
  );
  assert.match(toggle, /import "\.\/create-image\.css";/);
  assert.match(
    readSrc("features/chat/create-image.css"),
    /\.create-image-eject svg \{\s+color: var\(--destructive\) !important;/,
  );
});

test("the pill's glyph ejects like the MCP pill's, and stays visible when pills collapse to icons", () => {
  const toggle = readSrc("features/chat/create-image-toggle.tsx");
  assert.match(toggle, /className="composer-pill-glyph cursor-pointer"/);
  assert.match(
    toggle,
    /closest\('\[data-pill-compact="true"\]'\)\) return;\s+event\.stopPropagation\(\);\s+turnOff\(\);/,
  );
  assert.match(
    toggle,
    /<HugeiconsIcon icon=\{Cancel01Icon\} className="composer-pill-x" \/>/,
  );
});

test("picker rows inset the format dot as far as the chevron sits from the right", () => {
  // 10.5px + the dot box's 2.5px matches 8px + the chevron glyph's side bearing.
  assert.match(
    readSrc("features/chat/create-image.css"),
    /:is\(\.create-image-row, \.create-image-quant\) \{\s+padding-inline: calc\(10\.5px \* var\(--ui-space-scale, 1\)\) calc\(8px \* var\(--ui-space-scale, 1\)\) !important;/,
  );
  // The dot box and the quant rows' spacer stay the same width, so quants line up under names.
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(
    picker,
    /className="flex size-\[calc\(10px\*var\(--ui-space-scale,1\)\)\] shrink-0 items-center justify-center"/,
  );
  assert.match(picker, /className="w-\[calc\(10px\*var\(--ui-space-scale,1\)\)\] shrink-0"/);
});

test("the picker has a back button to the + menu", () => {
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(picker, /aria-label="Back to the menu"/);
  assert.match(
    picker,
    /onClick=\{\(\) => useCreateImagePickerStore\.getState\(\)\.setOpen\(false\)\}/,
  );
  assert.match(picker, /icon=\{ChevronLeftStandardIcon\}/);
});

test("the download dialog links the model's Hub page and its Cancel has no border", () => {
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /View model details/);
  assert.match(dialog, /title="Open this model's page in the Model hub/);
  assert.match(
    dialog,
    /to: "\/hub",\s+search: \{\s+tab: "discover",\s+kind: "models",\s+model: pending\.repoId,/,
  );
  const consent = readSrc("components/image-download-consent-dialog.tsx");
  assert.match(consent, /<DialogClose className="px-3 text-sm/);
  assert.match(consent, /from "@\/components\/ui\/dialog"/);
});

test("the download host survives a thread-switch remount, and StrictMode does not close the picker", () => {
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  // A single root host: no per-composer ownership to lose on a thread switch.
  assert.doesNotMatch(dialog, /mounted\+\+|function DownloadsInner/);
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(picker, /queueMicrotask\(\(\) => \{\s*if \(!alive\.current\) useCreateImagePickerStore\.getState\(\)\.setOpen\(false\);/);
  // The quantization workers share that guard, so the replay does not stop them either.
  assert.doesNotMatch(picker, /mountedRef/);
  assert.match(picker, /while \(next < repos\.length && alive\.current\)/);
});

test("Eject cancels a download's pending auto-load, and the open picker forgets the ejected model", () => {
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /\(done\.wasEnabled && !useCreateImageStore\.getState\(\)\.enabled\) \|\|[\s\S]{0,120}?\) \{\s*pickToast\.dismiss\(done\.toastId\);\s*return;/);
  const picker = readSrc("features/chat/create-image-model-picker.tsx");
  assert.match(picker, /subscribeModelEjected\("image", \(\) => live && setLoaded\(null\)\)/);
  assert.match(picker, /live = false;\s*unsubscribe\(\);/);
});

test("a newer pick supersedes a staged download's auto-load, and Eject cancels a load in flight", async () => {
  const { useCreateImageConfirmStore } = await import("../src/features/chat/stores/create-image-store.ts");
  const a = { repoId: "a/A", name: "A", kind: "pipeline" as const };
  const b = { repoId: "b/B", name: "B", kind: "pipeline" as const };
  useCreateImageConfirmStore.getState().setPending(a);
  useCreateImageConfirmStore.getState().setPending(null);
  assert.equal(useCreateImageConfirmStore.getState().latest, a);
  useCreateImageConfirmStore.getState().setPending(b);
  assert.equal(useCreateImageConfirmStore.getState().latest, b);
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /useCreateImageConfirmStore\.getState\(\)\.latest !== done\.pick\s*\) \{\s*pickToast\.dismiss\(done\.toastId\);\s*return;\s*\}\s*void loadPick\(done\.pick, done\.plan, done\.encoder, pickToast\.take\(done\.toastId\)\);/);
  assert.match(readSrc("features/chat/create-image-model-picker.tsx"), /if \(same\) \{\s*useCreateImageConfirmStore\.setState\(\{ latest: pick \}\);/);
  const ready = readSrc("features/chat/create-image-ready.ts");
  assert.match(ready, /const loading = Boolean\(status\?\.load_id\) \|\| \(!status\?\.loaded && preparing > 0\);\s*if \(!name && loading\) \{\s*try \{\s*await unloadDiffusionModel\(\);/);
});

test("Eject during a load POST cancels the load once the backend registers it", () => {
  const ready = readSrc("features/chat/create-image-ready.ts");
  assert.match(ready, /ejects \+= 1;/);
  assert.match(
    ready,
    /if \(ejects !== ejectsAtStart && !useCreateImageStore\.getState\(\)\.enabled\) \{\s*await unloadDiffusionModel\(\)/,
  );
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /await trackCreateImageLoad\(\(\) =>\s*loadDiffusionModel\(/);
  assert.match(dialog, /\} catch \(error\) \{\s*if \(superseded\(\)\) return close\(\);/);
});

test("defer a local pick even under Fit, but load replacements and MCP picks immediately", async () => {
  const { buildExternalModelId } = await import("../src/features/chat/external-providers.ts");
  const local = "unsloth/Qwen4-35B-A3B-GGUF";
  assert.equal(deferImageLoadToTurn(local, false, true, true, {}), true);
  assert.equal(deferImageLoadToTurn(local, true, true, true, {}), false);
  assert.equal(deferImageLoadToTurn(local, false, false, true, {}), false);
  assert.equal(deferImageLoadToTurn("", false, true, true, {}), false);
  assert.equal(deferImageLoadToTurn(buildExternalModelId("provider", "model"), false, true, true, {}), false);
});

test("full access cannot defer when another chat model prevents swapping or status is unknown", () => {
  assert.equal(deferImageLoadToTurn("local/chat", false, true, false, {}), false);
  assert.equal(deferImageLoadToTurn("local/chat", false, true, undefined, {}), false);
});

test("an incomplete plan cannot defer a load even after staging every listed file", () => {
  for (const entries of [[], [{ repo_id: "a/A", files: ["model.gguf"] }]]) {
    const plan = { plan_failed: true, entries };
    assert.equal(deferImageLoadToTurn("local/chat", false, true, true, plan), false);
  }
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /void loadPick\(pending, plan\.plan, undefined, pickToast\.take\(preparing\.current\)\)/);
  assert.match(dialog, /staged\.current = \{\s*pick: taken,\s*plan: choice\.plan,/);
});

test("a local Create image turn offers the swap-aware native tool with the picked generator, unforced", () => {
  const base: Parameters<typeof withLocalCreateImage>[0] = {
    enable_tools: true,
    enabled_tools: ["web_search", "generate_image"],
  };
  assert.deepEqual(withLocalCreateImage(base, "org/flux:flux-Q4_K.gguf"), {
    ...base,
    image_generator: "org/flux:flux-Q4_K.gguf",
  });
  for (const off of [
    { enable_tools: false, enabled_tools: ["generate_image"] },
    { enable_tools: true, enabled_tools: ["web_search"] },
  ]) {
    assert.equal(withLocalCreateImage(off, "org/flux"), off);
  }
  const paid = "external::p1::gpt-image-2.6-flare";
  assert.equal("confirm_paid_images" in withLocalCreateImage(base, paid), false);
  assert.equal(withLocalCreateImage(base, paid, false).confirm_paid_images, false);
  assert.equal("confirm_paid_images" in withLocalCreateImage(base, "org/flux", false), false);
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /if \(createImageOn && !isExternalRequest && localCreateImageSwapAllowed\(\)\) \{\s*createImageGenerator = await createImageGeneratorForTurn\(\);[\s\S]{0,260}?else if \(!createImageGenerator\)/,
  );
  assert.match(adapter, /if \(createImageGenerator\) \{[\s\S]{0,250}?requestPayload = withLocalCreateImage\(requestPayload, createImageGenerator, askBeforePaid, build\);/);
  const ready = readSrc("features/chat/create-image-ready.ts");
  assert.match(ready, /return isAccountOwner\(\) && getFullAccessAllowed\(\);/);
  assert.match(ready, /useCreateImageStore\.getState\(\)\.setGenerator\(resident\);\s*return resident;/);
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /\.setGenerator\(generatorName\(pick\.repoId, pick\.filename\), null, pick\.fullModel \? "full"/);
  assert.match(
    readSrc("features/chat/create-image-model-picker.tsx"),
    /useCreateImageConfirmStore\.setState\(\{ latest: pick \}\);\s*useCreateImageStore\.getState\(\)\.setGenerator\(generatorName\(loaded\.repoId, pick\.filename \?\? loaded\.filename\)\);/,
  );
});

test("a Create image load sends the Hub token and reports a failure that arrives after the POST", () => {
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /loadDiffusionModel\(\{\s*\.\.\.loadRequest\(pick\),\s*hf_token: hfApiToken\(getHfToken\(\)\)/);
  assert.match(dialog, /progress = await getDiffusionLoadProgress\(\);/);
  assert.match(dialog, /if \(progress\.phase === "error"\) \{\s*fail\(progress\.error \?\? "The image model failed to load\."\);/);
});

test("a download plan that could not list every file always asks first", () => {
  const dialog = readSrc("features/chat/create-image-download-dialog.tsx");
  assert.match(dialog, /const unverified = plan\.status === "ready" && plan\.plan\.plan_failed === true;/);
  assert.match(dialog, /if \(!choice \|\| plan.status !== "ready" \|\| refusal \|\| unverified\) return;/);
  assert.match(dialog, /!refusal &&\s*!unverified &&\s*!offer &&\s*entries\.length === 0;/);
});

test("Create image is one global switch, synced across windows like the image model it runs on", () => {
  const store = readSrc("features/chat/stores/create-image-store.ts");
  assert.match(store, /enabled: boolean;/);
  assert.match(store, /syncAcrossWindows\(useCreateImageStore\);/);
  // A hosted image edit renders on its own turn; it never turns the global switch on.
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.doesNotMatch(thread, /setEnabled\(true\)/);
  // It turns Deep Research off, which would withhold image_generation and fail the edit.
  assert.match(
    thread,
    /clearStoredDraft\(\);[^\n]*\n[^\n]*\n\s*const runtime = useChatRuntimeStore\.getState\(\);\s*if \(runtime\.deepResearchEnabled\) runtime\.setDeepResearchEnabled\(false\);\s*setPendingImageEditReference\(/,
  );
  // Context usage prices the same tools the send offers.
  assert.match(
    readSrc("features/chat/runtime-provider.tsx"),
    /currentContextUsageSettingsKey\(state, browserTools, globalSystemPromptKey, generativeUi, createImageEnabled\)/,
  );
  assert.match(
    readSrc("features/chat/api/chat-adapter.ts"),
    /localMediaToolsForTurn\(\{\s*\.\.\.state,\s*createImageEnabled: useCreateImageStore\.getState\(\)\.enabled,\s*\}\)/,
  );
});

test("a send names the build that was chosen, until another generator is", async () => {
  const { useCreateImageStore } = await import("../src/features/chat/stores/create-image-store.ts");
  const { setGenerator } = useCreateImageStore.getState();
  const build = () => useCreateImageStore.getState().generatorBuild ?? null;
  setGenerator("org/m", null, "full");
  setGenerator("org/m");
  assert.equal(build(), "full");
  setGenerator("org/m", null, null);
  assert.equal(build(), null);
  setGenerator("org/m", null, "full");
  setGenerator("org/other");
  assert.equal(build(), null);
  setGenerator(null);

  const payload: Parameters<typeof withLocalCreateImage>[0] = { enable_tools: true, enabled_tools: ["generate_image"] };
  assert.equal(withLocalCreateImage(payload, "org/m", true, "sd_cpp").image_generator_build, "sd_cpp");
  assert.equal("image_generator_build" in withLocalCreateImage(payload, "org/m"), false);
});
