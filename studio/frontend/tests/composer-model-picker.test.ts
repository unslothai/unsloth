// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import {
  CONNECTED_TAB,
  DEVICE_TAB,
  FAVORITES_TAB,
  OFF_LEVEL,
  type PickerRow,
  RECOMMENDED_TAB,
  canUpdateGgufVariant,
  chooseQuant,
  dedupeRows,
  downloadedQuants,
  effortLabel,
  filterRows,
  findChosenRow,
  isChatTask,
  isShadowedByActiveCacheRow,
  isTestFixtureRepo,
  SECTION_LABEL,
  localSection,
  mergeChanged,
  nameLooksGguf,
  normalizePathId,
  orderBySection,
  pathMatchesCacheRepo,
  pickerAlignOffset,
  pickerDropOffset,
  pickerMinHeight,
  pickerSide,
  pickerWidth,
  pickerZoomOut,
  quantUpdateCachePath,
  readBounded,
  repoSection,
  rowMatchesCheckpoint,
  sectionsHaveRows,
  sliderLevels,
  sliderValue,
  soleOnDiskVariant,
  sortConnectedRows,
} from "../src/components/assistant-ui/composer-model-picker/picker-model.ts";
import { enText } from "./helpers/en-text.ts";
import { readSrc } from "./helpers/kit.ts";

const row = (over: Partial<PickerRow>): PickerRow => ({
  key: over.id ?? "k",
  id: "unsloth/Qwen3-4B-GGUF",
  label: "Qwen3-4B-GGUF",
  tab: DEVICE_TAB,
  kind: "gguf",
  ...over,
});
const none = () => false;

test("the chosen row matches by id or by a checkpoint alias, on device before Recommended", () => {
  const rows = [
    row({
      key: "hub",
      id: "unsloth/gemma-4-E2B-it-GGUF",
      tab: RECOMMENDED_TAB,
      kind: "hub",
    }),
    row({
      key: "dev",
      id: "unsloth/gemma-4-E2B-it-GGUF",
      aliases: ["/cache/snap"],
    }),
    row({
      key: "ext",
      id: "external::p1::gpt-5",
      tab: CONNECTED_TAB,
      kind: "external",
    }),
  ];
  assert.equal(findChosenRow(rows, "UNSLOTH/gemma-4-E2B-it-GGUF")?.key, "dev");
  assert.equal(findChosenRow(rows, "/cache/snap")?.key, "dev");
  assert.equal(findChosenRow(rows, "external::p1::gpt-5")?.key, "ext");
  assert.equal(
    findChosenRow([rows[0]], "unsloth/gemma-4-E2B-it-GGUF")?.key,
    "hub",
  );
  assert.equal(findChosenRow(rows, null), undefined);
});

test("a tab lists its own rows; Favorites lists each favorite once; search narrows", () => {
  const rows = [
    row({ key: "dev-1", id: "a/Qwen3-4B", label: "Qwen3-4B" }),
    row({
      key: "hub-1",
      id: "a/Qwen3-4B",
      label: "Qwen3-4B",
      tab: RECOMMENDED_TAB,
      kind: "hub",
    }),
    row({ key: "dev-2", id: "a/Llama-3", label: "Llama-3" }),
    row({
      key: "ext-1",
      id: "external::p::gpt",
      label: "gpt-5",
      tab: CONNECTED_TAB,
      kind: "external",
      providerName: "OpenAI",
    }),
  ];
  assert.deepEqual(
    filterRows(rows, DEVICE_TAB, "", none).map((r) => r.key),
    ["dev-1", "dev-2"],
  );
  assert.deepEqual(
    filterRows(rows, CONNECTED_TAB, "openai", none).map((r) => r.key),
    ["ext-1"],
  );
  const favorites = new Set(["a/Qwen3-4B", "external::p::gpt"]);
  assert.deepEqual(
    filterRows(rows, FAVORITES_TAB, "", (r) => favorites.has(r.id)).map(
      (r) => r.key,
    ),
    ["dev-1", "ext-1"],
  );
  assert.deepEqual(
    filterRows(rows, DEVICE_TAB, "llama", none).map((r) => r.key),
    ["dev-2"],
  );
});

test("an on-device model also lists under its maker's tab", () => {
  const rows = [
    row({
      key: "g",
      id: "unsloth/gemma-4-E2B-it-GGUF",
      groups: ["maker:google"],
    }),
    row({ key: "q", id: "unsloth/Qwen3.8-27B-GGUF", groups: ["maker:qwen"] }),
    row({ key: "s", id: "hubertsiuzdak/snac_24khz" }),
  ];
  assert.deepEqual(
    filterRows(rows, "maker:google", "", none).map((r) => r.key),
    ["g"],
  );
  assert.deepEqual(
    filterRows(rows, DEVICE_TAB, "", none).map((r) => r.key),
    ["g", "q", "s"],
  );
});

test("rows dedupe by id, first wins", () => {
  const out = dedupeRows([
    row({ key: "x", id: "A/b" }),
    row({ key: "y", id: "a/B" }),
  ]);
  assert.deepEqual(
    out.map((r) => r.key),
    ["x"],
  );
});

test("only chat tasks list on device; an untagged repo counts as chat", () => {
  assert.equal(isChatTask(null), true);
  assert.equal(isChatTask("image-text-to-text"), true);
  assert.equal(isChatTask("text-to-image"), false);
  assert.equal(isChatTask("text-to-speech"), false);
});

test("a GGUF pick loads a whole quant: preferred, then default, then the first", () => {
  const variants = [
    { quant: "Q8_0", downloaded: true },
    { quant: "Q4_K_M", downloaded: true },
    { quant: "Q2_K", downloaded: true, partial: true },
    { quant: "BF16", downloaded: false },
  ];
  const onDisk = downloadedQuants(variants);
  assert.deepEqual(
    onDisk.map((v) => v.quant),
    ["Q8_0", "Q4_K_M"],
  );
  assert.equal(chooseQuant(onDisk, ["q4_k_m", "Q8_0"])?.quant, "Q4_K_M");
  assert.equal(chooseQuant(onDisk, [null, "BF16"])?.quant, "Q8_0");
  assert.equal(chooseQuant([], ["Q8_0"]), undefined);
});

test("the effort ladder leads with Off when thinking can be turned off", () => {
  assert.deepEqual(
    sliderLevels(["none", "low", "medium", "high"], true).map((l) => l.value),
    [OFF_LEVEL, "low", "medium", "high"],
  );
  assert.deepEqual(
    sliderLevels(["none", "low"], false).map((l) => l.value),
    ["none", "low"],
  );
  assert.equal(sliderValue(false, "high", true), OFF_LEVEL);
  assert.equal(sliderValue(true, "none", true), OFF_LEVEL);
  assert.equal(sliderValue(true, "high", true), "high");
  assert.equal(effortLabel("xhigh"), "Extra High");
  assert.equal(effortLabel("xhigh", "claude-opus-4-6-20260101"), "Max");
});

test("thinking without effort levels is a switch, as Preserve thinking is", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const showThinkingSwitch =\s*ownsReasoning && reasoning\.supportsReasoning && !showEffort;/,
  );
  assert.match(picker, /<SwitchRow\s+label=\{t\("composerModelPicker\.chip\.thinking"\)\}/);
  assert.match(
    picker,
    /<SwitchRow\s+label=\{t\("composerModelPicker\.foot\.preserveThinking"\)\}/,
  );
  assert.match(picker, /<EffortSlider\s+title=\{t\("composerModelPicker\.foot\.effort"\)\}/);
  assert.equal(enText("composerModelPicker.chip.thinking"), "Thinking");
  assert.equal(enText("composerModelPicker.foot.preserveThinking"), "Preserve thinking");
  assert.equal(enText("composerModelPicker.foot.effort"), "Effort");
  const slider = readSrc(
    "components/assistant-ui/composer-model-picker/effort-slider.tsx",
  );
  assert.doesNotMatch(slider, /<canvas/);
  const css = readSrc("index.css");
  assert.match(
    css,
    /\.composer-effort-fill \{\s*background-color: var\(--control-accent\);/,
  );
});

test("a loaded row ejects from its menu and the collapsed view, never its dot", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // A Compare pane has nothing to eject.
  assert.match(picker, /const canEject = !pane \|\| pane\.loaded === true;/);
  // The dot is only a mark: hovering it never turns it into Eject.
  assert.match(picker, /<LoadedDot \/>/);
  assert.doesNotMatch(picker, /Loaded\. Click to eject/);
  assert.match(
    picker,
    /\.\.\.\(\(row\.loaded \|\|\s+\(chosenExternal && row\.id === checkpoint\)\) &&\s+canEject/,
  );
  assert.match(picker, /key: "eject"/);
  assert.match(
    picker,
    /aria-label=\{t\("composerModelPicker\.eject\.named", \{ name: chosenName \}\)\}/,
  );
  assert.equal(enText("composerModelPicker.eject.named", { name: "X" }), "Eject X");
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(page, /eject: handleEject,/);
});

test("a model with no thinking skips the collapsed view and closes once loaded", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const isExpanded =\s+expanded \|\| !chosenName \|\| noThinking \|\| smallScreen;/,
  );
  assert.match(picker, /if \(fresh\) \{\s+closeIfNoThinking\.current\(\);/);
  assert.match(
    picker,
    /\{chosenName && !noThinking && !smallScreen \? \(\s+<Hint label=\{t\("composerModelPicker\.sectionHeader\.collapse"\)\}>/,
  );
  assert.equal(enText("composerModelPicker.sectionHeader.collapse"), "Collapse");
});

test("a picker outside Chat expands too, without changing Chat's stored choice", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const noThinking =\s+!modelLoading &&\s+!\(pane\s+\? ownsReasoning && reasoning\.supportsReasoning/,
  );
  assert.match(picker, /if \(!pane && noThinking && !expanded\) \{\s+setExpanded\(true\);/);
});

test("Run settings open inside the composer picker, not the header picker", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /<ModelLoadSettingsAction/);
  assert.match(picker, /<ModelRowMenu/);
  assert.match(
    picker,
    /openConfig\(modelConfigTarget\(row\.id, meta, row\.label, row\.variant\)\)/,
  );
  assert.match(picker, /<ModelConfigPage/);
  assert.match(picker, /forceReload: true/);
  // The Hub's Run lands here too, now that chat has no header picker.
  assert.match(picker, /rawSource\?\.configRequest/);
  assert.match(
    picker,
    /onConfigRequestAdopted\?\.\(configRequest\.requestId\)/,
  );
  const page = readSrc("features/chat/chat-page.tsx");
  assert.doesNotMatch(page, /openRunSettings/);
  assert.match(
    page,
    /configRequest: modelConfigRequest \?\? ownedConfigRequest,/,
  );
  assert.match(
    page,
    /open:\s+active &&\s+view\.mode !== "compare" &&\s+\(modelSelectorOpen \|\| modelConfigRequest !== null\)/,
  );
});

test("NPU rows carry a Q4NX chip, and say Runs on NPU only where no NPU header does", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /const NPU_QUANT = "Q4NX";/);
  assert.match(picker, /row\.kind === "npu" \? \(\s+<QuantPill quant=\{NPU_QUANT\} \/>/);
  assert.match(
    picker,
    /!\(row\.section === "npu" && listSections\.includes\("npu"\)\) \? \([\s\S]{0,200}NPU_TAG_TEXT\[NPU_CATALOG_TAG\]/,
  );
  assert.doesNotMatch(picker, /"Converted"/);
});

test("exported GGUFs and Q4NX models converted on the Export page share an Exported section", () => {
  assert.match(
    readSrc("components/assistant-ui/composer-model-picker/npu-rows.ts"),
    /section: model\.local \? "exported" : "npu"/,
  );
  assert.equal(enText(SECTION_LABEL.exported), "Exported");
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /exported: "composerModelPicker\.jump\.exported"/);
  assert.equal(enText("composerModelPicker.jump.exported"), "Go to exported models");
  assert.match(picker, /exported: \(\s+<HugeiconsIcon\s+icon=\{FolderExportIcon\}/);
});

test("On Device groups rows like the header picker, NPU and custom folders included", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /useNpuCatalog\(/);
  assert.match(
    picker,
    /device\.push\(\.\.\.npuPickerRows\(npuModels, true\)\)/,
  );
  assert.match(
    readSrc("components/assistant-ui/composer-model-picker/npu-rows.ts"),
    /kind: "npu",[\s\S]*?section: model\.local \? "exported" : "npu"/,
  );
  assert.match(picker, /useCustomFolders\(/);
  assert.match(
    picker,
    /section: localSection\(lora\.source, lora\.baseModel\)/,
  );
  const folders = readSrc(
    "components/assistant-ui/composer-model-picker/custom-folders.tsx",
  );
  assert.match(folders, /addScanFolderToStore/);
  assert.match(folders, /removeScanFolderFromStore/);
  assert.match(folders, /<FolderBrowser/);
});

test("the composer renders the model chip where the Thinking pill was", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /<ComposerModelPicker side=\{menuSide\} \/>/);
  assert.doesNotMatch(thread, /const ReasoningToggle\b/);
  const page = readSrc("features/chat/chat-page.tsx");
  assert.match(
    page,
    /<ComposerModelPickerContext\.Provider value=\{composerPickerSource\}>/,
  );
  assert.match(page, /onPick: handleModelPickerChange,/);
});

test("favorites are one list in both pickers, drawn as stars", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /usePinnedModelsStore\(/);
  assert.match(picker, /usePinnedConnectedModelsStore\(/);
  const full = readSrc(
    "features/model-picker/components/model-selector/pickers.tsx",
  );
  assert.doesNotMatch(full, /\bPinIcon\b/);
  assert.doesNotMatch(full, /pinLabel: "Pin"/);
  const menu = readSrc(
    "features/model-picker/components/model-selector/model-row-menu.tsx",
  );
  assert.match(menu, /pin\.pinned \? StarOffIcon : StarIcon/);
});

test("the picker opens with its list unless the user collapsed it", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.doesNotMatch(picker, /<Popover[^>]*\bmodal\b/);
  assert.match(picker, /localStorage\.getItem\(EXPANDED_KEY\) !== "false"/);
  assert.match(picker, /useState\(readExpanded\)/);
  assert.match(picker, /onClick=\{\(\) => toggleExpanded\(false\)\}/);
});

test("a load opens as the user last left a loaded picker, and an eject expands", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /chosenLoaded && checkpoint \? `\$\{checkpoint\}/);
  assert.match(
    picker,
    /if \(modelLoading\) \{\s+if \(loadingFresh\) \{\s+sawLoad\.current = true;/,
  );
  assert.match(
    picker,
    /setExpanded\(useChatRuntimeStore\.getState\(\)\.pickerExpandLoaded\);/,
  );
  assert.match(
    picker,
    /if \(residentKeyRef\.current\) \{\s+useChatRuntimeStore\.getState\(\)\.setPickerExpandLoaded\(next\);/,
  );
  assert.match(picker, /const expand = \(\) => \{\s+toggleExpanded\(true\);/);
  assert.match(picker, /onClick=\{\(\) => toggleExpanded\(false\)\}/);
  assert.doesNotMatch(picker, /MODEL_EXPANDED_KEY/);
  const store = readSrc("features/chat/stores/chat-runtime-store.ts");
  assert.match(
    store,
    /pickerExpandLoaded: loadBool\(PICKER_EXPAND_LOADED_KEY, false\)/,
  );
});

test("On Device sections follow the header picker's buckets and order", () => {
  assert.equal(repoSection("unsloth/gemma-4-E2B-it-GGUF"), "unsloth");
  assert.equal(repoSection("Qwen/Qwen3-8B"), "other");
  assert.equal(localSection("training", undefined), "fineTuned");
  assert.equal(localSection("exported", undefined), "exported");
  assert.equal(localSection("local", "LM Studio"), "lmstudio");
  assert.equal(localSection("local", "Local models"), "modelsDir");
  assert.equal(localSection("local", "Ollama"), "custom");
  assert.equal(localSection("local", "Custom Folders"), "custom");
  const ordered = orderBySection([
    { id: "a", section: "custom" as const },
    { id: "b", section: "unsloth" as const },
    { id: "c", section: "npu" as const },
    { id: "d", section: "unsloth" as const },
    { id: "e", section: "recommended" as const },
    { id: "f", section: "fineTuned" as const },
    { id: "g", section: "exported" as const },
  ]);
  assert.deepEqual(
    ordered.map((row) => row.id),
    ["b", "d", "c", "g", "f", "a", "e"],
  );
});

test("a quant still resolving never overrides a newer pick", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /listing \?\? \(await rowQuants\(target\)\);\s+if \(pickSeq\.current !== seq \|\| resolveGen\.current !== gen\) \{\s+return;/,
  );
  assert.match(
    picker,
    /if \(list\.length === 1 && !list\[0\]\.is_strata_ple\) \{\s+if \(pickSeq\.current === seq\)/,
  );
  assert.match(picker, /const seq = supersede\(\);/);
});

test("arrow keys step over disabled lookup-table quants in both pickers", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /"\[data-row-index\], \[data-quant-option\]:not\(:disabled\)"/);
  const pickers = readSrc("features/model-picker/components/model-selector/pickers.tsx");
  assert.match(pickers, /return el instanceof HTMLButtonElement && el\.disabled;/);
  assert.match(pickers, /while \(isDisabledOption\(optionKeys\[nextIndex\]\)\) \{/);
});

test("composer search keeps Mac-native repos, as the header picker did", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /discoverListsCheckpoints\(\s+isMac,[\s\S]{0,240}?\) &&\s+isRecommendableFormat\(r\.id, r\.isGguf, true, r\.quantMethod\)/,
  );
});

test("the list and its quants load before the picker is first opened", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /scheduleIdleTask\(\(\) => setPrefetch\(true\)\)/);
  assert.match(
    picker,
    /useChatPickerInventory\(\{ enabled: open \|\| prefetch \}\)/,
  );
  // Compare panes mount several pickers: only the page's own reads ahead.
  assert.match(picker, /const prefetchable = source !== null && !pane && pageActive;/);
  // Preloaded rows must not start the per-repo Hub update check: that waits for an open.
  assert.match(
    picker,
    /if \(!\(online && everOpened\)\) \{\s+return;\s+\}\s+const due = rows\.filter/,
  );
});

test("each open refreshes a stale list", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /if \(open\) \{\s+setEverOpened\(true\);\s+void refreshInventoryIfOlderThan\(INVENTORY_FRESHNESS_WINDOW_MS\);\s+\}\s+\}, \[open, refreshInventoryIfOlderThan\]\);/,
  );
});

test("quants are read once per refresh, reread on reopen when stale or failed, and the newest read wins", async (t) => {
  t.mock.timers.enable({ apis: ["Date"] });
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const from = picker.indexOf("  const quantReads = useRef");
  const end = "  }, [open, prefetch, rows, cachedRefresh, loraList]);";
  const to = picker.indexOf(end, from);
  assert.ok(from > 0 && to > from);
  const render = new Function(
    "scope",
    `with (scope) {${stripTypeScriptTypes(picker.slice(from, to + end.length))}}`,
  );

  const requested: string[][] = [];
  let shown = new Map<string, string[]>();
  let answer: string[] | null = ["Q4"];
  let landStalled = (_quants: string[]) => {};
  let failStalled = () => {};
  const refs: { current: unknown }[] = [];
  const seen: unknown[][] = [];
  const loraList = {};
  const rows = [
    { key: "export", kind: "localGguf" },
    { key: "repo", kind: "gguf" },
  ];
  let cachedRefresh: number | null = 1;
  const show = async (open: boolean) => {
    let ref = 0;
    let effect = 0;
    render({
      open,
      prefetch: false,
      rows,
      cachedRefresh,
      loraList,
      mergeChanged,
      INVENTORY_FRESHNESS_WINDOW_MS: 30_000,
      QUANT_READ_CHUNK: 64,
      QUANT_READ_WORKERS: 6,
      useRef: (initial: unknown) => {
        refs[ref] ??= { current: initial };
        return refs[ref++];
      },
      useEffect: (run: () => void, deps: unknown[]) => {
        const at = effect++;
        if (!seen[at] || deps.some((dep, i) => dep !== seen[at][i])) {
          seen[at] = deps;
          run();
        }
      },
      quantTarget: (r: { key: string }) => ({ id: r.key, localPath: null }),
      listLocalGgufVariants: async (targets: { id: string }[]) => {
        if (targets.length > 0) {
          requested.push(targets.map(({ id }) => id));
        }
        return targets.map(() => answer);
      },
      parseQuants: (_target: unknown, quants: string[]) => ({
        quants,
        partials: [],
      }),
      rowQuants: () =>
        new Promise((resolve, reject) => {
          landStalled = (quants) => resolve({ quants, partials: [] });
          failStalled = () => reject(new Error("unreadable"));
        }),
      readBounded,
      useHfTokenStore: { getState: () => ({ token: "" }) },
      setDiskQuants: (
        update: (prev: Map<string, string[]>) => Map<string, string[]>,
      ) => {
        shown = update(shown);
      },
      setDevicePartials: () => undefined,
    });
    await new Promise((resolve) => setImmediate(resolve));
  };

  await show(true);
  await show(false);
  t.mock.timers.tick(10_000);
  await show(true);
  await show(false);
  assert.deepEqual(requested, [["export", "repo"]]);
  t.mock.timers.tick(30_000);
  await show(true);
  assert.deepEqual(requested, [["export", "repo"], ["export"]]);

  // A read still stalled when the next one answers must not land over it.
  await show(false);
  t.mock.timers.tick(30_000);
  answer = null;
  await show(true);
  await show(false);
  t.mock.timers.tick(30_000);
  answer = ["Q8"];
  await show(true);
  assert.deepEqual(shown.get("export"), ["Q8"]);
  landStalled(["Q4"]);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(shown.get("export"), ["Q8"]);

  // A failed read keeps the quants shown and is due on the next open, however soon.
  await show(false);
  t.mock.timers.tick(30_000);
  answer = null;
  await show(true);
  failStalled();
  await show(false);
  assert.deepEqual(shown.get("export"), ["Q8"]);
  answer = ["Q6"];
  await show(true);
  assert.deepEqual(shown.get("export"), ["Q6"]);

  // A download or delete clears the refresh time until the rescan lands: one read, not two.
  requested.length = 0;
  cachedRefresh = null;
  await show(true);
  cachedRefresh = 2;
  await show(true);
  assert.deepEqual(requested, [["repo"]]);
});

test("resident rows key, pick and eject by their serving checkpoint", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /const servedAs = .*=> m\.checkpoint \?\? m\.id;/);
  assert.match(picker, /key: `loaded:\$\{checkpoint\}`,\s+id: checkpoint,/);
  assert.match(picker, /loadedId: servedAs\(hit\)/);
});

test("connected models keep their Model settings dialog", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /<ConnectedModelSettingsDialog/);
  assert.match(picker, /onConfigure=\{\(\) => openConnectedSettings\(row\)\}/);
});

test("quant lookups send the HF token and keep partial quants in download offers", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const token = useHfTokenStore\.getState\(\)\.token \|\| undefined;\s+const res = await listGgufVariants\(target\.id, token,/,
  );
  assert.match(picker, /\(v\) => target\.remote \|\| v\.partial !== true/);
});

test("On Device sort and format filter follow the header picker's options", async () => {
  const { matchesFormat, sortDeviceRows } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  const row = (
    label: string,
    format: "gguf" | "mlx" | "checkpoint" | undefined,
    sizeBytes: number,
    updatedAt: number,
  ) => ({
    key: label,
    id: label,
    label,
    tab: DEVICE_TAB,
    kind: "gguf" as const,
    format,
    sizeBytes,
    updatedAt,
  });
  const rows = [
    row("b", "gguf", 5, 1),
    row("a", "mlx", 9, 3),
    row("c", "checkpoint", 1, 2),
  ];
  assert.deepEqual(
    sortDeviceRows(rows, "name", () => -1).map((r) => r.label),
    ["a", "b", "c"],
  );
  assert.deepEqual(
    sortDeviceRows(rows, "size", () => -1).map((r) => r.label),
    ["a", "b", "c"],
  );
  // The arrow flips each key from its first direction.
  assert.deepEqual(
    sortDeviceRows(rows, "name", () => -1, true).map((r) => r.label),
    ["c", "b", "a"],
  );
  assert.deepEqual(
    sortDeviceRows(rows, "size", () => -1, false).map((r) => r.label),
    ["c", "b", "a"],
  );
  assert.deepEqual(
    sortDeviceRows(rows, "recent", (r) => (r.label === "c" ? 10_000 : -1)).map(
      (r) => r.label,
    ),
    ["c", "a", "b"],
  );
  const sec = 1_700_000_000;
  const recent = [
    row("old-load", "gguf", 1, sec),
    row("new-download", "gguf", 1, sec + 3600),
    row("never-loaded", "gguf", 1, sec + 60),
  ];
  const loadedAt = (when: number) => (r: { label: string }) =>
    r.label === "old-load" ? when * 1000 : -1;
  assert.deepEqual(
    sortDeviceRows(recent, "recent", loadedAt(sec + 1800)).map((r) => r.label),
    ["new-download", "old-load", "never-loaded"],
  );
  assert.deepEqual(
    sortDeviceRows(recent, "recent", loadedAt(sec + 7200)).map((r) => r.label),
    ["old-load", "new-download", "never-loaded"],
  );
  assert.deepEqual(
    rows.filter((r) => matchesFormat(r, "safetensors")).map((r) => r.label),
    ["c"],
  );
  assert.equal(matchesFormat({ kind: "npu", format: undefined }, "npu"), true);
  assert.equal(matchesFormat({ kind: "gguf", format: "gguf" }, "mlx"), false);
});

test("the composer picker carries the header picker's remaining row actions", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // Own models delete and reveal.
  assert.match(picker, /deleteFineTunedModel\(/);
  assert.match(picker, /revealFineTunedModel\(/);
  assert.match(picker, /DELETABLE_LOCAL_SOURCES\.has\(local\.source\)/);
  // Interrupted downloads stay listed and resume.
  assert.match(picker, /isDownloaded: !row\.partial/);
  assert.match(picker, /remote: row\.partial === true/);
  // GGUF updates go through the download manager.
  assert.match(picker, /downloadManager\.requestStart\(/);
  assert.match(picker, /<TransportConflictDialog/);
  // Eject all, connected info and copy, the Hub hint and a removed connection's name.
  assert.match(picker, /source\?\.ejectAll\(\)/);
  assert.match(picker, /<ConnectedModelInfoDialog/);
  assert.match(picker, /t\("composerModelPicker\.row\.copyModelId"\)/);
  assert.equal(enText("composerModelPicker.row.copyModelId"), "Copy model ID");
  assert.match(picker, /<HubFailureHint/);
  assert.match(picker, /missingExternalModel\(/);
  // MLX repos list their variants and pick as checkpoints.
  assert.match(picker, /mlx: res\?\.variant_format === "mlx"/);
  // Load times are stamped here now that Chat has no header picker.
  assert.match(
    picker,
    /useModelLoadTimes\(\s*loadStampId\(checkpoint, isExternalModelId\(checkpoint\) \|\| source\?\.loaded\),?\s*\)/,
  );
});

test("on-device row menus open with the model's details", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /<ModelFacts\s+facts=\{modelFacts\(/);
  for (const [key, label] of [
    ["quant", "Quant"],
    ["diskSpace", "Disk space"],
    ["parameters", "Parameters"],
    ["supports", "Supports"],
  ]) {
    assert.match(picker, new RegExp(`\\[translate\\("composerModelPicker\\.facts\\.${key}"\\)`));
    assert.equal(enText(`composerModelPicker.facts.${key}`), label);
  }
  // The format rides on the quant ("UD-Q4_K_XL GGUF"); the section is not repeated.
  assert.match(
    picker,
    /\[translate\("composerModelPicker\.facts\.quant"\), withFormat\(onDisk\[0\]\.quant\)\]/,
  );
  assert.doesNotMatch(picker, /\["From"/);
  const menu = readSrc(
    "features/model-picker/components/model-selector/model-row-menu.tsx",
  );
  assert.match(menu, /details \? "w-60" : "w-48"/);
});

test("the details menu shows modalities with the Model Hub's coloured icons", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /<CapabilityGlyph\s+capability=\{c\}\s+className=\{glyphScale\(c\.key, c\.label\)\}/,
  );
  assert.match(picker, /detectHubCapabilities\(undefined, task, id\)/);
});

test("an MLX variant's gear keeps its format, and exported GGUFs delete per quant", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /ggufMeta\(row, variant, onDisk, isGguf, hasVision\)/);
  assert.match(picker, /variant\.downloaded === true,\s+!offer\.mlx,/);
  assert.match(picker, /onDisk && \(row\.gguf \|\| exportedGguf\)/);
  assert.match(
    picker,
    /source: "exported",\s+exportType: "gguf",\s+ggufVariant: variant\.quant,/,
  );
});

test("the details menu lists every modality, preferring the backend's flags", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /known\?\.hasVideoInput/);
  assert.match(picker, /known\?\.speaks/);
  assert.match(picker, /known\?\.hasAudioInput \|\| known\?\.isAudio/);
  assert.match(picker, /"diffusion",\s+"embedding",/);
});

test("a search that finds only a custom-folder model is not reported empty", () => {
  const cedar = row({
    id: "/models/Cedar-7B",
    kind: "local",
    section: "custom",
  });
  const sections = ["unsloth", "fineTuned", "custom"] as const;
  assert.equal(sectionsHaveRows([...sections], [cedar]), true);
  assert.equal(sectionsHaveRows([...sections], []), false);
  // A row outside the listed sections does not count.
  assert.equal(sectionsHaveRows(["unsloth"], [cedar]), false);
});

test("the composer picker follows Settings > Chat > Model selection", () => {
  const src = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  for (const setting of [
    "expandQuantizations",
    "showAllQuantizations",
    "fitOnDeviceOnly",
    "showMemoryBar",
  ]) {
    assert.match(
      src,
      new RegExp(`(?:\\bs|getState\\(\\))\\.${setting}\\b`),
      `${setting} is not read`,
    );
  }
});

test("a downloaded MLX repo still resolves its precision folder", () => {
  const src = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // Discover rows list MLX variants whether or not they are on disk.
  assert.match(
    src,
    /row\.kind === "hub" && \(row\.hub\?\.isGguf \|\| row\.format === "mlx"\)/,
  );
  // On Device rows resolve one too, and a plain snapshot falls back to loading whole.
  assert.match(src, /row\.kind === "cached" && row\.format === "mlx"/);
  assert.match(src, /row\.kind === "cached" && !\(mlx && quant\)/);
  // A favorite folder still on disk survives a Hub listing that fails.
  assert.match(src, /if \(!favorite \|\| !onDeviceMlx\(row\)\) \{\s*return null;\s*\}\s*const onDisk = await rowQuants\(\{\s*\.\.\.target,\s*remote: false,\s*everyQuant: false,\s*\}\)\.catch\(\(\) => null\);\s*return onDisk\?\.mlx &&\s*onDisk\.quants\.some\(\(v\) => v\.quant\.toLowerCase\(\) === favorite\)\s*\? onDisk\s*: null;/);
  assert.match(src, /\)\) \?\? listing;\s*\}\s*listing \?\?= await favoriteListingOnDisk\(row, target\);/);
  assert.match(src, /\} = listing \?\? \(await rowQuants\(target\)\);/);
});

test("cached MLX repos offer their precisions, plain snapshots load whole, and favorites show quant offers", () => {
  const src = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // As the header picker: an MLX repo with precision folders expands into them.
  assert.match(src, /\(row\.kind === "cached" \|\|\s+offerAll \|\|/);
  assert.match(src, /\(row\.kind === "cached" && row\.format === "mlx"\);/);
  // With none, the cached copy loads whole (it may be partial, so cachedMeta, not the hub meta).
  assert.match(
    src,
    /row\.kind === "cached" \? cachedMeta\(row\) : wholeHubMeta\(row\)/,
  );
  // The Favorites wrapper renders an open offer as the plain list does.
  const fav = src.slice(src.indexOf("{...drag.rowProps(favoriteKey)}"));
  assert.match(fav.slice(0, 900), /\{quantList\}/);
  assert.match(src, /const quantList = offerOpen \? \(\s+renderOffer\(row\)/);
});

test("Discover keeps rows the Hub search matched by maker alias", () => {
  const gemma = row({
    id: "unsloth/gemma-4-E2B-it-GGUF",
    label: "gemma-4-E2B-it-GGUF",
    tab: RECOMMENDED_TAB,
    kind: "hub",
  });
  // A plain text filter drops it: "google" is in neither the id nor the label.
  assert.deepEqual(filterRows([gemma], RECOMMENDED_TAB, "google", none), []);
  assert.deepEqual(
    filterRows(
      [gemma],
      RECOMMENDED_TAB,
      "google",
      none,
      (r) => r.kind === "hub",
    ),
    [gemma],
  );
});

test("the open picker has one fixed height on every tab, whatever each tab lists", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /configTarget \|\| isExpanded\s+\? "h-\(--composer-picker-min-h\) max-h-\[var\(--picker-floor,calc\(100dvh-16px\)\)\]"/,
  );
  const pickerCss = readSrc("index.css");
  assert.doesNotMatch(pickerCss, /^\s*--picker-floor:/m);
  assert.match(
    picker,
    /openSide !== "bottom" &&\s+"\[--picker-floor:var\(--radix-popover-content-available-height\)\]"/,
  );
  const css = readSrc("index.css");
  assert.match(
    css,
    /--composer-picker-min-h: min\(calc\(var\(--picker-min-base, 440px\) \* var\(--ui-space-scale, 1\) \* var\(--picker-zoom-out, 1\)\), var\(--picker-floor, calc\(100dvh - 16px\)\)\);/,
  );
  assert.doesNotMatch(css, /--composer-picker-max-h/);
  assert.match(picker, /composer-model-list flex min-h-0 flex-1 flex-col/);
  // The model in use keeps a hover look, a hair darker than a hovered row.
  assert.match(
    picker,
    /rowCurrent \? CURRENT_ROW_BG : rowActive && "bg-sidebar-accent"/,
  );
});

test("the picker height follows the screen: 420px short landscape, 440px most windows, up to 540px on very large monitors", () => {
  assert.equal(pickerMinHeight(1366, 768, 1), 420);
  assert.equal(pickerMinHeight(1280, 640, 1), 420);
  assert.equal(pickerMinHeight(1440, 900, 1), 420);
  assert.equal(pickerMinHeight(1920, 1080, 1), 440);
  assert.equal(pickerMinHeight(1728, 1000, 1), 440);
  assert.equal(pickerMinHeight(390, 844, 1), 440);
  assert.equal(pickerMinHeight(2560, 1230, 1), 490);
  assert.equal(pickerMinHeight(2560, 1380, 1), 540);
  assert.equal(pickerMinHeight(2560, 1600, 1), 540);
  // 1366x768 at 67% zoom.
  assert.equal(pickerMinHeight(2039, 1146, 1.49), 420);
  // A 1080p window zoomed out to 50% is still a 1080p screen.
  assert.equal(pickerMinHeight(3840, 2160, 2), 440);
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /"--picker-min-base": `\$\{pickerMinBase\}px`/);
});

test("opening down, a panel short of room rides up over the composer", () => {
  assert.equal(pickerDropOffset(480, 420, 900), -8);
  assert.equal(pickerDropOffset(400, 300, 900), 8);
  // Taller than the window: pinned 8px from its top.
  assert.equal(pickerDropOffset(500, 2000, 900), -492);
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /sideOffset=\{dropsDown \? dropOffset : PICKER_GAP\}/);
  assert.doesNotMatch(picker, /--picker-room/);
  assert.match(
    picker,
    /pickerDropOffset\(rect\.bottom, panel\.offsetHeight, window\.innerHeight\)/,
  );
});

test("the picker's side is fixed per opening by the trigger, not the panel", () => {
  const vh = 900;
  // New chat (prefers below): a centred composer opens down, one near the foot opens up.
  assert.equal(pickerSide("bottom", { top: 500, bottom: 530 }, vh), "bottom");
  assert.equal(pickerSide("bottom", { top: 760, bottom: 790 }, vh), "top");
  // A docked composer opens up, unless the window leaves it under 180px above.
  assert.equal(pickerSide("top", { top: 840, bottom: 870 }, vh), "top");
  assert.equal(pickerSide("top", { top: 120, bottom: 150 }, vh), "bottom");
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // Radix's flip would re-judge the side whenever a tab or search changes the height.
  assert.match(picker, /side=\{openSide\}\s+avoidCollisions=\{false\}/);
});

test("the picker list glides to its new height instead of jumping", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // The element, not the ref: the panel mounts after the picker renders.
  assert.match(picker, /useAnimatedListHeight\(listEl\);/);
  assert.match(picker, /setListEl\(node\);/);
  assert.match(picker, /ref=\{attachList\}/);
  const glide = readSrc(
    "components/assistant-ui/composer-model-picker/animated-height.ts",
  );
  // Before paint, from the height on screen, and never under reduced motion.
  assert.match(glide, /new MutationObserver\(glide\)/);
  // The observer fires after the rows change, so at rest it starts from the remembered height.
  assert.match(
    glide,
    /const from = el\.style\.height \? el\.getBoundingClientRect\(\)\.height : shown;/,
  );
  assert.match(glide, /prefers-reduced-motion: reduce/);
});

test("each sort direction has words for its tooltip", async () => {
  const { DEVICE_SORT_DESC, DEVICE_SORT_ORDER } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  // The first direction of each key matches what its rows show before any flip.
  assert.equal(enText(DEVICE_SORT_ORDER.recent.desc), "Newest first");
  assert.equal(enText(DEVICE_SORT_ORDER.size.desc), "Largest first");
  assert.equal(enText(DEVICE_SORT_ORDER.name.asc), "A to Z");
  assert.deepEqual(DEVICE_SORT_DESC, { recent: true, size: true, name: false });
});

test("the composer's Run settings keep Always load and the save status in their own row", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.doesNotMatch(picker, /dense=\{true\}/);
  const page = readSrc(
    "features/model-picker/components/model-config-page.tsx",
  );
  assert.doesNotMatch(page, /alwaysLoad=\{/);
  assert.match(page, /aria-label=\{t\("modelConfigPage\.alwaysLoad\.full"\)\}/);
  assert.equal(enText("modelConfigPage.alwaysLoad.full"), "Always load with these settings");
  const css = readSrc("index.css");
  // The footer sits at the panel's foot when the settings are short.
  assert.match(
    css,
    /\.composer-run-settings \[data-pinned-footer\] \{\s+margin-top: auto;/,
  );
});

test("a finished Discover search with no eligible results stays empty", async () => {
  const { discoverUsesFallback } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  // Browsing, or a search still waiting on results, shows the chat model list.
  assert.equal(discoverUsesFallback("", 0), true);
  assert.equal(discoverUsesFallback("", 12), true);
  assert.equal(discoverUsesFallback("whisper", 0), true);
  // Results came back but the filters rejected them all: no fallback, so "No models found".
  assert.equal(discoverUsesFallback("whisper", 7), false);
});

test("MLX repos marked only by their card resolve as MLX, on device and on Discover", async () => {
  const { hasMlxCardTag, isMlxId } = await import(
    "../src/features/hub/lib/format-filters.ts"
  );
  assert.equal(
    isMlxId("someone/Llama-4bit", hasMlxCardTag({ tags: ["mlx"] })),
    true,
  );
  assert.equal(
    isMlxId("someone/Llama-4bit", hasMlxCardTag({ libraryName: "mlx" })),
    true,
  );
  assert.equal(
    isMlxId("someone/Llama-4bit", hasMlxCardTag({ tags: [] })),
    false,
  );
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /hasMlxCardTag\(\{ tags: repo\.tags, libraryName: repo\.library_name \}\)/,
  );
  assert.match(
    picker,
    /isMlxId\(m\.id, mlxTaggedHub\.has\(m\.id\.toLowerCase\(\)\)\)/,
  );
  // The composer's own name-only rule is gone.
  assert.doesNotMatch(picker, /const isMlxId = /);
});

test("a per-quant delete reconciles quant favorites and settings keep the vision verdict", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const del = picker.slice(
    picker.indexOf("const deleteQuantFor"),
    picker.indexOf("const openConnectedSettings"),
  );
  assert.match(del, /reconcileGgufPinsAfterDelete\(\s*repo\.repo_id,/);
  assert.match(picker, /ggufMeta\(row, variant, onDisk, isGguf, hasVision\)/);
  assert.match(
    picker,
    /!offer\.mlx,\s*offer\.hasVision \?\? row\.gguf\?\.has_vision,\s*(reserveMenu,\s*)?\)/,
  );
  assert.match(picker, /!mlx,\s*hasVision \?\? row\.gguf\?\.has_vision,\s*\)/);
});

test("the search ignores IME confirmation keys, and Chat keeps an adopted handoff until the picker closes", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /event\.nativeEvent\.isComposing \|\| event\.keyCode === 229/,
  );
  const chat = readSrc("features/chat/chat-page.tsx");
  assert.match(
    chat,
    /configRequest: modelConfigRequest \?\? ownedConfigRequest,/,
  );
  assert.match(
    chat,
    /if \(handoffOwnsPicker && !modelSelectorOpen\) setOwnedConfigRequest\(null\);/,
  );
});

test("Compare panes pick through the composer picker, each with its own thinking and no eject", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const header = page.slice(
    page.indexOf("function GeneralCompareHeader"),
    page.indexOf("function generalCompareLabels"),
  );
  assert.match(
    header,
    /<ComposerModelPicker\s+side="bottom"\s+align=\{side === "left" \? "start" : "end"\}/,
  );
  assert.match(
    header,
    /selection: \{\s*id: value,\s*ggufVariant: selectedGgufVariant \?\? null,\s*config: selectedConfig \?\? null,[^}]*reasoningPane: side === "left" \? "model1" : "model2",\s*\}/,
  );
  assert.doesNotMatch(header, /<ModelSelector/);
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const checkpoint = pane \? pane\.id : runtimeCheckpoint;/,
  );
  assert.match(
    picker,
    /const ownsReasoning = !pane \|\| pane\.reasoningPane !== undefined;[\s\S]*const reasoningChip = ownsReasoning && !ownModel \? reasoning\.chipLabel : null;/,
  );
  assert.match(picker, /const chosenLoaded = pane\s*\? pane\.loaded === true/);
  // Reopened Run settings start from the pane's own config, not the saved one.
  assert.match(
    picker,
    /initialConfig=\{\s*pane\?\.config &&\s*modelConfigTargetIsResident\(\{\s*target: configTarget,\s*selectedId: pane\.id,/,
  );
});

test("a plain Compare pick runs with the model's saved settings", () => {
  const page = readSrc("features/chat/chat-page.tsx");
  const header = page.slice(
    page.indexOf("function GeneralCompareHeader"),
    page.indexOf("function generalCompareLabels"),
  );
  assert.match(
    header,
    /meta\.config \|\| meta\.source === "external"\s*\? null\s*: resolveInitialConfig\(id, meta\.ggufVariant\);/,
  );
  assert.match(
    header,
    /remembered\?\.remembered \? \{ \.\.\.meta, config: remembered\.config \} : meta,/,
  );
});

test("Compare and the API page always show the picker's dropdown chevron", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.equal(
    picker.match(
      /\{\(chipName \|\| modelLoading \|\| pending\) && !pane \? null : \(\s*<HugeiconsIcon\s*icon=\{ChevronDownStandardIcon\}/g,
    )?.length,
    1,
  );
});

test("a folder row the scan calls GGUF lists its quants", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /!lora\.isDirectGguf &&\s*!lora\.ggufBase &&\s*\(lora\.isGguf === true \|\|/,
  );
  assert.match(picker, /lora\.isDirectGguf \|\|\s*lora\.isGguf \|\|/);
});

test("the picker slides back inside a narrow window instead of hanging off its edge", () => {
  // A phone: the chip ends at 295px, so a 343px end-aligned panel would start at -48px.
  assert.equal(
    pickerAlignOffset("end", { left: 267, right: 295 }, 404, 375),
    -56,
  );
  // Compare's left pane opens rightward and would overrun the right edge.
  assert.equal(
    pickerAlignOffset("start", { left: 60, right: 200 }, 404, 420),
    -36,
  );
  // With room, the panel stays on its trigger.
  assert.equal(
    pickerAlignOffset("end", { left: 900, right: 1050 }, 404, 1280),
    0,
  );
  assert.equal(
    pickerAlignOffset("start", { left: 300, right: 450 }, 404, 1280),
    0,
  );
  assert.equal(pickerAlignOffset("end", null, 404, 375), 0);
  assert.equal(pickerAlignOffset("end", { left: 0, right: 0 }, 520, 2000), 0);
  assert.match(
    readSrc(
      "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
    ),
    /pickerAlignOffset\(align, rect, panel\.offsetWidth, window\.innerWidth\)/,
  );
});

test("the picker caps at 520px on a big screen but keeps its on-screen size zoomed out", () => {
  assert.equal(pickerWidth(390, 1), 360);
  assert.equal(pickerWidth(1440, 1), 432);
  assert.equal(pickerWidth(2560, 1), 520);
  assert.equal(pickerWidth(960, 1), 360);
  assert.equal(pickerWidth(960, 1.25), 450);
  // 1512px window at 50% zoom.
  const zoomOut = pickerZoomOut(3024, 1512, null);
  assert.equal(zoomOut, 2);
  assert.equal(Math.round(pickerWidth(3024, 1, zoomOut) / zoomOut), 454);
  assert.equal(pickerZoomOut(1512, 1512, null), 1);
  assert.equal(pickerZoomOut(1008, 1512, null), 1);
  assert.equal(pickerZoomOut(1500, 1512, null), 1);
  assert.equal(pickerZoomOut(2257, 1512, 0.5), 2);
  assert.equal(pickerZoomOut(1512, 1512, 1.25), 1);
  const css = readSrc("index.css");
  assert.match(
    css,
    /\.composer-model-picker \{\s+--composer-picker-w: clamp\(calc\(360px \* var\(--ui-space-scale, 1\)\), 30vw, calc\(520px \* var\(--ui-space-scale, 1\) \* var\(--picker-zoom-out, 1\)\)\);/,
  );
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /w-\(--composer-picker-w\)/);
  assert.match(picker, /"--picker-zoom-out": pickerZoomOutState/);
  assert.match(
    picker,
    /pickerWidth\(\s+window\.innerWidth,\s+\(scale \* pickerSize\.scale\) \/ 100,\s+zoomOut,\s+pickerSize\.width,\s+\)/,
  );
});

test("a set picker width is capped by the window; Element size redeclares every root scale token", () => {
  assert.equal(pickerWidth(2560, 1, 1, 900), 900);
  assert.equal(pickerWidth(2560, 1, 2, 900), 1800);
  assert.equal(pickerWidth(800, 1, 1, 900), 768);
  const css = readSrc("index.css");
  const at = css.indexOf(".composer-model-picker[data-picker-scaled] {");
  assert.ok(at !== -1);
  const block = css.slice(at, css.indexOf("}", at));
  const decls = [...block.matchAll(/^\s+(--[a-z0-9-]+): (.+);$/gm)];
  assert.ok(decls.length > 40);
  for (const [, name, value] of decls) {
    if (name === "--ui-font-scale") continue;
    const elsewhere = css.slice(0, at) + css.slice(at + block.length);
    assert.ok(elsewhere.includes(`\t${name}: ${value};`), `${name} matches its root definition`);
  }
  for (const [, name] of css.matchAll(/^\t(--(?:ui-icon-size[a-z-]*|text-[a-z0-9-]+)): calc\([^;]*var\(--ui-font-scale, 1\)\);$/gm)) {
    assert.ok(block.includes(`${name}:`), `${name} is redeclared on the scaled picker`);
  }
});

test("the Connected tab lists every connection's models, favorites then newest first", () => {
  const ext = (id: string, providerId: string, providerName: string) =>
    row({
      key: id,
      id,
      label: id,
      tab: `ext:${providerId}`,
      groups: [CONNECTED_TAB],
      kind: "external",
      providerName,
    });
  const rows = [
    ext("gpt-5", "p2", "OpenAI"),
    ext("claude-opus", "p1", "Anthropic"),
    ext("claude-haiku", "p1", "Anthropic"),
    row({ key: "device", id: "unsloth/Qwen3-4B-GGUF" }),
  ];
  const connected = filterRows(rows, CONNECTED_TAB, "", none);
  // Without versions, the provider's order stands.
  assert.deepEqual(
    sortConnectedRows(connected).map((r) => r.key),
    ["claude-opus", "claude-haiku", "gpt-5"],
  );
  // Newest version first, favorites ahead of it.
  const gpt = [
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.5",
    "gpt-5.6-sol",
    "gpt-6-astra",
    "gpt-6-sol",
  ].map((id) => ext(id, "p2", "OpenAI"));
  assert.deepEqual(
    sortConnectedRows(gpt).map((r) => r.key),
    [
      "gpt-6-astra",
      "gpt-6-sol",
      "gpt-5.6-sol",
      "gpt-5.5",
      "gpt-5.4",
      "gpt-5.4-mini",
    ],
  );
  assert.deepEqual(
    sortConnectedRows(gpt, (r) => r.key === "gpt-5.4")
      .map((r) => r.key)
      .slice(0, 2),
    ["gpt-5.4", "gpt-6-astra"],
  );
  // Last used leads its connection, behind favorites.
  const usedAt = (r: PickerRow) => (r.key === "gpt-5.5" ? 2 : r.key === "gpt-5.4-mini" ? 1 : -1);
  assert.deepEqual(
    sortConnectedRows(gpt, (r) => r.key === "gpt-5.4", usedAt)
      .map((r) => r.key)
      .slice(0, 4),
    ["gpt-5.4", "gpt-5.5", "gpt-5.4-mini", "gpt-6-astra"],
  );
  assert.deepEqual(
    sortConnectedRows(connected, undefined, (r) => (r.key === "gpt-5" ? 9 : r.key === "claude-haiku" ? 5 : -1))
      .map((r) => r.key),
    ["claude-haiku", "claude-opus", "gpt-5"],
  );
  // Each connection keeps its own tab too.
  assert.deepEqual(
    filterRows(rows, "ext:p2", "", none).map((r) => r.key),
    ["gpt-5"],
  );
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /value: CONNECTED_TAB,\s+label: t\("composerModelPicker\.tabs\.connected"\)/,
  );
  assert.equal(enText("composerModelPicker.tabs.connected"), "Connected models");
  // Right after On Device, ahead of the maker tabs.
  assert.match(picker, /value: CONNECTED_TAB,[\s\S]{0,200}?\.\.\.makerTabs,/);
  assert.match(picker, /t\("composerModelPicker\.filter\.fitOnly"\)/);
  assert.equal(enText("composerModelPicker.filter.fitOnly"), "Only show models that fit");
  // A maker gets a tab only with 3+ distinct models.
  assert.match(picker, /const MAKER_TAB_MIN_MODELS = 3;/);
  assert.match(
    picker,
    /entry\.ids\.add\(row\.id\.toLowerCase\(\)\)[\s\S]{0,200}?if \(ids\.size < MAKER_TAB_MIN_MODELS\)/,
  );
});

test("a Discover GGUF lists every quant, so a cached partial is never picked alone", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /offerAll \|\| row\.onDevice \|\| row\.kind === "hub"\s+\? \{ \.\.\.target, remote: true, everyQuant: true \}/,
  );
});

test("maker and connection tabs reorder by drag; a connection sharing a logo wears a cloud", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // The pinned four never move; only movable tabs drag, and the order is saved.
  assert.match(picker, /const pinned = out\.filter\(\(t\) => !t\.movable\);/);
  assert.match(picker, /draggable=\{tab\.movable\}/);
  assert.match(
    picker,
    /localStorage\.setItem\(TAB_ORDER_KEY, JSON\.stringify\(order\)\)/,
  );
  assert.match(
    picker,
    /t\.value\.startsWith\(EXT_PREFIX\) &&\s+t\.logo &&\s+\(logos\.get\(t\.logo\) \?\? 0\) > 1/,
  );
});

test("an interrupted quant counts as a variant, so the row names no quant", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const manyQuants = onDisk\.length \+ partials\.length > 1;/,
  );
  assert.match(
    picker,
    /const soleQuant = row\.favoriteQuant \?\? \(manyQuants \? null : wholeQuant\);/,
  );
  // A click folds both open, as for two whole quants.
  assert.match(
    picker,
    /if \(!row\.favoriteQuant && variantCount\(row\) > 1\) \{\s+setQuantsOpenByRow/,
  );
});

test("an audio pick opens the Audio page instead of loading into Chat", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // Every pick passes the router before it reaches the page's handler.
  assert.match(
    picker,
    /if \(!routeMediaPick\.current\(id, meta\)\) \{\s+rawSource\.onPick\(id, meta\);/,
  );
  assert.match(
    picker,
    /audioPickSearch\(id, \{ \.\.\.meta, task: pickedTask, audioType \}\)/,
  );
  // Compare and the API page load what they pick, so they list none.
  assert.match(picker, /const listsAudio = !pane;/);
});

test("a partial quant beside loadable ones is listed with its delete menu", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /partials: listed\.filter\(\(v\) => v\.partial === true\)/,
  );
  assert.match(picker, /renderPartialQuants\(row, partials, index, allButtons\)/);
  assert.match(
    picker,
    /variant\.partial === true && row\.gguf && row\.tab === DEVICE_TAB/,
  );
});

test("Discover filters from one menu, in On Device's style", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // One format filter for both tabs, as in the header picker.
  assert.equal((picker.match(/\{formatGroup\(/g) ?? []).length, 2);
  // A ticked circle, as Run settings' Always load.
  assert.match(picker, /setFitOnDeviceOnly\(!fitOnDeviceOnly\);/);
  // The menu takes the Model hub button's place on Discover.
  assert.match(
    picker,
    /viewed !== DEVICE_TAB &&\s+viewed !== RECOMMENDED_TAB &&\s+viewed !== CONNECTED_TAB \?/,
  );
});

test("Discover leaves out llama.cpp's stories260K test fixtures", () => {
  for (const id of [
    "ggml-org/stories260K",
    "ggml-org/test-model-stories260K-infill",
    "someone/stories260k-et3",
  ]) {
    assert.equal(isTestFixtureRepo(id), true, id);
  }
  assert.equal(isTestFixtureRepo("unsloth/Qwen3.5-4B-GGUF"), false);
  assert.equal(isTestFixtureRepo("unsloth/stories-model"), false);
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /!isHiddenModelId\(r\.id\) &&\s*!isTestFixtureRepo\(r\.id\)/,
  );
});

test("Enter on a row's own button is not a pick", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /if \(event\.key === "Enter"\) \{\s*if \(event\.target === event\.currentTarget\) \{\s*pick\(row\);/,
  );
});

test("trained native-audio adapters stay out of the picker unless merged; on-disk ones list", async () => {
  const { nativeAudioCheckpointIsLoadable } = await import(
    "../src/features/model-picker/components/model-selector/audio-picker-policy.ts"
  );
  assert.equal(
    nativeAudioCheckpointIsLoadable("moss_tts_local", "adapter"),
    false,
  );
  assert.equal(
    nativeAudioCheckpointIsLoadable("moss_tts_local", "merged"),
    true,
  );
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /\(lora\.audioType &&\s*!listsAudio &&\s*!\(source\?\.listsAudioChat && lora\.audioType === "audio_vlm"\)\) \|\|\s*\(lora\.source !== "local" &&\s*!nativeAudioCheckpointIsLoadable\(lora\.audioType, lora\.exportType\)\)/,
  );
});

test("Only models that fit judges MLX and safetensors results by the checkpoint rule", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /searchRowFitsDevice\(\s*\{\s*id: r\.id,/);
  assert.match(
    picker,
    /if \(hubCheckpointFits\.has\(row\.id\.toLowerCase\(\)\)\) \{[^}]*return !hubCheckpointFit\.has\(row\.id\.toLowerCase\(\)\);/,
  );
});

test("a resident with no row of its own: a standalone GGUF keys Run settings by bare path; the Chat MLX model lists and picks as MLX", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /isStandaloneGgufPath\(row\.id\)\s*\? \{ \.\.\.residentMeta\(row\), ggufVariant: undefined, isGguf: true \}\s*: residentMeta\(row\);/,
  );
  assert.match(picker, /loadedIsMlx === true\s*\? servedCheckpoint\(loadedModels, runtimeCheckpoint \?\? "", runtimeVariant\)[\s\S]*format:\s*checkpoint\.toLowerCase\(\) === mlxServedId\s*\? "mlx"\s*: m\.quant\s*\? "gguf"/);
  assert.match(picker, /isGguf: row\.format !== "mlx" && Boolean\(row\.loadedQuant\)/);
});

test("an empty Connected tab offers Add provider, ChatGPT and Anthropic", async () => {
  const { newConnectionRequest, newConnectionRequestType } = await import(
    "../src/features/chat/external-providers.ts"
  );
  assert.equal(
    newConnectionRequestType(newConnectionRequest("openai_codex")),
    "openai_codex",
  );
  assert.equal(newConnectionRequestType(newConnectionRequest()), "");
  assert.equal(newConnectionRequestType("provider-123"), null);
  const { DEFAULT_PROVIDERS } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  assert.deepEqual(
    DEFAULT_PROVIDERS.map((p) => [enText(p.labelKey), p.connect]),
    [
      ["Connect ChatGPT", "openai_codex"],
      ["Connect Anthropic", "anthropic"],
    ],
  );
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  // Connected is always a tab; no provider tab shows until it is connected.
  assert.match(
    picker,
    /\.\.\.\(connectionsOn \|\| \(externalModels\?\.length \?\? 0\) > 0/,
  );
  assert.doesNotMatch(picker, /SETUP_PREFIX/);
  assert.match(
    picker,
    /label: t\("composerModelPicker\.empty\.addConnection"\),\s*primary: true,\s*row: 0,\s*run: \(\) => connectFrom\(\)/,
  );
  assert.equal(enText("composerModelPicker.empty.addConnection"), "Add provider");
  // Beside it, for owners: the Agents settings that connect coding agents to a local model.
  assert.match(
    picker,
    /\.\.\.\(isOwner\s*\? \[\s*\{\s*label: t\("composerModelPicker\.empty\.connectAgent"\),/,
  );
  assert.equal(enText("composerModelPicker.empty.connectAgent"), "Connect coding agent");
  assert.match(picker, /openDialog\("agents"\)/);
  assert.match(
    picker,
    /icon: providerLogo\(provider\.type\),\s*row: 1 as const,\s*run: \(\) => connectFrom\(provider\.connect\)/,
  );
  assert.match(picker, /variant=\{action\.primary \? "dark" : "outline"\}/);
  // Picker actions use the shared Button.
  assert.equal(
    picker.match(/<Button\s+variant="destructive"\s+size="xs"/g)?.length,
    2,
  );
  assert.match(picker, /<Button\s+variant="ghost"\s+size="xs"/);
  assert.doesNotMatch(picker, /EJECT_PILL_HOVER/);
  const api = readSrc(
    "features/api-monitor/components/api-model-load-controls.tsx",
  );
  assert.match(api, /connections: false,/);
});

test("an empty On Device tab links to the Model hub's Discover models", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /title: t\("composerModelPicker\.empty\.noDevice"\),\s*hint: t\("composerModelPicker\.empty\.noDeviceHint"\),\s*actions: \[\s*\{\s*label: t\("composerModelPicker\.tabs\.discover"\),\s*icon: \(\s*<HugeiconsIcon\s*icon=\{DashboardCircleIcon\}/,
  );
  assert.equal(enText("composerModelPicker.empty.noDevice"), "No models on this device");
  assert.equal(enText("composerModelPicker.empty.noDeviceHint"), "Download models from Model hub");
  assert.equal(enText("composerModelPicker.tabs.discover"), "Discover models");
  assert.match(
    picker,
    /navigate\(\{ to: "\/hub", search: \{ tab: "discover" \} \}\)/,
  );
});

test("on-device quant reads stay bounded and stop once the effect is torn down", async () => {
  const { readBounded } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  let inFlight = 0;
  let peak = 0;
  const seen: number[] = [];
  await readBounded(
    Array.from({ length: 40 }, (_, i) => i),
    6,
    async (i) => {
      inFlight += 1;
      peak = Math.max(peak, inFlight);
      await new Promise((resolve) => setTimeout(resolve, 1));
      inFlight -= 1;
      return i;
    },
    (i) => seen.push(i),
    () => true,
  );
  assert.equal(peak, 6);
  assert.equal(seen.length, 40);

  let live = true;
  let started = 0;
  await readBounded(
    Array.from({ length: 40 }, (_, i) => i),
    6,
    async (i) => {
      started += 1;
      await new Promise((resolve) => setTimeout(resolve, 1));
      live = false;
      return i;
    },
    () => undefined,
    () => live,
  );
  assert.equal(started, 6);
});

test("Eject on the chosen model takes the host's guarded unload; other rows name their model", async () => {
  const { ejectTargetId } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  assert.equal(
    ejectTargetId(
      { id: "unsloth/a-GGUF", loadedId: "/cache/a.gguf" },
      "unsloth/a-GGUF",
    ),
    undefined,
  );
  assert.equal(
    ejectTargetId(
      { id: "unsloth/b-GGUF", loadedId: "/cache/b.gguf" },
      "unsloth/a-GGUF",
    ),
    "/cache/b.gguf",
  );
  assert.equal(ejectTargetId({ id: "unsloth/b" }, undefined), "unsloth/b");
  const q4 = { quant: "Q4_K_M", id: "unsloth/a-GGUF:Q4_K_M" };
  const q8 = { quant: "Q8_0", id: "unsloth/a-GGUF:Q8_0" };
  const both = { id: "unsloth/a-GGUF", loadedId: q8.id, loadedCopies: [q4, q8] };
  assert.equal(ejectTargetId(both, "unsloth/a-GGUF", q8.id), undefined);
  const other = { id: "unsloth/a-GGUF", loadedId: q4.id, loadedCopies: [q4] };
  assert.equal(ejectTargetId(other, "unsloth/a-GGUF", q8.id), q4.id);
  assert.equal(ejectTargetId(other, "unsloth/a-GGUF", q4.id), undefined);
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.doesNotMatch(picker, /source\?\.eject\(checkpoint/);
});

test("local audio checkpoints route to the Audio page by path and HF name", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /for \(const m of inventory\.localModels\) \{\s*put\(\[m\.id, m\.model_id\], m\.task, m\.model_id\);/,
  );
});

test("a new search or tab restarts the keyboard highlight before the active row is seated", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const reset = picker.search(
    /useEffect\(\(\) => \{\s*setHighlight\(false\);\s*\}, \[query, viewed, setHighlight\]\);/,
  );
  const seat = picker.indexOf(
    "// Rows paging in under the pointer must not move the highlight.",
  );
  assert.ok(reset >= 0, "no highlight reset on query / tab change");
  assert.ok(
    reset < seat,
    "the reset must run before the effect that seats `active`",
  );
});

test("connected-model dialogs close when Chat goes off-route", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /if \(!pageActive\) \{\s*setConnectedSettings\(null\);\s*\}/,
  );
  assert.match(
    picker,
    /\{connectedSettings && pageActive\s*\? renderConnectedSettings\(/,
  );
});

test("an audio pick hands the Audio page the inventory's audio type", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const audioType = meta\.audioType \?\? gguf\?\.audio_type \?\? cached\?\.audio_type;/,
  );
  assert.match(
    picker,
    /audioPickSearch\(id, \{ \.\.\.meta, task: pickedTask, audioType \}\)/,
  );
});

test("Favorites lists each pinned quant of a repo as its own row, as the header picker did", async () => {
  const { expandQuantFavorites } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  const repo = {
    key: "gguf:unsloth/Test-GGUF",
    id: "unsloth/Test-GGUF",
    label: "Test-GGUF",
    tab: "device",
    kind: "gguf" as const,
    loaded: true,
    loadedQuant: "Q8_0",
    favoriteKeys: undefined as string[] | undefined,
    favoriteQuant: undefined as string | undefined,
    inventoryKey: undefined as string | undefined,
  };
  const other = {
    ...repo,
    key: "gguf:org/Other",
    id: "org/Other",
    loaded: false,
  };
  const ext = {
    ...repo,
    key: "ext:x",
    id: "ext::p::m",
    kind: "external" as const,
  };
  const pinned = [
    "unsloth/Test-GGUF::Q4_K_M",
    "unsloth/test-gguf::Q8_0",
    "org/Other",
  ];
  const rows = expandQuantFavorites([repo, other, ext], pinned, () => null);
  // Disk state stays keyed by the repo's row.
  assert.deepEqual(
    rows.slice(0, 2).map((r) => r.inventoryKey),
    ["gguf:unsloth/Test-GGUF", "gguf:unsloth/Test-GGUF"],
  );
  assert.deepEqual(
    rows.map((r) => [r.key, r.favoriteQuant, r.loaded]),
    [
      ["gguf:unsloth/Test-GGUF::Q4_K_M", "Q4_K_M", false],
      ["gguf:unsloth/Test-GGUF::Q8_0", "Q8_0", true],
      ["gguf:org/Other", undefined, false],
      ["ext:x", undefined, true],
    ],
  );
  // With several quants on disk, each row keeps its own pin: a shared one drags the wrong row.
  for (const both of [
    ["unsloth/Test-GGUF", "unsloth/Test-GGUF::Q8_0"],
    ["unsloth/Test-GGUF::Q8_0", "unsloth/Test-GGUF"],
  ]) {
    assert.deepEqual(
      expandQuantFavorites([repo], both, () => null).map((r) => r.favoriteKeys),
      [["unsloth/Test-GGUF"], ["unsloth/Test-GGUF::Q8_0"]],
    );
  }
});

test("a pinned quant loads that quant, never the repo's default", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /\(favorite && list\.find\(\(v\) => v\.quant\.toLowerCase\(\) === favorite\)\) \|\|\s*chooseQuant\(/,
  );
  assert.match(
    picker,
    /expandQuantFavorites\(found, pinned, soleQuantOf\)\.sort\(/,
  );
  assert.match(
    picker,
    /return row\.favoriteKeys\?\.\[0\] \?\? null;/,
  );
  // Unstarring a quant row drops only the pins that row stands for.
  assert.match(
    picker,
    /if \(row\.favoriteKeys\) \{\s*unpinKeys\(row\.favoriteKeys\);/,
  );
});

test("Favorites lists a model and quant once, and its star removes every pin behind the row", async () => {
  const { expandQuantFavorites } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  const { usePinnedModelsStore } = await import(
    "../src/features/model-picker/components/model-selector/pinned-models.ts"
  );
  type FavoriteRow = {
    key: string;
    id: string;
    label: string;
    tab: string;
    kind: "gguf" | "localGguf";
    favoriteQuant?: string;
    favoriteKeys?: string[];
  };
  const list = (id: string, pinned: string[], sole: string | null) =>
    expandQuantFavorites<FavoriteRow>(
      [{ key: `gguf:${id}`, id, label: id, tab: "device", kind: "gguf" }],
      pinned,
      () => sole,
    );
  const quants = (rows: FavoriteRow[]) => rows.map((r) => r.favoriteQuant);
  const id = "org/M-GGUF";

  // The repo's only quant on disk is pinned, in either order.
  for (const pinned of [
    [id, `${id}::Q8_0`, "org/Other"],
    [`${id}::Q8_0`, "org/Other", id],
  ]) {
    const rows = list(id, pinned, "q8_0");
    // The repo's row stays: it loads from disk, a pinned quant's row asks the Hub first.
    assert.deepEqual(quants(rows), [undefined]);
    assert.equal(rows[0].key, `gguf:${id}`);
    usePinnedModelsStore.setState({ pinned });
    usePinnedModelsStore.getState().unpinKeys(rows[0].favoriteKeys ?? []);
    assert.deepEqual(usePinnedModelsStore.getState().pinned, ["org/Other"]);
  }
  // Repeats that differ only by case, also saved before this.
  const repeats = list(id, [`${id}::Q8_0`, "org/m-gguf::q8_0"], null);
  assert.deepEqual(quants(repeats), ["Q8_0"]);
  assert.deepEqual(repeats[0].favoriteKeys, [`${id}::Q8_0`, "org/m-gguf::q8_0"]);
  // The repo row names a quant that is not pinned, so it still says something else.
  assert.deepEqual(quants(list(id, [id, `${id}::Q4_K_M`], "Q8_0")), [
    undefined,
    "Q4_K_M",
  ]);
  // Another pinned quant keeps its row, and its star leaves the merged row alone.
  const merged = list(id, [id, `${id}::Q8_0`, `${id}::Q4_K_M`], "Q8_0");
  assert.deepEqual(
    merged.map((r) => r.favoriteKeys),
    [[id, `${id}::Q8_0`], [`${id}::Q4_K_M`]],
  );
  // Dragging a merged row moves every pin behind it, so none holds it in place.
  const lower = "org/m-gguf::q8_0";
  for (const [pinned, sole] of [
    [[`${id}::Q8_0`, lower, "org/X", "org/Y"], null],
    [[id, `${id}::Q8_0`, "org/X", "org/Y"], "Q8_0"],
    [[id, "org/X", `${id}::Q8_0`, "org/Y"], "Q8_0"],
    [[id, "org/m-gguf", "org/X", "org/Y"], null],
  ] as const) {
    const [row] = list(id, [...pinned], sole);
    const keys = row.favoriteKeys ?? [];
    usePinnedModelsStore.setState({ pinned: [...pinned] });
    const store = usePinnedModelsStore.getState();
    store.movePinnedKeys(keys, "org/Y", "bottom");
    const down = ["org/X", "org/Y", ...keys];
    assert.deepEqual(usePinnedModelsStore.getState().pinned, down);
    store.movePinnedKeys(keys, "org/X", "top");
    assert.deepEqual(usePinnedModelsStore.getState().pinned, [
      ...keys,
      "org/X",
      "org/Y",
    ]);
    // Onto itself or onto a favorite that is gone: nothing moves.
    store.movePinnedKeys(keys, keys[1], "top");
    store.movePinnedKeys(keys, "org/Gone", "top");
    assert.equal(usePinnedModelsStore.getState().pinned[0], keys[0]);
  }
  // Two folders that differ by case are two models.
  assert.deepEqual(
    list("/models/A", ["/models/A::Q8_0", "/models/a::Q8_0"], null).map(
      (r) => r.favoriteKeys,
    ),
    [["/models/A::Q8_0"]],
  );
});

test("closing, a tab change or unmount abandons a quant still resolving, but not an NPU download", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /useEffect\(\(\) => \{\s*resolveGen\.current \+= 1;\s*offerAbort\.current\?\.abort\(\);/,
  );
  assert.match(
    picker,
    /\(\) => \(\) => \{\s*resolveGen\.current \+= 1;\s*offerAbort\.current\?\.abort\(\);/,
  );
  assert.match(
    picker,
    /const onDisk = await favoriteListingOnDisk\(row, target\);\s*if \(pickSeq\.current !== seq \|\| resolveGen\.current !== gen\) \{\s*return;\s*\}\s*if \(onDisk\) \{\s*\/\/ .*\s*await pickQuantRow\(row, target, seq, gen, onDisk\);\s*resetView\(\);\s*return;\s*\}\s*if \(row\.kind === "cached"\)/,
  );
  // The NPU download's load still keys on pickSeq alone.
  assert.match(
    picker,
    /done &&\s*pickSeq\.current === seq &&\s*now\.params\.checkpoint === before/,
  );
});

test("deleting an exported GGUF quant moves its favorite to a surviving file, in both pickers", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /ggufVariant: variant\.quant,\s*\}\);\s*await repinExportedGgufAfterDelete\(row\.id, variant\.quant\);/,
  );
  const header = readSrc(
    "features/model-picker/components/model-selector/pickers.tsx",
  );
  assert.match(header, /await repinExportedGgufAfterDelete\(adapter\.id, quant\);/);
});

test("an open on-device quant list asks the Hub for updates, as the header picker's expanded row did", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /quantsOpenFor\(row\.key\) &&\s*pickerUpdates\.canScan\(row\.id\) &&\s*updatesReadAt\.current\.get\(row\.key\) !== updateEpoch[\s\S]*?await scanRowUpdates\(row, \(\) => live, \{/,
  );
  assert.match(
    picker,
    /return rowQuants\(\{\s*\.\.\.target,\s*remote: true,\s*everyQuant: true,?\s*\}\)\.then\(/,
  );
});

test("Discover keeps the header picker's runtime gate on Hub results", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /classifyUnslothSupport\(\{\s*modelId: r\.id,/);
  assert.match(
    picker,
    /\(supported\(r\) \|\|\s*\(r\.quantMethod\?\.toLowerCase\(\) === "compressed-tensors" &&/,
  );
});

test("deleting a whole cached repo sends the token and keeps quant pins another copy still holds", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const token = useHfTokenStore\.getState\(\)\.token \|\| undefined;\s*await deleteCachedModel\(\s*repo\.repo_id,\s*undefined,\s*token,/,
  );
  assert.match(
    picker,
    /if \(row\.gguf && isChatGgufTask\(row\.gguf\.task\)\) \{\s*await reconcileGgufPinsAfterDelete\(repo\.repo_id, token\);/,
  );
});

test("a pinned-quant row reads its repo's disk state, opens its own Run settings, and updates once disk quants land", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /deviceQuants\.get\(row\.inventoryKey \?\? row\.key\) \?\? NO_QUANTS/,
  );
  assert.match(
    picker,
    /devicePartials\.get\(row\.inventoryKey \?\? row\.key\)/,
  );
  const settings = picker.slice(picker.indexOf("const settingsMeta = async ("));
  assert.match(
    settings.slice(0, 1600),
    /\(favorite && list\.find\(\(v\) => v\.quant\.toLowerCase\(\) === favorite\)\) \|\|\s*chooseQuant\(/,
  );
  assert.match(
    picker,
    /\}, \[\s*open,\s*shownRows,\s*diskQuants,\s*devicePartials,\s*expandQuantizations,\s*quantsOpenByRow,\s*online,\s*updateEpoch,\s*\]\);/,
  );
});

test("a model with no logo of its own shows a letter tile from its name", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const mark = picker.slice(
    picker.indexOf("function RowMark("),
    picker.indexOf("interface SourceTab"),
  );
  assert.doesNotMatch(mark, /OwnerAvatar|LaptopIcon|Download01Icon|CloudIcon/);
  assert.match(mark, /providerType=\{null\}\s+name=\{name\}/);
  assert.match(
    mark,
    /-m-\[calc\(1px\*var\(--ui-space-scale,1\)\)\] size-\[calc\(16px\*var\(--ui-space-scale,1\)\)\]/,
  );
  assert.match(
    picker,
    /: rowMaker\(row\) !== null \|\| rowMarkName\(row\) !== undefined;/,
  );
  const logo = readSrc("features/chat/api-provider-logo.tsx");
  assert.match(logo, /if \(!src && letter\) \{\s+return \(\s+<LetterTile/);
  assert.match(picker, /\) : hasRowMark\(row\) \? \(/);
  assert.equal(picker.match(/chosenName && chosenEjectable \? \(/g)?.length, 1);
  assert.equal(
    picker.match(
      /: "-my-0\.5 -mr-1\.5 w-0 overflow-hidden group-hover\/chip:-mx-0\.5 group-hover\/chip:w-\[calc\(18px\*var\(--ui-space-scale,1\)\)\]"/g,
    )?.length,
    1,
  );
});

test("a loaded cache path keeps its maker logo before the inventory lands", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /hubParts\(row\.id \? \(hfCacheRepoId\(row\.id\) \?\? undefined\) : undefined\)/,
  );
});

test("run settings keep Back and the title pinned, as the Library header", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /el\.querySelector<HTMLElement>\("\[data-config-header-row\]"\)/,
  );
  assert.match(picker, /el\.dataset\.headerStuck = "";/);
  const page = readSrc(
    "features/model-picker/components/model-config-page.tsx",
  );
  assert.match(
    page,
    /<>\s*<div\s+data-config-eyebrow=""[\s\S]*?\{t\("runSettings\.title"\)\}\s*<\/div>\s*<div\s+data-config-header=""\s+data-config-header-row=""\s+className="mt-1\.5 flex items-center gap-2\.5 pb-5"\s*>/,
  );
  assert.equal(enText("runSettings.title"), "Run settings");
  const css = readSrc("index.css");
  assert.match(
    css,
    /\.composer-run-settings \[data-config-header-row\] \{\s*position: sticky;\s*top: calc\(var\(--run-settings-stick-at\) - var\(--run-settings-pad-y\)\);/,
  );
  assert.match(
    css,
    /\.composer-run-settings\[data-header-stuck\] \[data-config-header-row\]::before,\s*\.composer-run-settings\[data-header-stuck\] \[data-config-header-row\]::after \{\s*opacity: 1;/,
  );
  assert.match(
    css,
    /\[data-config-header-row\] > button:first-child \{\s*transform: translateY\(calc\(-0\.5 \* \(var\(--config-eyebrow-h\) \+ var\(--config-header-gap\)\)\)\);/,
  );
  assert.match(
    css,
    /\.composer-run-settings\[data-header-stuck\] \[data-config-header-row\] > button:first-child \{\s*transform: none;/,
  );
  assert.doesNotMatch(css, /\[data-scrolled\] \[data-config-eyebrow\]/);
});

test("a cancelled or failed eject keeps the expand choice; only a real load starts collapsed", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const loadPicked = useChatRuntimeStore\(\(s\) => s\.loadingModelPick !== null\);/,
  );
  assert.match(
    picker,
    /const loadingFresh = pane \? modelLoading : modelLoading && loadPicked;/,
  );
  assert.match(
    picker,
    /if \(modelLoading\) \{\s*if \(loadingFresh\) \{\s*sawLoad\.current = true;/,
  );
});

test("a one-quant or favorited exported GGUF row deletes that quant from the row menu", () => {
  const q4 = { quant: "Q4_K_M", downloaded: true };
  const q8 = { quant: "Q8_0", downloaded: true };
  assert.equal(soleOnDiskVariant([q4], null), q4);
  assert.equal(soleOnDiskVariant([q4, q8], null), undefined);
  assert.equal(soleOnDiskVariant([q4, q8], "q8_0"), q8);
  assert.equal(soleOnDiskVariant([q4], "Q8_0"), undefined);
  assert.equal(soleOnDiskVariant([], null), undefined);
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const savedVariant = row\.kind === "gguf" \? sole : undefined;/,
  );
  assert.match(
    picker,
    /deleteFor\(row\) \?\?\s*\(isExportedGguf\(row\) && sole\s*\? deleteQuantFor\(row, sole\)/,
  );
});

test("a per-quant delete stays off while the row is loaded with an unknown quant", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const del = picker.slice(
    picker.indexOf("const deleteQuantFor"),
    picker.indexOf("const openConnectedSettings"),
  );
  assert.match(
    del,
    /const inMemory =\s*Boolean\(row\.loaded\) &&\s*\(!loadedQuant \|\|/,
  );
  assert.match(del, /disabled: inMemory \|\| source\?\.deleteDisabled/);
});

test("a connected model in use offers eject, which clears the pick", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const chosenExternal =\s+!pane && Boolean\(checkpoint && isExternalModelId\(checkpoint\)\);\s+const chosenEjectable = chosenLoaded \|\| chosenExternal;/,
  );
  assert.equal(picker.match(/chosenName && chosenEjectable \?/g)?.length, 1);
  assert.match(picker, /\(chosenEjectable \|\| loadedModels\.length > 0\)/);
  assert.match(picker, /!pending && chosenEjectable && !modelLoading/);
  assert.match(
    picker,
    /\(chosenExternal && row\.id === checkpoint\)\) &&\s+canEject/,
  );
  const runtime = readSrc("features/chat/hooks/use-chat-model-runtime.ts");
  assert.match(
    runtime,
    /if \(isExternalModelId\(checkpoint\)\) \{\s+clearCheckpoint\(\);/,
  );
});

test("on a small screen the picker keeps the keyboard down and every action within reach", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );

  assert.match(
    picker,
    /touchPress\.current = !open && event\.pointerType === "touch";/,
  );
  assert.match(picker, /if \(isExpanded && !\(byTouch && smallScreen\)\) \{/);
  assert.match(
    picker,
    /buttonClassName=\{cn\(ACTION_DOTS, actionClass, TOUCH_DOTS\)\}/,
  );
  assert.match(
    picker,
    /className=\{cn\(ACTION_ROUND, actionClass, TOUCH_IN_MENU\)\}/,
  );
  assert.match(picker, /\[actionClass, npuOffer \? TOUCH_DOTS : TOUCH_IN_MENU\]/);
  const header = picker.slice(picker.indexOf("function SectionHeader("));
  assert.match(
    header.slice(0, header.indexOf("\n}\n")),
    /max-md:flex-1 max-md:self-stretch/,
  );
});

test("on a small screen a pick closes the picker at once", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /closeOnPick\.current = smallScreen;/);
  assert.match(
    picker,
    /rawSource\.onPick\(id, meta\);\s+\}\s+if \(closeOnPick\.current\) \{\s+rawSource\.onOpenChange\(false\);/,
  );
});

test("only small screens change: every phone class and branch is gated on the mobile width", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.doesNotMatch(picker, /pointer-coarse:/);
  assert.match(picker, /const smallScreen = useIsMobile\(\);/);
  assert.match(picker, /data-pill-detail=\{chipDetail\}/);
  assert.match(picker, /setChipTipOpen\(next && chipTip && !chipIconOnly\(\)\)/);
});

test("the collapsed icon chip never ejects and its tooltip names only the model", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /return label instanceof HTMLElement && getComputedStyle\(label\)\.display === "none";/);
  const css = readSrc("index.css");
  const collapsed = css.slice(css.indexOf("@container (max-width: 36rem) {"));
  const beforeSmall = collapsed.slice(0, collapsed.indexOf("@media (width < 48rem) {"));
  assert.match(
    beforeSmall,
    /\.composer-model-chip:not\(\.composer-model-chip-empty\) \[data-eject-hit\] \{\s+pointer-events: none;/,
  );
  assert.match(beforeSmall, /content: attr\(data-pill-label\);/);
  assert.doesNotMatch(css, /attr\(data-pill-label\) " · " attr\(data-pill-detail\)/);
});

test("hiding the star on small screens never strands Favorite", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const menus =
    picker.match(
      /<ModelRowMenu\s+ariaLabel=\{t\("composerModelPicker\.row\.moreOptions", \{ name: row\.label \}\)\}[\s\S]*?items=\{\[/g,
    ) ?? [];
  assert.equal(menus.length, 2);
  for (const menu of menus) {
    assert.match(menu, /pin=\{\s+canStar\s+\?/);
  }
  assert.match(picker, /\[actionClass, npuOffer \? TOUCH_DOTS : TOUCH_IN_MENU\]/);
});

test("a measured MLX download size decides its fit warning, not the per-parameter estimate", async () => {
  const { hfModelFitsDevice } = await import(
    "../src/features/model-picker/components/model-selector/recommended-fit.ts"
  );
  // 27B at 0.4 B/param estimates ~11 GB; the UD-4bit repo's files are 26 GB.
  const repo = { id: "unsloth/Qwen3.6-27B-UD-MLX-4bit", totalParams: 27e9 };
  const gpu = {
    memoryTotalGb: 16,
    systemRamAvailableGb: 16,
    budgetKnown: true,
  };
  assert.equal(hfModelFitsDevice(repo, gpu), true);
  assert.equal(
    hfModelFitsDevice({ ...repo, curatedSizeBytes: 26e9 }, gpu),
    false,
  );
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /curatedSizeBytes: mlx \? bytes : undefined,/);
});

test("the Show full model list switch applies to an already loaded picker", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /const expandLoaded = useChatRuntimeStore\(\(s\) => s\.pickerExpandLoaded\);\s+useEffect\(\(\) => \{\s+if \(residentKeyRef\.current\) \{\s+setExpanded\(expandLoaded\);/,
  );
});

test("a failed repo size listing is not cached as a size, so it can retry", () => {
  const sizes = readSrc(
    "components/assistant-ui/composer-model-picker/hub-repo-size.ts",
  );
  assert.match(
    sizes,
    /\.catch\(\(\) => \{\s+failedAt\.set\(key, Date\.now\(\)\);\s+return null;\s+\}\)\s+\.finally\(\(\) => inflight\.delete\(key\)\);/,
  );
});

test("the fit-only filter and the row warning share the measured verdict", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /if \(hubCheckpointFits\.has\(row\.id\.toLowerCase\(\)\)\) \{[^}]*return !hubCheckpointFit\.has\(row\.id\.toLowerCase\(\)\);/,
  );
  assert.match(
    picker,
    /useHubRepoSizes\(\s+useMemo\(\s+\(\) =>\s+hubSizeIds\(hubResults, recommended,/,
  );
  assert.ok(
    picker.indexOf("const hubCheckpointFit = useMemo") <
      picker.indexOf("const foundRows = useMemo"),
  );
});

test("each model remembers its own quant list; others follow the setting, on by default", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(picker, /quantsOpenByRow\.get\(key\) \?\? expandQuantizations/);
  assert.match(
    picker,
    /const open = next\.get\(row\.key\) \?\? expandQuantizations;[\s\S]*?next\.set\(row\.key, !open\);\s+writeQuantsOpen\(next\);/,
  );
  assert.doesNotMatch(picker, /setExpandQuantizations\(/);
  const store = readSrc("features/chat/stores/chat-runtime-store.ts");
  assert.match(
    store,
    /expandQuantizations: loadBool\(CHAT_EXPAND_QUANTIZATIONS_KEY, true\)/,
  );
});

test("Run settings for an MLX repo open as one checkpoint, never the Hub, and skip the Hub listing without precision folders on disk", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const settings = picker.slice(
    picker.indexOf("const settingsMeta = async ("),
    picker.indexOf("const openModelCard = (row: Row) =>"),
  );
  assert.match(
    settings,
    /const mlxRepo =\s*\(row\.kind === "hub" && !row\.hub\?\.isGguf\) \|\|\s*\(row\.kind === "cached" && row\.format === "mlx"\);/,
  );
  assert.match(
    settings,
    /row\.kind === "cached" && !row\.partial && !row\.favoriteQuant\s*\?\s*await listed\(\{ \.\.\.target, remote: false, everyQuant: false \}\)\s*:\s*undefined;\s*if \(listing === undefined \|\| listing\?\.mlx\) \{/,
  );
  assert.match(
    settings,
    /if \(listing === undefined \|\| listing\?\.mlx\) \{\s*listing =\s*\(await listed\(\s*\/\/[^\n]*\n\s*\(row\.favoriteQuant && row\.kind === "gguf"\) \|\|\s*\(row\.kind === "hub" && mlxRepo\)\s*\?\s*\{ \.\.\.target, remote: true, everyQuant: true \}\s*:\s*target,\s*\)\) \?\? listing;\s*\}/,
  );
  assert.match(
    settings,
    /rowQuants\(t\)\.catch\(\(err: unknown\) => \{\s*if \(mlxRepo\) \{\s*return null;\s*\}\s*throw err;/,
  );
  assert.match(
    settings,
    /if \(!mlxRepo\) \{\s*return null;\s*\}\s*if \(row\.kind === "hub"\) \{\s*return wholeHubMeta\(row\);\s*\}/,
  );
  assert.match(
    settings,
    /if \(listing\) \{[\s\S]*?if \(quant && \(mlx \|\| row\.kind !== "cached"\)\) \{\s*return ggufMeta\(\s*row,\s*quant,\s*target\.local \|\| quant\.downloaded === true,\s*!mlx,/,
  );
  assert.match(
    settings,
    /chooseQuant\(list, \[\s*row\.loadedQuant,\s*row\.id === chosen\?\.id \? activeVariant : null,\s*defaultVariant,\s*\]\)/,
  );
  assert.match(
    settings,
    /if \(row\.kind === "cached"\) \{\s*return cachedMeta\(row\);/,
  );
});

test("each pinned quant of a repo with two loaded quants is its own loaded copy", async () => {
  const { expandQuantFavorites } = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  const id = "unsloth/a-GGUF";
  const q4 = { quant: "Q4_K_M", id: `${id}:Q4_K_M` };
  const q8 = { quant: "Q8_0", id: `${id}:Q8_0` };
  const repo = {
    key: `gguf:${id}`,
    id,
    label: "a",
    tab: "device",
    kind: "gguf" as const,
    loaded: true,
    loadedQuant: "Q8_0",
    loadedId: q8.id,
    loadedCopies: [q4, q8],
    favoriteQuant: undefined as string | undefined,
  };
  const pinned = ["Q4_K_M", "Q8_0", "Q2_K"].map((quant) => `${id}::${quant}`);
  const rows = expandQuantFavorites([repo], pinned, () => null);
  assert.deepEqual(
    rows.map((row) => [row.favoriteQuant, row.loaded, row.loadedId]),
    [
      ["Q4_K_M", true, q4.id],
      ["Q8_0", true, q8.id],
      ["Q2_K", false, undefined],
    ],
  );
});

test("hovering the Effort slider shows the chip's Select effort hint", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /<EffortSlider\s+title=\{t\("composerModelPicker\.foot\.effort"\)\}\s+hint=\{\s*<>\s*\{t\("composerModelPicker\.chip\.selectEffort"\)\}/,
  );
  assert.equal(enText("composerModelPicker.chip.selectEffort"), "Select effort");
  const slider = readSrc(
    "components/assistant-ui/composer-model-picker/effort-slider.tsx",
  );
  assert.match(slider, /onPointerEnter=\{\(\) => setHintOpen\(false\)\}/);
});

test("Update is offered on cached GGUF and on-device Discover rows only", () => {
  const stale = { update_available: true };
  const yes = [
    { kind: "gguf", format: "gguf" },
    { kind: "hub", format: "gguf" },
    { kind: "hub", format: "mlx" },
  ] as const;
  for (const row of yes) {
    assert.equal(canUpdateGgufVariant(row, stale), true);
  }
  const no = [
    { kind: "hub", format: "checkpoint" },
    { kind: "localGguf", format: "gguf" },
    { kind: "local", format: "gguf" },
  ] as const;
  for (const row of no) {
    assert.equal(canUpdateGgufVariant(row, stale), false);
  }
  assert.equal(
    canUpdateGgufVariant({ kind: "hub", format: "gguf" }, stale, false),
    false,
  );
  assert.equal(
    canUpdateGgufVariant(
      { kind: "gguf", format: "gguf" },
      { update_available: false },
    ),
    false,
  );
  assert.equal(
    canUpdateGgufVariant({ kind: "hub", format: "gguf" }, undefined),
    false,
  );
});

test("a downloaded MLX repo checks its root weights beside its folders", () => {
  const can = (format: "mlx" | "checkpoint") =>
    canUpdateGgufVariant(
      { kind: "cached", format },
      { update_available: true },
      false,
    );
  assert.deepEqual([can("mlx"), can("checkpoint")], [true, false]);
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /\.catch\(\(\) => null\);\s*return update_available === null\s*\? null/,
  );
  for (const pin of [
    /!onDeviceMlx\(row\) \|\| cached\?\.capabilities\?\.requires_variant[\s\S]{0,200}wholeCheckpointUpdate\(row\.id, cached\?\.load_id[\s\S]{0,120}finish\(\[\.\.\.folders, whole\]\);\s*\}\s*return folders\.some\(\(v\) => v\.downloaded\)\s*\? finish\(folders, true\)/,
    /headerUpdates\.length > 1\s*\? headerUpdates\.flatMap[\s\S]{0,400}label: variant\.quant\s*\? `Update \$\{variant\.quant\}`\s*: "Update root weights"/,
    /isCachedMlx\(row\) \|\|\s*\(row\.kind === "hub" && row\.onDevice === true && row\.format === "mlx"\)/,
    /\(\(row\.kind === "gguf" && row\.gguf\) \|\| onDeviceMlx\(row\)\) &&/,
    /background: true,\s*cached: row\.cached \?\? cachedModelById/,
    /recordOfferUpdates =\s*\(row\.kind === "gguf" \|\|\s*onDeviceMlx\(row\) \|\|/,
    /record\(row\.id, list, updateGeneration, onDeviceMlx\(row\)\)/,
    /: onDeviceMlx\(row\)\s*\? storedUpdates\(/,
    /favoriteFolder = onDeviceMlx\(row\)/,
    /tracksUpdates =\s*row\.kind === "gguf" \|\|\s*onDeviceMlx\(row\) \|\|/,
    /startUpdate\(\s*row\.id,\s*variant,\s*row\.cached \?\? cachedModelById/,
  ]) {
    assert.match(picker, pin);
  }
  const inventory = readSrc("features/model-picker/inventory/use-chat-picker-inventory.ts");
  assert.match(inventory, /capabilities: \{ requires_variant: row\.capabilities\.requiresVariant \}/);
  assert.match(picker, /favoriteQuant \? \(savedVariant \?\? favoriteFolder \?\? null\)/);
});

test("an update writes to the copy it updates, not the Download to folder", () => {
  const repo = { cache_path: "/cache/a/models--o--r" };
  assert.equal(
    quantUpdateCachePath(
      { cache_ref: "ref:1", cache_path: "/cache/b/models--o--r" },
      repo,
    ),
    "ref:1",
  );
  assert.equal(
    quantUpdateCachePath({ cache_path: "/cache/b/models--o--r" }, repo),
    "/cache/b/models--o--r",
  );
  assert.equal(quantUpdateCachePath({}, repo), "/cache/a/models--o--r");
  assert.equal(quantUpdateCachePath({}, { cache_path: "" }), undefined);

  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const start = picker.slice(
    picker.indexOf("const startUpdate = async"),
    picker.indexOf("const updateFor ="),
  );
  assert.match(
    start,
    /\.\.\.\(updateCachePath \? \{ updateCachePath \} : \{ downloadDir: null \}\)/,
  );
});

test("Discover GGUF rows can run the Update their tag offers", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    picker,
    /variant && canUpdateGgufVariant\(row, variant, isGguf\)/,
  );
  assert.match(
    picker,
    /\(onDisk && canUpdateGgufVariant\(row, variant, isGguf\)\)/,
  );
  assert.match(
    picker,
    /row\.kind === "hub" && row\.onDevice === true && row\.hub\?\.isGguf/,
  );
  assert.match(
    picker,
    /const headerUpdates = pickerRowUpdates\(\s*updateCandidates,/,
  );
  assert.match(
    picker,
    /\(offer\.mlx && !onDeviceMlx\(row\)\) \|\|\s*\(row\.kind === "hub" && !offerAnswer\)\s*\? undefined\s*: pressUpdateFor\(row, variant\)/,
  );
  assert.match(picker, /onDisk,\s*updateCandidates,\s*resolving === row\.key/);
  assert.match(
    picker,
    /tracksUpdates\s*\?\s*applyPickerUpdates\(offer\.quants, offerAnswer\)/,
  );
});

test("the picker's own pick is built outside the component, so no opening keeps the ones before it", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const component = picker.indexOf("export const ComposerModelPicker = memo(");
  assert.match(picker.slice(0, component), /\nfunction pickerSource\(/);
  assert.match(
    picker.slice(component),
    /const source = useMemo\(\s*\(\) => rawSource && pickerSource\(rawSource, routeMediaPick, closeOnPick\),\s*\[rawSource\],\s*\);/,
  );
});

test("a pick reaches the page once, a media pick opens its page instead, and a phone pick closes", () => {
  const picker = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  const from = picker.indexOf("\nfunction pickerSource(");
  const to = picker.indexOf("\n}\n", from) + 2;
  const pickerSource = new Function(
    `${stripTypeScriptTypes(picker.slice(from, to))}; return pickerSource;`,
  )();
  const calls: unknown[][] = [];
  const page = {
    loaded: true,
    onPick: (...args: unknown[]) => calls.push(["pick", ...args]),
    onOpenChange: (open: boolean) => calls.push(["open", open]),
  };
  const route = { current: (_id: string, _meta: unknown) => false };
  const phone = { current: false };
  const source = pickerSource(page, route, phone);
  assert.equal(source.loaded, true);
  assert.equal(source.onOpenChange, page.onOpenChange);

  const meta = { source: "hub" };
  const pick = () => {
    calls.length = 0;
    source.onPick("a/b", meta);
    return calls;
  };
  assert.deepEqual(pick(), [["pick", "a/b", meta]]);
  phone.current = true;
  assert.deepEqual(pick(), [["pick", "a/b", meta], ["open", false]]);
  route.current = (id, m) => id === "a/b" && m === meta;
  assert.deepEqual(pick(), [["open", false]]);
  phone.current = false;
  assert.deepEqual(pick(), []);
});

test("custom-folder HF cache models flow through chatLocalModelOptions -> CUSTOM FOLDERS with format-, variant-, and partial-aware dedupe", async () => {
  const { registerBundlerResolver } = await import("./helpers/kit.ts");
  registerBundlerResolver();
  const { chatLocalModelOptions } = await import(
    "../src/features/chat/local-model-options.ts"
  );
  const pickerModel = await import(
    "../src/components/assistant-ui/composer-model-picker/picker-model.ts"
  );
  const { isShadowedByActiveCacheRow, normalizePathId } = pickerModel as Record<
    string,
    unknown
  >;
  assert.equal(
    typeof isShadowedByActiveCacheRow,
    "function",
    "picker-model.ts must export isShadowedByActiveCacheRow",
  );
  assert.equal(
    typeof normalizePathId,
    "function",
    "picker-model.ts must export normalizePathId",
  );

  const isShadowed = isShadowedByActiveCacheRow as (
    lora: {
      id?: string;
      localSource?: string;
      modelId?: string;
      modelFormat?: string;
      formatVariant?: string;
      requiresVariant?: boolean;
      isGguf?: boolean;
      isDirectGguf?: boolean;
    },
    cachedGguf: readonly {
      repo_id: string;
      load_id?: string | null;
      cache_path?: string | null;
      partial?: boolean;
      format_variant?: string | null;
    }[],
    cachedModels: readonly {
      repo_id: string;
      load_id?: string | null;
      cache_path?: string | null;
      partial?: boolean;
      model_format?: string | null;
      format_variant?: string | null;
      capabilities?: { requires_variant?: boolean } | null;
    }[],
  ) => boolean;
  const normPath = normalizePathId as (value: string | null | undefined) => string;

  const repoDir = (folder: string, repo: string) =>
    `${folder}\\models--${repo.replace("/", "--")}`;
  const snap = (folder: string, repo: string, hash: string) =>
    `${repoDir(folder, repo)}\\snapshots\\${hash}`;

  const rawLocalRows = [
    {
      id: snap("E:\\D\\unsloth studio desktop models\\hub", "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "a1"),
      load_id: snap("E:\\D\\unsloth studio desktop models\\hub", "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "a1"),
      path: snap("E:\\D\\unsloth studio desktop models\\hub", "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "a1"),
      display_name: "gemma-4-26B-A4B-it-qat-GGUF",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
      model_format: "gguf",
      format_variant: null,
      capabilities: { can_chat: true },
    },
    {
      id: "e:/OLD/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/b2",
      load_id: "e:/OLD/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/b2",
      path: "e:/OLD/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/b2",
      display_name: "Qwen3.8-27B-GGUF",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "Unsloth/qwen3.8-27b-gguf",
      model_format: "gguf",
      format_variant: null,
      capabilities: { can_chat: true },
    },
    {
      id: snap("D:\\folder-a\\hub", "unsloth/Qwen3.8-27B-GGUF", "q4snap"),
      load_id: snap("D:\\folder-a\\hub", "unsloth/Qwen3.8-27B-GGUF", "q4snap"),
      path: snap("D:\\folder-a\\hub", "unsloth/Qwen3.8-27B-GGUF", "q4snap"),
      display_name: "Qwen3.8-27B-GGUF",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "unsloth/Qwen3.8-27B-GGUF",
      model_format: "gguf",
      format_variant: null,
      capabilities: { can_chat: true },
    },
    {
      id: snap("E:\\old\\hub", "unsloth/Qwen3.5-4B-MTP-GGUF", "c3"),
      load_id: snap("E:\\old\\hub", "unsloth/Qwen3.5-4B-MTP-GGUF", "c3"),
      path: snap("E:\\old\\hub", "unsloth/Qwen3.5-4B-MTP-GGUF", "c3"),
      display_name: "Qwen3.5-4B-MTP-GGUF",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "unsloth/Qwen3.5-4B-MTP-GGUF",
      model_format: "gguf",
      format_variant: null,
      capabilities: { can_chat: true },
    },
    // A cache entry without `partial` must not count as complete.
    {
      id: snap("E:\\old\\hub", "unsloth/Unknown-Partial-GGUF", "u4"),
      load_id: snap("E:\\old\\hub", "unsloth/Unknown-Partial-GGUF", "u4"),
      path: snap("E:\\old\\hub", "unsloth/Unknown-Partial-GGUF", "u4"),
      display_name: "Unknown-Partial-GGUF",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "unsloth/Unknown-Partial-GGUF",
      model_format: "gguf",
      format_variant: null,
      capabilities: { can_chat: true },
    },
    {
      id: snap("E:\\old\\hub", "unsloth/Qwen3.8-27B-GGUF", "d4"),
      load_id: snap("E:\\old\\hub", "unsloth/Qwen3.8-27B-GGUF", "d4"),
      path: snap("E:\\old\\hub", "unsloth/Qwen3.8-27B-GGUF", "d4"),
      display_name: "Qwen3.8-27B-GGUF",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "unsloth/Qwen3.8-27B-GGUF",
      model_format: "safetensors",
      format_variant: null,
      capabilities: { can_chat: true },
    },
    {
      id: snap("E:\\old\\hub", "mlx-community/Qwen3-8B", "e5"),
      load_id: snap("E:\\old\\hub", "mlx-community/Qwen3-8B", "e5"),
      path: snap("E:\\old\\hub", "mlx-community/Qwen3-8B", "e5"),
      display_name: "Qwen3-8B",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "mlx-community/Qwen3-8B",
      model_format: "mlx",
      format_variant: null,
      capabilities: { can_chat: true },
    },
    {
      id: `${snap("D:\\folder-a\\hub", "mlx-community/Qwen3-8B", "p1")}\\4bit`,
      load_id: `${snap("D:\\folder-a\\hub", "mlx-community/Qwen3-8B", "p1")}\\4bit`,
      path: `${snap("D:\\folder-a\\hub", "mlx-community/Qwen3-8B", "p1")}\\4bit`,
      display_name: "Qwen3-8B-4bit",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "mlx-community/Qwen3-8B",
      model_format: "safetensors",
      format_variant: null,
      capabilities: { can_chat: true, requires_variant: true },
    },
    {
      id: `${snap("E:\\old\\hub", "mlx-community/Qwen3-8B", "p2")}\\4bit`,
      load_id: `${snap("E:\\old\\hub", "mlx-community/Qwen3-8B", "p2")}\\4bit`,
      path: `${snap("E:\\old\\hub", "mlx-community/Qwen3-8B", "p2")}\\4bit`,
      display_name: "Qwen3-8B-same-folder",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "mlx-community/Qwen3-8B",
      model_format: "safetensors",
      format_variant: null,
      capabilities: { can_chat: true, requires_variant: true },
    },
    {
      id: snap("E:\\old\\hub", "unsloth/Qwen3.8-27B-GGUF", "f6") + "\\model-Q4_K_M.gguf",
      load_id: snap("E:\\old\\hub", "unsloth/Qwen3.8-27B-GGUF", "f6") + "\\model-Q4_K_M.gguf",
      path: snap("E:\\old\\hub", "unsloth/Qwen3.8-27B-GGUF", "f6") + "\\model-Q4_K_M.gguf",
      display_name: "Qwen3.8-27B-GGUF-Q4_K_M",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "unsloth/Qwen3.8-27B-GGUF",
      model_format: "gguf",
      format_variant: "Q4_K_M",
      capabilities: { can_chat: true },
    },
    {
      id: snap("E:\\old\\hub", "BAAI/bge-large-en", "g7"),
      load_id: snap("E:\\old\\hub", "BAAI/bge-large-en", "g7"),
      path: snap("E:\\old\\hub", "BAAI/bge-large-en", "g7"),
      display_name: "bge-large-en",
      source: "hf_cache" as const,
      active_cache: false,
      model_id: "BAAI/bge-large-en",
      model_format: "safetensors",
      capabilities: { can_chat: false },
    },
  ];

  const cachedGguf = [
    {
      repo_id: "unsloth/Qwen3.8-27B-GGUF",
      load_id: "unsloth/Qwen3.8-27B-GGUF",
      cache_path: repoDir("E:\\old\\hub", "unsloth/Qwen3.8-27B-GGUF"),
      partial: false,
      format_variant: null,
    },
    {
      repo_id: "unsloth/Qwen3.5-4B-MTP-GGUF",
      load_id: "unsloth/Qwen3.5-4B-MTP-GGUF",
      cache_path: repoDir("E:\\old\\hub", "unsloth/Qwen3.5-4B-MTP-GGUF"),
      partial: true,
      format_variant: null,
    },
    {
      repo_id: "unsloth/Unknown-Partial-GGUF",
      load_id: "unsloth/Unknown-Partial-GGUF",
      cache_path: repoDir("E:\\old\\hub", "unsloth/Unknown-Partial-GGUF"),
      format_variant: null,
    },
  ];
  const cachedModels = [
    {
      repo_id: "mlx-community/Qwen3-8B",
      load_id: "mlx-community/Qwen3-8B",
      cache_path: repoDir("E:\\old\\hub", "mlx-community/Qwen3-8B"),
      partial: false,
      model_format: "safetensors",
      format_variant: null,
    },
  ];

  const options = chatLocalModelOptions(rawLocalRows as never);
  const visible = options.filter((o) => !isShadowed(o, cachedGguf, cachedModels));

  // Mirrors how ComposerModelPicker builds loraModels rows:
  const pickerRows = dedupeRows(
    orderBySection(
      visible.map((lora) => ({
        key: `local:${lora.id}`,
        id: lora.id,
        label: lora.name,
        tab: DEVICE_TAB,
        kind: (!lora.isDirectGguf && !lora.ggufBase && lora.isGguf === true
          ? "localGguf"
          : "local") as PickerRow["kind"],
        section: localSection(lora.source, lora.baseModel),
      })),
    ),
  );

  assert.deepEqual(
    pickerRows.map((r) => [r.label, r.section, r.kind]),
    [
      ["gemma-4-26B-A4B-it-qat-GGUF", "custom", "localGguf"],
      ["Qwen3.8-27B-GGUF", "custom", "localGguf"],
      ["Qwen3.5-4B-MTP-GGUF", "custom", "localGguf"],
      ["Unknown-Partial-GGUF", "custom", "localGguf"],
      ["Qwen3.8-27B-GGUF", "custom", "local"],
      ["Qwen3-8B", "custom", "local"],
      ["Qwen3-8B-4bit", "custom", "local"],
      ["Qwen3.8-27B-GGUF-Q4_K_M", "custom", "local"],
    ],
  );

  const winId = String.raw`E:\Models\Qwen`;
  const slashId = "e:/models/qwen/";
  assert.equal(normPath(winId), normPath(slashId));
  assert.equal(
    dedupeRows([
      row({ key: "a", id: winId, kind: "localGguf", section: "custom" }),
      row({ key: "b", id: slashId, kind: "localGguf", section: "custom" }),
    ]).length,
    1,
  );
  assert.equal(
    findChosenRow(
      [row({ key: "a", id: winId, kind: "localGguf", section: "custom" })],
      slashId,
    )?.key,
    "a",
  );

  const posixUpper = "/mnt/Models/Qwen";
  const posixLower = "/mnt/models/Qwen";
  assert.equal(normPath(`${posixUpper}/`), posixUpper);
  assert.notEqual(normPath(posixUpper), normPath(posixLower));
  assert.equal(
    dedupeRows([
      row({ key: "u", id: posixUpper, kind: "local", section: "custom" }),
      row({ key: "l", id: posixLower, kind: "local", section: "custom" }),
    ]).length,
    2,
  );
  assert.equal(
    findChosenRow(
      [
        row({ key: "u", id: posixUpper, kind: "local", section: "custom" }),
        row({ key: "l", id: posixLower, kind: "local", section: "custom" }),
      ],
      posixLower,
    )?.key,
    "l",
  );

  const pickerSrc = readSrc(
    "components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
  );
  assert.match(
    pickerSrc,
    /isShadowedByActiveCacheRow\(\s*lora,\s*inventory\.cachedGguf,\s*inventory\.cachedModels/,
  );
  assert.match(pickerSrc, /normalizePathId\(/);
});

test("normalizePathId preserves literal backslashes and case in POSIX paths while keeping Windows and root-slash behavior", () => {
  const posixBackslash = String.raw`/mnt/models/Foo\Bar`;
  const posixSlash = "/mnt/models/foo/bar";

  assert.equal(normalizePathId(posixBackslash), posixBackslash);
  assert.equal(normalizePathId(`${posixBackslash}/`), posixBackslash);
  assert.notEqual(normalizePathId(posixBackslash), normalizePathId(posixSlash));

  const rows = [
    row({ key: "bs", id: posixBackslash, kind: "local", section: "custom" }),
    row({ key: "sl", id: posixSlash, kind: "local", section: "custom" }),
  ];

  assert.deepEqual(
    dedupeRows(rows).map((r) => r.key),
    ["bs", "sl"],
  );

  assert.equal(rowMatchesCheckpoint(rows[0], posixBackslash), true);
  assert.equal(rowMatchesCheckpoint(rows[0], posixSlash), false);
  assert.equal(rowMatchesCheckpoint(rows[1], posixBackslash), false);
  assert.equal(rowMatchesCheckpoint(rows[1], posixSlash), true);
  assert.equal(findChosenRow(rows, posixBackslash)?.key, "bs");
  assert.equal(findChosenRow(rows, posixSlash)?.key, "sl");

  assert.equal(
    normalizePathId("C:\\Models\\Qwen"),
    normalizePathId("c:/models/qwen/"),
  );
  assert.equal(normalizePathId("C:\\"), normalizePathId("c:/"));
  assert.equal(
    normalizePathId("\\\\server\\share\\Model"),
    normalizePathId("\\\\SERVER\\Share\\model\\"),
  );
  assert.equal(
    normalizePathId("\\\\server\\share\\Model"),
    "//server/share/model",
  );

  const uncSlash = "//SERVER/share/model";
  const uncBackslash = "\\\\server\\share\\model";
  assert.equal(normalizePathId(uncSlash), normalizePathId(uncBackslash));
  assert.equal(normalizePathId(uncSlash), "//server/share/model");

  const uncRows = [
    row({ key: "unc-slash", id: uncSlash, kind: "local", section: "custom" }),
    row({ key: "unc-bs", id: uncBackslash, kind: "local", section: "custom" }),
  ];
  assert.deepEqual(
    dedupeRows(uncRows).map((r) => r.key),
    ["unc-slash"],
  );
  assert.equal(rowMatchesCheckpoint(uncRows[0], uncBackslash), true);
  assert.equal(rowMatchesCheckpoint(uncRows[1], uncSlash), true);
  assert.equal(findChosenRow([uncRows[0]], uncBackslash)?.key, "unc-slash");
  assert.equal(findChosenRow([uncRows[1]], uncSlash)?.key, "unc-bs");

  // Triple-slash and all-slash paths must not be read as UNC shares.
  const posixTripleSlash = String.raw`///mnt/models/Foo\Bar`;
  assert.equal(normalizePathId(posixTripleSlash), posixTripleSlash);
  assert.equal(normalizePathId(`${posixTripleSlash}/`), posixTripleSlash);
  assert.equal(normalizePathId("/"), "/");
  assert.equal(normalizePathId("//"), "//");
  assert.equal(normalizePathId("///"), "///");
});

test("pathMatchesCacheRepo and isShadowedByActiveCacheRow keep uncached custom-folder quants visible while suppressing same-folder duplicates", () => {
  const folderBRepo =
    String.raw`C:\Users\alice\.cache\huggingface\hub\models--unsloth--Qwen3-8B-GGUF`;
  const folderBSnapWin = `${folderBRepo}\\snapshots\\hashB`;
  const folderBSnapAlt =
    "c:/users/ALICE/.cache/huggingface/hub/models--unsloth--qwen3-8b-gguf/snapshots/hashB/";
  const folderASnap =
    String.raw`E:\custom_models\hub\models--unsloth--Qwen3-8B-GGUF\snapshots\hashA`;

  const activeGgufQ8 = [
    {
      repo_id: "unsloth/Qwen3-8B-GGUF",
      load_id: "unsloth/Qwen3-8B-GGUF",
      cache_path: folderBRepo,
      partial: false,
      format_variant: null,
    },
  ];

  assert.equal(
    pathMatchesCacheRepo(folderASnap, "unsloth/Qwen3-8B-GGUF", folderBRepo),
    false,
  );
  assert.equal(
    isShadowedByActiveCacheRow(
      {
        id: folderASnap,
        localSource: "hf_cache",
        modelId: "unsloth/Qwen3-8B-GGUF",
        modelFormat: "gguf",
        formatVariant: undefined,
        isGguf: true,
      },
      activeGgufQ8,
      [],
    ),
    false,
  );

  assert.equal(
    pathMatchesCacheRepo(folderBSnapWin, "unsloth/Qwen3-8B-GGUF", folderBRepo),
    true,
  );
  assert.equal(
    pathMatchesCacheRepo(folderBSnapAlt, "unsloth/Qwen3-8B-GGUF", folderBRepo),
    true,
  );
  for (const sameFolderId of [folderBSnapWin, folderBSnapAlt, folderBRepo]) {
    assert.equal(
      isShadowedByActiveCacheRow(
        {
          id: sameFolderId,
          localSource: "hf_cache",
          modelId: "unsloth/Qwen3-8B-GGUF",
          modelFormat: "gguf",
          formatVariant: undefined,
          isGguf: true,
        },
        activeGgufQ8,
        [],
      ),
      true,
    );
  }

  // Prefix match must respect the repo boundary: repo-2 is not repo.
  const winRepoPrefix = String.raw`C:\hub\models--org--repo`;
  const winRepoSiblingSnap = String.raw`C:\hub\models--org--repo-2\snapshots\abc`;
  const posixRepoPrefix = "/mnt/hub/models--org--repo";
  const posixRepoSiblingSnap = "/mnt/hub/models--org--repo-2/snapshots/abc";
  assert.equal(
    pathMatchesCacheRepo(winRepoSiblingSnap, "org/repo", winRepoPrefix),
    false,
  );
  assert.equal(
    pathMatchesCacheRepo(posixRepoSiblingSnap, "org/repo", posixRepoPrefix),
    false,
  );
  assert.equal(
    pathMatchesCacheRepo(
      "/mnt/hub/models--org--repo/snapshots/abc",
      "org/repo",
      posixRepoPrefix,
    ),
    true,
  );
  assert.equal(
    pathMatchesCacheRepo(
      "/mnt/hub/models--org--Repo/snapshots/abc",
      "org/repo",
      posixRepoPrefix,
    ),
    false,
  );
  assert.equal(
    isShadowedByActiveCacheRow(
      {
        id: winRepoSiblingSnap,
        localSource: "hf_cache",
        modelId: "org/repo",
        modelFormat: "gguf",
        isGguf: true,
      },
      [
        {
          repo_id: "org/repo",
          load_id: "org/repo",
          cache_path: winRepoPrefix,
          partial: false,
          format_variant: null,
        },
      ],
      [],
    ),
    false,
  );

  // Empty cache_path: only an exact load_id match suppresses; others stay visible.
  const redactedMatch = [
    {
      repo_id: "unsloth/Qwen3-8B-GGUF",
      load_id: "ref:snap-123",
      cache_path: "",
      partial: false,
      format_variant: null,
    },
  ];
  const redactedBareLoadId = [
    {
      repo_id: "unsloth/Qwen3-8B-GGUF",
      load_id: "unsloth/Qwen3-8B-GGUF",
      cache_path: "",
      partial: false,
      format_variant: null,
    },
  ];
  assert.equal(
    isShadowedByActiveCacheRow(
      {
        id: "ref:snap-123",
        localSource: "hf_cache",
        modelId: "unsloth/Qwen3-8B-GGUF",
        modelFormat: "gguf",
        isGguf: true,
      },
      redactedMatch,
      [],
    ),
    true,
  );
  assert.equal(
    isShadowedByActiveCacheRow(
      {
        id: "ref:snap-other",
        localSource: "hf_cache",
        modelId: "unsloth/Qwen3-8B-GGUF",
        modelFormat: "gguf",
        isGguf: true,
      },
      redactedMatch,
      [],
    ),
    false,
  );
  assert.equal(
    isShadowedByActiveCacheRow(
      {
        id: folderASnap,
        localSource: "hf_cache",
        modelId: "unsloth/Qwen3-8B-GGUF",
        modelFormat: "gguf",
        isGguf: true,
      },
      redactedBareLoadId,
      [],
    ),
    false,
  );

  const mlxRepoB = String.raw`C:\hub\models--mlx-community--Qwen3-8B-MLX`;
  const mlxSnapB = `${mlxRepoB}\\snapshots\\rev1\\8bit`;
  const mlxSnapA = String.raw`E:\custom\hub\models--mlx-community--Qwen3-8B-MLX\snapshots\rev1\4bit`;
  const variantCachedModel = [
    {
      repo_id: "mlx-community/Qwen3-8B-MLX",
      load_id: "mlx-community/Qwen3-8B-MLX",
      cache_path: mlxRepoB,
      partial: false,
      model_format: "safetensors",
      format_variant: null,
      capabilities: { requires_variant: true },
    },
  ];
  assert.equal(
    isShadowedByActiveCacheRow(
      {
        id: mlxSnapA,
        localSource: "hf_cache",
        modelId: "mlx-community/Qwen3-8B-MLX",
        modelFormat: "safetensors",
      },
      [],
      variantCachedModel,
    ),
    false,
  );
  assert.equal(
    isShadowedByActiveCacheRow(
      {
        id: mlxSnapB,
        localSource: "hf_cache",
        modelId: "mlx-community/Qwen3-8B-MLX",
        modelFormat: "safetensors",
      },
      [],
      variantCachedModel,
    ),
    true,
  );

  const wholeRepoB = String.raw`C:\hub\models--org--Whole-Checkpoint`;
  const wholeCachedModel = [
    {
      repo_id: "org/Whole-Checkpoint",
      load_id: "org/Whole-Checkpoint",
      cache_path: wholeRepoB,
      partial: false,
      model_format: "safetensors",
      format_variant: null,
      capabilities: { requires_variant: false },
    },
  ];
  assert.equal(
    isShadowedByActiveCacheRow(
      {
        id: String.raw`E:\custom\hub\models--org--Whole-Checkpoint\snapshots\abc`,
        localSource: "hf_cache",
        modelId: "org/Whole-Checkpoint",
        modelFormat: "safetensors",
      },
      [],
      wholeCachedModel,
    ),
    true,
  );

  const customPrecisionSnap =
    String.raw`E:\custom\hub\models--org--Whole-Checkpoint\snapshots\rev1\4bit`;
  const sameFolderPrecisionSnap = `${wholeRepoB}\\snapshots\\rev1\\4bit`;
  const wholeCachedModelNoCaps = [
    {
      repo_id: "org/Whole-Checkpoint",
      load_id: "org/Whole-Checkpoint",
      cache_path: wholeRepoB,
      partial: false,
      model_format: "safetensors",
      format_variant: null,
    },
  ];
  for (const activeRows of [wholeCachedModel, wholeCachedModelNoCaps]) {
    assert.equal(
      isShadowedByActiveCacheRow(
        {
          id: customPrecisionSnap,
          localSource: "hf_cache",
          modelId: "org/Whole-Checkpoint",
          modelFormat: "safetensors",
          requiresVariant: true,
        },
        [],
        activeRows,
      ),
      false,
    );
    assert.equal(
      isShadowedByActiveCacheRow(
        {
          id: sameFolderPrecisionSnap,
          localSource: "hf_cache",
          modelId: "org/Whole-Checkpoint",
          modelFormat: "safetensors",
          requiresVariant: true,
        },
        [],
        activeRows,
      ),
      true,
    );
  }
});

test("a cache snapshot under a folder named gguf is not taken for a GGUF", () => {
  const id = "/archive/gguf-cache/hub/models--org--Text/snapshots/abc";
  assert.equal(nameLooksGguf(id, "hf_cache"), false);
  assert.equal(nameLooksGguf(id, "custom"), true);
  assert.equal(nameLooksGguf("/models/Foo-GGUF", undefined), true);
});

test("paths that differ only by case are separate favorites and loaded rows", () => {
  const row = (id: string): PickerRow => ({
    key: id,
    id,
    label: id,
    tab: DEVICE_TAB,
    kind: "local",
  });
  const rows = [row("/models/Foo"), row("/models/foo"), row("/models/foo/")];
  assert.deepEqual(
    filterRows(rows, FAVORITES_TAB, "", () => true).map((r) => r.id),
    ["/models/Foo", "/models/foo"],
  );
});

test("the picker matches loaded models by path identity", async () => {
  const src = await readFile(
    new URL(
      "../src/components/assistant-ui/composer-model-picker/composer-model-picker.tsx",
      import.meta.url,
    ),
    "utf8",
  );
  assert.match(src, /loaded\.set\(normalizePathId\(servedAs\(m\)\), m\)/);
  assert.match(src, /loaded\.get\(normalizePathId\(row\.id\)\)/);
});
