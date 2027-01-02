// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as prompt from "../src/lib/full-install-prompt.ts";
import { open, react } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type HardwareInfoModule = typeof import("../src/hooks/use-hardware-info.ts");
type Tools = typeof import("../src/features/create/create-tools.tsx");
type Toast = { text: string; action?: { label: string } };

const LIGHT = {
  chatOnlyReason: "no_torch" as string | null,
  chatOnlyHint: null as string | null,
  deviceType: "windows",
  cpuTraining: false,
  detectionDeferred: false,
  restarted: false,
  lightInstall: null as boolean | null,
  trainable: false,
  isTrainUnavailable: () => !host.trainable,
  capabilitiesUnknown: () => host.detectionDeferred || host.restarted,
};
const host = { ...LIGHT };
const on = (over: Partial<typeof LIGHT> = {}) => Object.assign(host, LIGHT, over);

const toasts: Toast[] = [];
const say = (text: string, options: Omit<Toast, "text">) => toasts.push({ text, ...options });
let pathname = "/video";
let workflow: string | undefined;
let making = false;
let checks = 0;
let started = false;
let answer = () => {};
// As useFullInstallUpgrade: no upgrade before the verdict, or where something else blocks training.
const upgradable = () => host.chatOnlyReason === "no_torch" && !host.chatOnlyHint && !host.detectionDeferred;
const { load, view, stubs } = createShell({
  react: { ...react, Fragment: "Fragment" },
  "@/config/env": {
    usePlatformStore: Object.assign((select: (state: typeof host) => unknown) => select(host), { getState: () => host }),
    hardwareCheckStarted: () => started,
    fetchDeviceType: () => {
      checks += 1;
      return new Promise<void>((done) => {
        answer = done;
      });
    },
  },
  "@/hooks/use-full-install-upgrade": {
    useFullInstallUpgrade: () => (upgradable() ? {} : null),
    // As canUpgradeForVideo: what a Mac lacks for training does not stop it.
    useFullInstallBringsVideo: () =>
      host.chatOnlyReason === "no_torch" && !host.detectionDeferred && (host.deviceType === "mac" || !host.chatOnlyHint) ? {} : null,
    usePyTorchCanBeAdded: () => host.detectionDeferred || (host.chatOnlyReason === "no_torch" && !host.chatOnlyHint),
  },
  "@/lib/full-install-prompt": prompt,
  "@/lib/toast": { toast: { info: say, error: say } },
  "@tanstack/react-router": {
    useNavigate: () => () => Promise.resolve(),
    useRouterState: ({ select }: { select: (state: object) => unknown }) => select({ location: { pathname } }),
  },
});
const tools = load<Tools>("create-tools.tsx");
const { ToolBar, TRAIN_TOOL } = tools;

const NEEDS_GPU = "needs an NVIDIA, AMD or Intel GPU";
const AMD_HINT = "Studio cannot open /dev/kfd; add this user to the render group.";

function rail(train: () => object, onOpen: () => void = () => assert.fail("a blocked Train opened")) {
  toasts.length = 0;
  checks = 0;
  started = false;
  pathname = "/video";
  workflow = undefined;
  making = false;
  prompt.useFullInstallPrompt.setState({ offerable: true, open: false, openAfter: undefined });
  const page = open(ToolBar as (props: object) => unknown, () => ({
    label: "Tools",
    page: "/video",
    value: "create",
    workflow,
    making,
    onPick: () => {},
    fix: { label: "Select model", onClick: () => {} },
    tools: [
      { id: "restyle", label: "Restyle", blocked: "Restyling a video needs PyTorch.", needsPyTorch: true, unchecked: tools.useTrainUnchecked("video") },
      { id: "edit", label: "Edit", blocked: "This model cannot edit." },
      { id: "create", label: "Create" },
      { id: "inpaint", label: "Inpaint", blocked: "Another engine can.", fix: { label: "Open settings", onClick: () => {} } },
    ],
    apart: { ...TRAIN_TOOL, onOpen, ...train() },
  }));
  const button = (id: string) => page.find("button")[["restyle", "edit", "create", "inpaint", "train"].indexOf(id)];
  return {
    settle: page.settle,
    press: async (id: string) => {
      await page.settle();
      (button(id).props.onClick as () => void)();
      await page.settle();
    },
    seen: () => {
      const { open: asked, openAfter } = prompt.useFullInstallPrompt.getState();
      return { asked, openAfter, toasts: toasts.map(({ text, action }) => [text, action?.label]) };
    },
    greyed: (id: string) =>
      button(id).props["aria-disabled"] === true && /opacity-40/.test(String(button(id).props.className)),
    title: (id: string) => String(button(id).props.title),
  };
}

const audio = () => ({
  blocked: tools.useTrainBlocked("audio"),
  needsPyTorch: tools.useTrainNeedsPyTorch("audio"),
  unchecked: tools.useTrainUnchecked("audio"),
});
const NOTHING = { asked: false, openAfter: undefined, toasts: [] };

test("a tool that another engine has offers the settings, and the others another model", async () => {
  on();
  for (const [id, toast] of [
    ["edit", ["This model cannot edit.", "Select model"]],
    ["inpaint", ["Another engine can.", "Open settings"]],
  ] as const) {
    const page = rail(() => ({}));
    await page.press(id);
    assert.deepEqual(page.seen(), { ...NOTHING, toasts: [toast] });
  }
});

test("Train without PyTorch looks pressable, opens the window at once and leads back to its page", async () => {
  on();
  for (const media of ["images", "audio"] as const)
    assert.equal(tools.useTrainBlocked(media), "Training needs PyTorch.");
  const blocked = tools.useVideoTrainBlocked(null);
  assert.equal(blocked, "Training needs PyTorch.");
  for (const media of ["images", "audio", "video"] as const) assert.equal(tools.useTrainNeedsPyTorch(media), true);
  const page = rail(() => ({ blocked, needsPyTorch: true }));
  await page.press("train");
  assert.equal(page.greyed("train"), false);
  assert.deepEqual(page.seen(), { asked: true, openAfter: "/video", toasts: [] });
  assert.equal(checks, 0);
});

test("Train is greyed and says why where the window cannot open or would not help", async () => {
  for (const [hint, needsPyTorch] of [[AMD_HINT, true], [null, false]] as const) {
    on({ chatOnlyHint: hint });
    const page = rail(() => ({ blocked: "The reason.", needsPyTorch }));
    await page.press("train");
    assert.equal(page.greyed("train"), true);
    assert.deepEqual(page.seen(), { ...NOTHING, toasts: [["The reason.", undefined]] });
  }
});

test("a click before the hardware check waits for it, then follows the same rules", async () => {
  const cases = [
    [{}, { asked: true, openAfter: "/video", toasts: [] }],
    [{ cpuTraining: true }, { ...NOTHING, toasts: [[NEEDS_GPU, undefined]] }],
    [{ chatOnlyHint: AMD_HINT }, { ...NOTHING, toasts: [[AMD_HINT, undefined]] }],
  ] as const;
  for (const [verdict, expected] of cases) {
    on({ detectionDeferred: true, chatOnlyReason: null });
    const page = rail(audio);
    await page.press("train");
    assert.equal(checks, 1);
    assert.deepEqual(page.seen(), NOTHING);
    assert.equal(page.title("train"), "shell.navigation.trainChecking");
    on(verdict);
    answer();
    await page.settle();
    const { toasts: said, ...window } = page.seen();
    const { toasts: wanted, ...wantedWindow } = expected;
    assert.deepEqual(window, wantedWindow);
    assert.equal(said.length, wanted.length);
    if (wanted.length) assert.match(String(said[0][0]), new RegExp(wanted[0][0]));
  }
});

test("where PyTorch works, the click opens Train once the check is done", async () => {
  on({ detectionDeferred: true, chatOnlyReason: null });
  let opened = 0;
  const page = rail(audio, () => void (opened += 1));
  await page.press("train");
  assert.equal(opened, 0);
  on({ chatOnlyReason: null, trainable: true });
  await page.settle();
  await page.settle();
  assert.equal(opened, 1);
});

test("with PyTorch installed, Train opens at once, also before the hardware check", async () => {
  for (const media of ["images", "audio"] as const) {
    on({ detectionDeferred: true, chatOnlyReason: null, lightInstall: false });
    assert.equal(tools.useTrainUnchecked(media), false);
    let opened = 0;
    const page = rail(audio, () => void (opened += 1));
    await page.press("train");
    assert.equal(opened, 1);
    assert.equal(checks, 0);
    assert.deepEqual(page.seen(), NOTHING);
  }
  on({ detectionDeferred: true, lightInstall: true });
  assert.equal(tools.useTrainUnchecked("images"), true);
});

test("starting a picture drops the click that waits, one already being made does not", async () => {
  for (const before of [false, true]) {
    on({ detectionDeferred: true, chatOnlyReason: null });
    const page = rail(audio);
    making = before;
    await page.press("train");
    making = true;
    await page.settle();
    on();
    answer();
    await page.settle();
    assert.equal(page.seen().asked, before);
  }
});

test("a check that ends after the page or the workflow changed opens nothing and reports nothing", async () => {
  const ways = {
    page: () => void (pathname = "/chat"),
    toolbar: (page: ReturnType<typeof rail>) => page.press("create"),
    // As the Audio page's All tools menu, which does not go through the toolbar.
    "another picker": () => void (workflow = "transcribe"),
    favorites: () => view.getState().setFavorites(true),
  };
  for (const [way, leave] of Object.entries(ways))
    for (const found of [true, false]) {
      on({ detectionDeferred: true, chatOnlyReason: null });
      const page = rail(audio);
      await page.press("train");
      await leave(page);
      await page.settle();
      assert.equal(page.title("train"), "undefined", way);
      if (found) on();
      answer();
      await page.settle();
      pathname = "/video";
      workflow = undefined;
      view.getState().setFavorites(false);
      await page.settle();
      assert.deepEqual(page.seen(), NOTHING, `${way}, ${found ? "found" : "failed"}`);
    }
});

test("a workflow that changes in the same update as the answer still drops the click", async () => {
  on({ detectionDeferred: true, chatOnlyReason: null });
  const page = rail(audio);
  await page.press("train");
  workflow = "music";
  on();
  await page.settle();
  assert.deepEqual(page.seen(), NOTHING);
});

test("a new click is not ended by the failure of a dropped one", async () => {
  on({ detectionDeferred: true, chatOnlyReason: null });
  const page = rail(audio);
  await page.press("train");
  const first = answer;
  workflow = "transcribe";
  await page.settle();
  await page.press("train");
  first();
  await page.settle();
  assert.deepEqual(page.seen(), NOTHING);
  assert.equal(page.title("train"), "shell.navigation.trainChecking");
  on();
  answer();
  await page.settle();
  assert.deepEqual(page.seen(), { asked: true, openAfter: "/video", toasts: [] });
});

test("a check that cannot start says so, and the next click tries again", async () => {
  on({ detectionDeferred: true, chatOnlyReason: null });
  const page = rail(audio);
  await page.press("train");
  answer();
  await page.settle();
  assert.match(page.seen().toasts[0][0] as string, /Could not check this computer's hardware/);
  await page.press("train");
  assert.equal(checks, 2);
});

test("a click while the server restarts is ended by a failed read, and kept while the new server checks", async () => {
  for (const reached of [false, true]) {
    on({ restarted: true, chatOnlyReason: null });
    const page = rail(audio);
    await page.press("train");
    started = reached;
    answer();
    await page.settle();
    assert.equal(page.seen().toasts.length, reached ? 0 : 1);
    assert.equal(page.title("train"), reached ? "shell.navigation.trainChecking" : "undefined");
    on();
    await page.settle();
    assert.equal(page.seen().asked, reached);
  }
});

test("PyTorch is not offered for speech and video on a computer that cannot train them", () => {
  for (const over of [{ cpuTraining: true }, { deviceType: "mac" }]) {
    on(over);
    assert.ok(tools.useTrainBlocked("audio")?.includes(NEEDS_GPU));
    assert.ok(tools.useVideoTrainBlocked(null)?.includes(NEEDS_GPU));
    assert.equal(tools.useTrainNeedsPyTorch("audio"), false);
    assert.equal(tools.useTrainNeedsPyTorch("video"), false);
    // SDXL trains there.
    assert.equal(tools.useTrainBlocked("images"), "Training needs PyTorch.");
    assert.equal(tools.useTrainNeedsPyTorch("images"), true);
  }
});

test("a missing permission is named, also when the server only knows that PyTorch is absent", () => {
  on({ deviceType: "linux", chatOnlyHint: AMD_HINT });
  assert.equal(tools.useTrainBlocked("images"), AMD_HINT);
  assert.equal(tools.useTrainBlocked("audio"), AMD_HINT);
  assert.equal(tools.useVideoTrainBlocked("Video needs PyTorch. Upgrade to the full install to add it."), AMD_HINT);
});

test("Video passes on the server's reason unless only PyTorch is missing", () => {
  on({ chatOnlyReason: "torch_cuda_unavailable" });
  assert.equal(tools.useVideoTrainBlocked("This host has a GPU, but video cannot use it."), "This host has a GPU, but video cannot use it.");
  on();
  assert.equal(tools.useVideoTrainBlocked("Upgrade to the full install to add it."), "Training needs PyTorch.");
});

test("Restyle opens the window too, and a tool blocked for another reason keeps its message", async () => {
  on();
  const page = rail(() => ({}));
  await page.press("restyle");
  assert.equal(page.greyed("restyle"), false);
  assert.deepEqual(page.seen(), { asked: true, openAfter: "/video", toasts: [] });
  prompt.closeFullInstall();
  await page.press("edit");
  assert.equal(page.greyed("edit"), true);
  assert.deepEqual(page.seen(), { ...NOTHING, openAfter: "/video", toasts: [["This model cannot edit.", "Select model"]] });
});

test("Restyle waits for the hardware check like Train, and the click is dropped the same way", async () => {
  for (const leave of [false, true]) {
    on({ detectionDeferred: true });
    const page = rail(audio);
    await page.press("restyle");
    assert.equal(checks, 1);
    assert.equal(page.greyed("restyle"), false);
    assert.deepEqual(page.seen(), NOTHING);
    if (leave) workflow = "animate";
    await page.settle();
    on();
    answer();
    await page.settle();
    assert.deepEqual(page.seen(), leave ? NOTHING : { asked: true, openAfter: "/video", toasts: [] });
  }
});

test("a later click on the other tool replaces the one that waits", async () => {
  on({ detectionDeferred: true });
  const page = rail(audio);
  await page.press("train");
  await page.press("restyle");
  assert.equal(page.title("train"), "undefined");
  on({ deviceType: "mac" });
  answer();
  await page.settle();
  // Train would have named the missing GPU.
  assert.deepEqual(page.seen(), { asked: true, openAfter: "/video", toasts: [] });
});

test("what only blocks training on a Mac does not stop Restyle's window", async () => {
  on({ deviceType: "mac", chatOnlyHint: "Training on this Mac needs MLX, which requires macOS 14." });
  const page = rail(() => ({ blocked: "Training needs PyTorch.", needsPyTorch: true }));
  await page.press("restyle");
  assert.deepEqual(page.seen(), { asked: true, openAfter: "/video", toasts: [] });
  assert.equal(prompt.useFullInstallPrompt.getState().forTraining, false);
  prompt.closeFullInstall();
  await page.press("train");
  assert.equal(page.seen().asked, false);
});

test("Restyle says why, with no install button, where the window cannot open", async () => {
  on({ chatOnlyHint: AMD_HINT });
  const page = rail(() => ({}));
  await page.press("restyle");
  assert.equal(page.greyed("restyle"), true);
  assert.deepEqual(page.seen(), { ...NOTHING, toasts: [["Restyling a video needs PyTorch.", "Select model"]] });
});

test("the pages and the sidebar feed the window the right answer", () => {
  assert.match(
    readSrc("components/app-sidebar.tsx"),
    /const offerable = fullInstall !== null \|\| \(fullInstallOffered && capabilitiesUnknown\);\s*const offerableForMedia = offerable \|\| videoInstall !== null;/,
  );
  assert.match(
    readSrc("features/video/video-page.tsx"),
    /blocked: canTrain \? undefined : trainBlocked,\s*needsPyTorch: trainNeedsPyTorch,\s*unchecked: !canTrain && trainUnchecked,/,
  );
  // The server says whether PyTorch is all Restyle lacks, whatever the local video engine can do.
  assert.match(
    readSrc("features/video/video-page.tsx"),
    /needsPyTorch: restyleNeedsPyTorch,\s*unchecked: restyleNeedsPyTorch && trainUnchecked,\s*blocked: restyleNeedsPyTorch\s*\?/,
  );
  assert.match(readSrc("features/images/images-page.tsx"), /needsPyTorch, unchecked: trainUnchecked,/);
  // Music, Change voice, Edit words and Clean & split cannot be trained on any install.
  assert.match(
    readSrc("features/audio/audio-page.tsx"),
    /blocked: workflowTab\.createTrain \? trainBlocked : undefined,\s*needsPyTorch: trainNeedsPyTorch,\s*unchecked: workflowTab\.createTrain && trainUnchecked,/,
  );
  // One of its tools holds several workflows.
  assert.match(readSrc("features/audio/audio-page.tsx"), /value: wallOpen \? "" : tabOf\(activeIntent\),\s*workflow: activeIntent,/);
});

test("each page says when it starts to make something", () => {
  assert.match(readSrc("features/images/images-page.tsx"), /making: busy === "generating" \|\| compareRun !== null,/);
  assert.match(readSrc("features/video/video-page.tsx"), /making: generating,/);
  assert.match(readSrc("features/audio/audio-page.tsx"), /making: busy === "generating",/);
});

test("Restyle asks for PyTorch on a server too old to say whether that is all it lacks", async () => {
  const read = async (reply: Record<string, unknown>) => {
    const hook = loadWithStubs<HardwareInfoModule>(new URL("../src/hooks/use-hardware-info.ts", import.meta.url), {
      react: { useEffect: () => {}, useState: () => [] },
      "@/features/auth": { authFetch: async () => ({ ok: true, json: async () => reply }) },
    });
    return (await hook.refreshHardwareInfo()).videoRestyleNeedsPyTorch;
  };
  assert.equal(await read({ video_native_only: true }), true);
  assert.equal(await read({ video_native_only: false }), false);
  // A server that answers is believed.
  assert.equal(await read({ video_native_only: true, video_restyle_needs_pytorch: false }), false);
  assert.equal(await read({ video_native_only: false, video_restyle_needs_pytorch: true }), true);
});

stubs["./create-tools"] = tools;
const { CreateHeader } = load<typeof import("../src/features/create/create-layout.tsx")>("create-layout.tsx");
const fastButton = async (kind: string) => {
  prompt.useFullInstallPrompt.setState({ open: false, openAfter: undefined, model: undefined });
  const header = open(CreateHeader as (props: object) => unknown, () => ({ kind, search: false, tools: { tools: [], value: null } }));
  await header.settle();
  return header.find("button").find((button) => button.props["data-fast-generation"] !== undefined);
};

test("Images, Video and Audio offer fast generation at the top without PyTorch, and the click asks first", async () => {
  on({ lightInstall: true });
  for (const kind of ["images", "video", "audio"]) {
    const button = await fastButton(kind);
    assert.equal(button?.props.title, "settings.general.fullInstall.enableFast");
    (button?.props.onClick as () => void)();
    const { open: asked, openAfter, model, forTraining } = prompt.useFullInstallPrompt.getState();
    assert.deepEqual({ asked, openAfter, model, forTraining }, { asked: true, openAfter: `/${kind}`, model: undefined, forTraining: false });
  }
  prompt.closeFullInstall();
});

test("the fast generation button is not there with PyTorch, not even before the hardware check", async () => {
  on({ chatOnlyReason: null, lightInstall: false });
  assert.equal(await fastButton("images"), undefined);
  for (const lightInstall of [false, null]) {
    on({ chatOnlyReason: null, detectionDeferred: true, lightInstall });
    assert.equal(await fastButton("images"), undefined);
  }
  on({ detectionDeferred: true, lightInstall: true });
  assert.ok(await fastButton("images"));
  // Where PyTorch cannot be added, or would not make anything faster, there is nothing to offer.
  on({ chatOnlyHint: AMD_HINT, lightInstall: true });
  assert.equal(await fastButton("images"), undefined);
});

test("a click on fast generation before the hardware check waits, and is dropped like one on Train", async () => {
  const ways = {
    stay: () => {},
    leave: () => void (pathname = "/chat"),
    generate: () => void (making = true),
  };
  for (const [way, act] of Object.entries(ways)) {
    toasts.length = 0;
    checks = 0;
    started = false;
    pathname = "/images";
    making = false;
    on({ detectionDeferred: true, lightInstall: true });
    prompt.useFullInstallPrompt.setState({ open: false, openAfter: undefined, model: undefined });
    const header = open(CreateHeader as (props: object) => unknown, () => ({
      kind: "images",
      search: false,
      tools: { tools: [], value: "create", making },
    }));
    const press = async () => {
      await header.settle();
      const button = header.find("button").find(({ props }) => props["data-fast-generation"] !== undefined);
      (button?.props.onClick as () => void)();
      await header.settle();
    };
    await press();
    assert.equal(checks, 1);
    assert.equal(prompt.useFullInstallPrompt.getState().open, false, way);
    act();
    await header.settle();
    on({ lightInstall: true });
    answer();
    await header.settle();
    assert.equal(prompt.useFullInstallPrompt.getState().open, way === "stay", way);
    prompt.closeFullInstall();
  }
  // A check that fails says so, and one that finds a missing permission names it.
  pathname = "/images";
  making = false;
  for (const [after, said] of [[{ detectionDeferred: true, lightInstall: true }, "Could not check"], [{ chatOnlyHint: AMD_HINT, lightInstall: true }, "render group"]] as const) {
    toasts.length = 0;
    on({ detectionDeferred: true, lightInstall: true });
    const header = open(CreateHeader as (props: object) => unknown, () => ({ kind: "images", search: false, tools: { tools: [], value: "create" } }));
    await header.settle();
    const button = header.find("button").find(({ props }) => props["data-fast-generation"] !== undefined);
    (button?.props.onClick as () => void)();
    await header.settle();
    on(after);
    answer();
    await header.settle();
    assert.equal(prompt.useFullInstallPrompt.getState().open, false);
    assert.match(toasts[0]?.text ?? "", new RegExp(said));
  }
});

test("the window offers Cancel and Install, and both of its texts name what PyTorch brings", async () => {
  const { default: en } = await import("../src/i18n/locales/en.ts").then((m) => ({ default: Object.values(m).find((v) => typeof v === "object" && v && "settings" in v) as never }));
  const texts = (en as { settings: { general: { fullInstall: Record<string, string> } } }).settings.general.fullInstall;
  const brings = "4x faster video and image generation, training and exporting need PyTorch, which takes 5 GB of disk space.";
  assert.equal(texts.enableFast, "Enable Fast Generation");
  assert.equal(texts.install, "Install");
  assert.equal(texts.confirmTitle, "PyTorch needs to be installed");
  assert.equal(texts.confirmDescription, brings);
  for (const key of ["modelDescription", "modelDescriptionNoGguf"]) assert.ok(texts[key].startsWith(`${brings} `), key);
});
