// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Profile UI, real startup-screen recovery actions, native origin sync before first use,
// and the Task 4 switch-race handoffs.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test, { after, type TestContext } from "node:test";

import * as React from "react";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import * as jsxRuntime from "react/jsx-runtime";

import * as connectionProfiles from "../src/features/auth/connection-profiles.ts";
import * as apiTargetModule from "../src/lib/api-target.ts";
import { normalizeHubUrl } from "../src/lib/api-target.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Profile = { id: string; name: string; hubUrl: string; hubId?: string };
type ProfileState = { profiles: Profile[]; selectedProfileId: string | null };
type ApiTarget =
  | { kind: "local"; port: number }
  | { kind: "remote"; profileId: string; baseUrl: string };

type ControllerDeps = {
  verifyHub: (hubUrl: string) => Promise<unknown>;
  verifiedStoredHubUrls: (
    profiles: readonly Profile[],
  ) => Promise<string[]>;
  syncHubOrigins: (hubUrls: string[]) => Promise<{ reloadRequired: boolean }>;
  relaunch: () => Promise<void>;
  persistProfiles: (profiles: Profile[]) => void;
  persistSelection: (profileId: string | null) => void;
  announceSelection: (profileId: string | null) => void;
  clearProfileSession: (profileId: string) => void;
  clearProfileAccountState: (profileId: string) => void | Promise<void>;
  createProfileId: () => string;
  confirmInsecureHub: (hubUrl: string) => Promise<boolean>;
};

type Controller = {
  getState: () => ProfileState;
  addHub: (input: { name: string; hubUrl: string }) => Promise<boolean>;
  selectHub: (profileId: string) => Promise<boolean>;
  renameHub: (profileId: string, name: string) => void;
  removeHub: (profileId: string) => Promise<void>;
  useLocal: () => void;
};

type PanelModule = {
  ConnectionProfilesPanel: (props?: { controller?: Controller }) => unknown;
  ConnectionProfilesPanelView: (props: Record<string, unknown>) => unknown;
  createConnectionProfilesController: (
    initial: ProfileState,
    deps: ControllerDeps,
  ) => Controller;
  connectionTargetSummary: (
    state: ProfileState,
    target?: ApiTarget,
  ) => { label: string; detail: string };
};

const PANEL_URL = new URL(
  "../src/features/settings/components/connection-profiles-panel.tsx",
  import.meta.url,
);

function loadPanel(): PanelModule {
  return loadWithStubs<PanelModule>(PANEL_URL, {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/features/auth": {
      ...connectionProfiles,
      verifyStudioHub: async () => ({
        service: "Unsloth UI Backend",
        studioRootId: "root",
      }),
    },
    "@/lib/api-target": { ...apiTargetModule, normalizeHubUrl },
    "@/lib/api-base": {
      isTauri: false,
      getApiTarget: (): ApiTarget => ({ kind: "local", port: 8888 }),
    },
    "@/features/auth/profile-sessions": {
      clearProfileSession: () => undefined,
    },
    "@/lib/account-transition": {
      clearProfileAccountState: () => undefined,
    },
    "@/components/ui/button": {
      Button: (props: Record<string, unknown>) =>
        createElement(
          "button",
          { type: "button", disabled: props.disabled },
          props.children as never,
        ),
    },
    "@/components/ui/input": {
      Input: (props: Record<string, unknown>) =>
        createElement("input", {
          type: props.type ?? "text",
          value: props.value as string,
        }),
    },
    "@/components/ui/label": {
      Label: (props: { children?: unknown }) =>
        createElement("span", null, props.children as never),
    },
    "@tauri-apps/api/core": {
      invoke: async () => ({ reloadRequired: false }),
    },
    "@tauri-apps/plugin-process": { relaunch: async () => undefined },
  });
}

function controllerHarness(initial: ProfileState) {
  const calls: string[] = [];
  let profiles = initial.profiles.map((profile) => ({ ...profile }));
  let selectedProfileId = initial.selectedProfileId;
  const deps: ControllerDeps = {
    verifyHub: async () => {
      calls.push("verify");
      return { service: "Unsloth UI Backend", studioRootId: "root" };
    },
    verifiedStoredHubUrls: async (profiles) => {
      calls.push(`verify-stored:${profiles.map((profile) => profile.id).join("|")}`);
      return profiles.map((profile) => profile.hubUrl);
    },
    syncHubOrigins: async (hubUrls) => {
      calls.push(`sync:${hubUrls.join("|")}`);
      return { reloadRequired: false };
    },
    relaunch: async () => {
      calls.push("relaunch");
    },
    persistProfiles: (next) => {
      calls.push(`persist:${next.map((profile) => profile.id).join("|")}`);
      profiles = next;
    },
    persistSelection: (profileId) => {
      calls.push(`select:${profileId ?? "local"}`);
      selectedProfileId = profileId;
    },
    announceSelection: (profileId) => {
      calls.push(`announce:${profileId ?? "local"}`);
    },
    clearProfileSession: (profileId) => {
      calls.push(`clear-session:${profileId}`);
    },
    clearProfileAccountState: (profileId) => {
      calls.push(`clear-account:${profileId}`);
    },
    createProfileId: () => "new-hub",
    confirmInsecureHub: async () => true,
  };
  return {
    deps,
    calls,
    setVerify(verify: ControllerDeps["verifyHub"]) {
      deps.verifyHub = verify;
    },
    setSync(sync: ControllerDeps["syncHubOrigins"]) {
      deps.syncHubOrigins = sync;
    },
    setConfirm(confirm: ControllerDeps["confirmInsecureHub"]) {
      deps.confirmInsecureHub = confirm;
    },
    state: () => ({ profiles, selectedProfileId }),
  };
}

test("adding a hub verifies it, synchronizes only its origin, then activates it", async () => {
  const panel = loadPanel();
  const world = controllerHarness({ profiles: [], selectedProfileId: null });
  const controller = panel.createConnectionProfilesController(
    { profiles: [], selectedProfileId: null },
    world.deps,
  );

  const activated = await controller.addHub({
    name: " Office ",
    hubUrl: " HTTPS://Studio.Example.com/// ",
  });

  assert.equal(activated, true);
  assert.deepEqual(world.calls, [
    "verify",
    "verify-stored:",
    "sync:https://studio.example.com",
    "persist:new-hub",
    "select:new-hub",
    "announce:new-hub",
  ]);
  assert.deepEqual(world.state(), {
    profiles: [
      {
        id: "new-hub",
        name: "Office",
        hubUrl: "https://studio.example.com",
        // The verified install identity is pinned at pairing time.
        hubId: "root",
      },
    ],
    selectedProfileId: "new-hub",
  });
  assert.equal(
    JSON.stringify(world.state()).toLowerCase().includes("password"),
    false,
  );
});

test("an unverified hub is never synchronized, stored, or selected", async () => {
  const panel = loadPanel();
  const world = controllerHarness({ profiles: [], selectedProfileId: null });
  world.setVerify(async () => {
    world.calls.push("verify");
    throw new Error("that is not a Studio hub");
  });
  const controller = panel.createConnectionProfilesController(
    { profiles: [], selectedProfileId: null },
    world.deps,
  );

  await assert.rejects(
    controller.addHub({ name: "Office", hubUrl: "https://studio.example.com" }),
    /not a Studio hub/,
  );
  assert.deepEqual(world.calls, ["verify"]);
  assert.deepEqual(world.state(), { profiles: [], selectedProfileId: null });
});

test("hub URLs with embedded credentials are rejected before any verification or sync", async () => {
  const panel = loadPanel();
  const world = controllerHarness({ profiles: [], selectedProfileId: null });
  const controller = panel.createConnectionProfilesController(
    { profiles: [], selectedProfileId: null },
    world.deps,
  );

  await assert.rejects(
    controller.addHub({
      name: "Leaky",
      hubUrl: "https://user:secret@studio.example.com",
    }),
    /credentials/,
  );
  assert.deepEqual(world.calls, []);
});

test("selecting a stored hub verifies and synchronizes only that origin", async () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
      { id: "tailnet", name: "Tailnet", hubUrl: "http://studio.tail1234.ts.net:8000" },
    ],
    selectedProfileId: "office",
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  assert.equal(await controller.selectHub("tailnet"), true);
  assert.deepEqual(world.calls, [
    "verify",
    // The previously unpinned profile pins the identity it just verified with.
    "persist:office|tailnet",
    "verify-stored:office",
    "sync:https://studio.example.com|http://studio.tail1234.ts.net:8000",
    "select:tailnet",
    "announce:tailnet",
  ]);
});

test("selecting a hub whose install identity changed is refused before any sync or selection", async () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      {
        id: "office",
        name: "Office",
        hubUrl: "https://studio.example.com",
        hubId: "original-install",
      },
      { id: "home", name: "Home", hubUrl: "https://home.example.com" },
    ],
    selectedProfileId: "home",
  });
  // The URL now answers as a different install (reinstall, repointed tunnel).
  world.setVerify(async () => {
    world.calls.push("verify");
    return { service: "Unsloth UI Backend", studioRootId: "reinstalled" };
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  await assert.rejects(controller.selectHub("office"), /not the install this profile was paired with/);
  assert.deepEqual(world.calls, ["verify"]);
  assert.equal(world.state().selectedProfileId, "home");
});

test("pairing and selecting fail closed when verification reports no identity", async () => {
  const panel = loadPanel();

  // Pairing: a verify result without an identity creates no profile and
  // syncs no origin.
  const addWorld = controllerHarness({ profiles: [], selectedProfileId: null });
  addWorld.setVerify(async () => {
    addWorld.calls.push("verify");
    return { service: "Unsloth UI Backend" };
  });
  const addController = panel.createConnectionProfilesController(addWorld.state(), addWorld.deps);
  await assert.rejects(
    addController.addHub({ name: "Office", hubUrl: "https://studio.example.com" }),
    /did not report an install identity/,
  );
  assert.deepEqual(addWorld.calls, ["verify"]);
  assert.deepEqual(addWorld.state().profiles, []);

  // Selecting: a pinned profile whose verification carries no identity is
  // refused the same way as a changed one.
  const selectWorld = controllerHarness({
    profiles: [
      {
        id: "office",
        name: "Office",
        hubUrl: "https://studio.example.com",
        hubId: "original-install",
      },
      { id: "home", name: "Home", hubUrl: "https://home.example.com" },
    ],
    selectedProfileId: "home",
  });
  selectWorld.setVerify(async () => {
    selectWorld.calls.push("verify");
    return { service: "Unsloth UI Backend" };
  });
  const selectController = panel.createConnectionProfilesController(
    selectWorld.state(),
    selectWorld.deps,
  );
  await assert.rejects(
    selectController.selectHub("office"),
    /not the install this profile was paired with/,
  );
  assert.deepEqual(selectWorld.calls, ["verify"]);
  assert.equal(selectWorld.state().selectedProfileId, "home");
});

test("selecting an unpinned hub pins the identity it verified with", async () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
      { id: "home", name: "Home", hubUrl: "https://home.example.com" },
    ],
    selectedProfileId: "home",
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  assert.equal(await controller.selectHub("office"), true);
  assert.deepEqual(world.state().profiles, [
    {
      id: "office",
      name: "Office",
      hubUrl: "https://studio.example.com",
      hubId: "root",
    },
    { id: "home", name: "Home", hubUrl: "https://home.example.com" },
  ]);
});

test("a newly added origin that requires a native reload persists the choice and relaunches", async () => {
  const panel = loadPanel();
  const world = controllerHarness({ profiles: [], selectedProfileId: null });
  world.setSync(async (hubUrls) => {
    world.calls.push(`sync:${hubUrls.join("|")}`);
    return { reloadRequired: true };
  });
  const controller = panel.createConnectionProfilesController(
    { profiles: [], selectedProfileId: null },
    world.deps,
  );

  assert.equal(
    await controller.addHub({ name: "Office", hubUrl: "https://studio.example.com" }),
    false,
  );
  assert.deepEqual(world.calls, [
    "verify",
    "verify-stored:",
    "sync:https://studio.example.com",
    "persist:new-hub",
    "select:new-hub",
    "relaunch",
  ]);
  assert.equal(world.state().selectedProfileId, "new-hub");
});

test("renaming keeps the hub URL and exposes no credential field", () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [{ id: "office", name: "Office", hubUrl: "https://studio.example.com" }],
    selectedProfileId: "office",
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  controller.renameHub("office", "  Studio  ");
  assert.deepEqual(world.calls, ["persist:office"]);
  assert.deepEqual(world.state().profiles, [
    { id: "office", name: "Studio", hubUrl: "https://studio.example.com" },
  ]);
});

test("removing the active hub falls back to explicit local mode; removing others does not", async () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
      { id: "tailnet", name: "Tailnet", hubUrl: "http://studio.tail1234.ts.net:8000" },
    ],
    selectedProfileId: "office",
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  await controller.removeHub("tailnet");
  assert.deepEqual(world.calls, [
    "clear-session:tailnet",
    "clear-account:tailnet",
    "persist:office",
    "verify-stored:office",
    "sync:https://studio.example.com",
  ]);
  assert.equal(world.state().selectedProfileId, "office");

  await controller.removeHub("office");
  assert.deepEqual(world.calls, [
    "clear-session:tailnet",
    "clear-account:tailnet",
    "persist:office",
    "verify-stored:office",
    "sync:https://studio.example.com",
    "clear-session:office",
    "clear-account:office",
    "persist:",
    "verify-stored:",
    "sync:",
    "select:local",
    "announce:local",
  ]);
  assert.equal(world.state().selectedProfileId, null);
});

test("removing a hub never relaunches, even when the mirror sync wants one", async () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
      { id: "tailnet", name: "Tailnet", hubUrl: "http://studio.tail1234.ts.net:8000" },
    ],
    selectedProfileId: "office",
  });
  world.setSync(async (hubUrls) => {
    world.calls.push(`sync:${hubUrls.join("|")}`);
    return { reloadRequired: true };
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  await controller.removeHub("office");

  assert.deepEqual(world.calls, [
    "clear-session:office",
    "clear-account:office",
    "persist:tailnet",
    "verify-stored:tailnet",
    "sync:http://studio.tail1234.ts.net:8000",
    "select:local",
    "announce:local",
  ]);
  assert.equal(world.calls.includes("relaunch"), false);
  assert.equal(world.state().selectedProfileId, null);
  assert.deepEqual(world.state().profiles, [
    { id: "tailnet", name: "Tailnet", hubUrl: "http://studio.tail1234.ts.net:8000" },
  ]);
});

test("a failing mirror sync still removes the hub and falls back to local", async () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
    ],
    selectedProfileId: "office",
  });
  world.setSync(async () => {
    throw new Error("origin mirror unavailable");
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  await controller.removeHub("office");

  assert.deepEqual(world.calls, [
    "clear-session:office",
    "clear-account:office",
    "persist:",
    "verify-stored:",
    "select:local",
    "announce:local",
  ]);
  assert.equal(world.state().selectedProfileId, null);
  assert.deepEqual(world.state().profiles, []);
});

test("removing an unknown hub is a no-op", async () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
    ],
    selectedProfileId: "office",
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  await controller.removeHub("missing");

  assert.deepEqual(world.calls, []);
  assert.equal(world.state().selectedProfileId, "office");
  assert.equal(world.state().profiles.length, 1);
});

test("an explicit local switch is announced without touching hub records", () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [{ id: "office", name: "Office", hubUrl: "https://studio.example.com" }],
    selectedProfileId: "office",
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  controller.useLocal();
  assert.deepEqual(world.calls, ["select:local", "announce:local"]);
  assert.equal(world.state().profiles.length, 1);
});

test("a non-loopback plain HTTP hub requires explicit confirmation before verification", async () => {
  const panel = loadPanel();
  const world = controllerHarness({ profiles: [], selectedProfileId: null });
  const confirmations: string[] = [];
  world.setConfirm(async (hubUrl) => {
    confirmations.push(hubUrl);
    return false;
  });
  const controller = panel.createConnectionProfilesController(
    { profiles: [], selectedProfileId: null },
    world.deps,
  );

  assert.equal(
    await controller.addHub({
      name: "Tailnet",
      hubUrl: "http://studio.tail1234.ts.net:8000",
    }),
    false,
  );
  assert.deepEqual(confirmations, ["http://studio.tail1234.ts.net:8000"]);
  assert.deepEqual(world.calls, []);
  assert.deepEqual(world.state(), { profiles: [], selectedProfileId: null });
});

test("a confirmed plain HTTP hub proceeds, while HTTPS and loopback HTTP never prompt", async () => {
  const panel = loadPanel();
  const confirmed: string[] = [];
  const world = controllerHarness({ profiles: [], selectedProfileId: null });
  world.setConfirm(async (hubUrl) => {
    confirmed.push(hubUrl);
    return true;
  });
  const controller = panel.createConnectionProfilesController(
    { profiles: [], selectedProfileId: null },
    world.deps,
  );

  assert.equal(
    await controller.addHub({
      name: "Tailnet",
      hubUrl: "http://studio.tail1234.ts.net:8000",
    }),
    true,
  );
  assert.deepEqual(confirmed, ["http://studio.tail1234.ts.net:8000"]);

  confirmed.length = 0;
  assert.equal(
    await controller.addHub({
      name: "Secure",
      hubUrl: "https://secure.example.com",
    }),
    true,
  );
  assert.equal(
    await controller.addHub({
      name: "Loopback",
      hubUrl: "http://127.0.0.1:8888",
    }),
    true,
  );
  assert.deepEqual(confirmed, []);
});

test("selecting a stored plain HTTP hub also requires confirmation", async () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
      { id: "tailnet", name: "Tailnet", hubUrl: "http://studio.tail1234.ts.net:8000" },
    ],
    selectedProfileId: "office",
  });
  world.setConfirm(async () => false);
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);

  assert.equal(await controller.selectHub("tailnet"), false);
  assert.deepEqual(world.calls, []);
  assert.equal(world.state().selectedProfileId, "office");
});

test("an insecure hub draft and stored hub both warn visibly", () => {
  const panel = loadPanel();
  const html = renderToStaticMarkup(
    createElement(panel.ConnectionProfilesPanelView as never, {
      state: {
        profiles: [
          { id: "tailnet", name: "Tailnet", hubUrl: "http://studio.tail1234.ts.net:8000" },
        ],
        selectedProfileId: "tailnet",
      },
      activeTarget: { kind: "remote", profileId: "tailnet", baseUrl: "http://studio.tail1234.ts.net:8000" },
      busy: false,
      error: null,
      addName: "New",
      addUrl: "http://other.tail1234.ts.net:8000",
      editingProfileId: null,
      renameDraft: "",
      onAddNameChange: () => undefined,
      onAddUrlChange: () => undefined,
      onAdd: () => undefined,
      onSelect: () => undefined,
      onUseLocal: () => undefined,
      onStartRename: () => undefined,
      onRenameDraftChange: () => undefined,
      onCommitRename: () => undefined,
      onCancelRename: () => undefined,
      onRemove: () => undefined,
    }),
  );
  assert.match(html, /Plain HTTP · trusted transport required/);
  assert.match(html, /trusted private transport/);
});

test("the active target summary names the hub or the local default without credentials", () => {
  const panel = loadPanel();
  assert.deepEqual(
    panel.connectionTargetSummary({ profiles: [], selectedProfileId: null }),
    { label: "This computer", detail: "Local mode" },
  );
  assert.deepEqual(
    panel.connectionTargetSummary({
      profiles: [
        { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
      ],
      selectedProfileId: "office",
    }),
    { label: "Office", detail: "https://studio.example.com" },
  );
});

test("the real panel renders the active hub, add form, and no password field", () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [
      { id: "office", name: "Office", hubUrl: "https://studio.example.com" },
      { id: "tailnet", name: "Tailnet", hubUrl: "http://studio.tail1234.ts.net:8000" },
    ],
    selectedProfileId: "office",
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);
  const html = renderToStaticMarkup(
    createElement(panel.ConnectionProfilesPanel as never, { controller }),
  );
  assert.match(html, /Active target/);
  assert.match(html, /Office/);
  assert.match(html, /https:\/\/studio\.example\.com/);
  assert.match(html, /Tailnet/);
  assert.match(html, /Add hub/);
  assert.match(html, /Hub name/);
  assert.match(html, /Hub URL/);
  assert.match(html, /Use local mode/);
  assert.doesNotMatch(html, /type="password"/i);
  assert.doesNotMatch(html, /password/i);
});

test("the panel defaults to this computer when no hub is selected", () => {
  const panel = loadPanel();
  const world = controllerHarness({
    profiles: [{ id: "office", name: "Office", hubUrl: "https://studio.example.com" }],
    selectedProfileId: null,
  });
  const controller = panel.createConnectionProfilesController(world.state(), world.deps);
  const html = renderToStaticMarkup(
    createElement(panel.ConnectionProfilesPanel as never, { controller }),
  );
  assert.match(html, /This computer/);
  assert.doesNotMatch(html, /Use local mode/);
});

// ---------------------------------------------------------------------------
// Startup screen recovery actions
// ---------------------------------------------------------------------------

type Recovery = {
  retry: () => void | Promise<void>;
  signIn: () => void | Promise<void>;
  useLocal: () => void | Promise<void>;
  profileName: string;
  hubUrl: string;
};

const STARTUP_URL = new URL(
  "../src/components/tauri/startup-screen.tsx",
  import.meta.url,
);

function loadStartupScreen() {
  const buttons: Array<Record<string, unknown>> = [];
  const passthrough = (props: { children?: unknown }) =>
    createElement("div", null, props.children as never);
  const module = loadWithStubs<{
    StartupScreen: (props: Record<string, unknown>) => unknown;
  }>(STARTUP_URL, {
    react: React,
    "react/jsx-runtime": jsxRuntime,
    "@/components/tauri/diagnostics-copy-actions": {
      DiagnosticsCopyActions: passthrough,
    },
    "@/components/tauri/install-location": { default: () => null },
    "@/components/tauri/log-details": { LogDetails: () => null },
    "@/components/tauri/startup-messages": {
      installProgressMessage: () => ({ title: "install", subtitle: "" }),
      startupWaitingMessage: () => "waiting",
      STATUS_MESSAGE_ROTATION_MS: 1000,
    },
    "@/components/ui/button": {
      Button: (props: Record<string, unknown>) => {
        buttons.push(props);
        return createElement("button", null, props.children as never);
      },
    },
    "@/components/ui/checkbox": { Checkbox: () => null },
    "@/components/ui/label": { Label: passthrough },
    "@/components/ui/spinner": { Spinner: () => null },
    "@/i18n": { useT: () => (key: string) => key },
    "@/lib/document-flag": { useDocumentFlag: () => undefined },
    "@/lib/windows-long-paths": {
      enableWindowsLongPaths: async () => "enabled",
      windowsLongPathsNeedPrompt: async () => false,
    },
    "motion/react": {
      AnimatePresence: passthrough,
      motion: { div: passthrough },
    },
    "@/lib/surface-registry": {
      MODAL_SURFACE: Symbol("modal"),
      useSurfaceRef: () => null,
    },
  });
  return { module, buttons };
}

function startupProps(recovery: Recovery | null): Record<string, unknown> {
  return {
    status: "error",
    logs: [],
    error: "hub unavailable",
    diskFull: false,
    currentStepIndex: 0,
    progressDetail: null,
    startupMessage: { title: "initial" },
    elevationPackages: [],
    onInstall: () => undefined,
    onRetry: () => undefined,
    onRetryInstall: () => undefined,
    onApproveElevation: () => undefined,
    onStartServer: () => undefined,
    onCopyDiagnostics: async () => ({ copied: true }),
    remoteRecovery: recovery,
  };
}

test("a failed cold-start hub renders retry, sign-in, and explicit local recovery", () => {
  const { module, buttons } = loadStartupScreen();
  const calls: string[] = [];
  const recovery: Recovery = {
    retry: () => {
      calls.push("retry");
    },
    signIn: () => {
      calls.push("signIn");
    },
    useLocal: () => {
      calls.push("useLocal");
    },
    profileName: "Office hub",
    hubUrl: "https://studio.example.com",
  };

  const html = renderToStaticMarkup(
    createElement(module.StartupScreen as never, startupProps(recovery)),
  );

  assert.match(html, /Office hub/);
  assert.match(html, /studio\.example\.com/);
  assert.match(html, /Retry connection/);
  assert.match(html, /Sign in/);
  assert.match(html, /Use this computer/);

  const byLabel = new Map(
    buttons.map((props) => [String(props.children), props] as const),
  );
  (byLabel.get("Retry connection")?.onClick as () => void)();
  (byLabel.get("Sign in")?.onClick as () => void)();
  (byLabel.get("Use this computer")?.onClick as () => void)();
  assert.deepEqual(calls, ["retry", "signIn", "useLocal"]);
});

test("a local startup failure keeps the ordinary single retry action", () => {
  const { module, buttons } = loadStartupScreen();
  const html = renderToStaticMarkup(
    createElement(module.StartupScreen as never, startupProps(null)),
  );
  assert.match(html, /hub unavailable/);
  assert.doesNotMatch(html, /Use this computer/);
  assert.doesNotMatch(html, /Sign in/);
  assert.equal(buttons.length, 1);
});

// ---------------------------------------------------------------------------
// Task 4 switch-race handoffs
// ---------------------------------------------------------------------------

type Effect = () => void | (() => void);
type EffectRecord = {
  dependencies: readonly unknown[];
  cleanup: (() => void) | null;
};

function reactRuntime() {
  const states: unknown[] = [];
  const effects = new Map<number, EffectRecord>();
  let cursor = 0;
  let dirty = false;
  const queued: Array<{
    index: number;
    effect: Effect;
    dependencies: readonly unknown[];
  }> = [];

  function slot<T>(initial: T): [number, T] {
    const index = cursor++;
    if (!(index in states)) states[index] = initial;
    return [index, states[index] as T];
  }

  const react = {
    useState<T>(initial: T | (() => T)) {
      const initialValue =
        typeof initial === "function" ? (initial as () => T)() : initial;
      const [index, value] = slot(initialValue);
      const setValue = (next: T | ((current: T) => T)) => {
        const previous = states[index] as T;
        const value =
          typeof next === "function"
            ? (next as (current: T) => T)(previous)
            : next;
        if (Object.is(previous, value)) return;
        states[index] = value;
        dirty = true;
      };
      return [value, setValue] as const;
    },
    useRef<T>(initial: T) {
      return slot({ current: initial })[1];
    },
    useCallback<T>(callback: T): T {
      slot(null);
      return callback;
    },
    useSyncExternalStore<T>(
      _subscribe: (listener: () => void) => () => void,
      getSnapshot: () => T,
    ): T {
      slot(null);
      return getSnapshot();
    },
    useEffect(effect: Effect, dependencies: readonly unknown[] = []) {
      const index = cursor++;
      const previous = effects.get(index);
      const changed =
        !previous ||
        previous.dependencies.length !== dependencies.length ||
        dependencies.some(
          (dependency, position) =>
            !Object.is(dependency, previous.dependencies[position]),
        );
      if (changed) queued.push({ index, effect, dependencies });
    },
  };

  function flushEffects(): void {
    for (const { index, effect, dependencies } of queued.splice(0)) {
      effects.get(index)?.cleanup?.();
      const cleanup = effect();
      effects.set(index, {
        dependencies,
        cleanup: typeof cleanup === "function" ? cleanup : null,
      });
    }
  }

  async function settle<T>(body: () => T): Promise<T> {
    let result: T | undefined;
    let stable = 0;
    for (let pass = 0; pass < 40 && stable < 4; pass += 1) {
      cursor = 0;
      dirty = false;
      result = body();
      flushEffects();
      for (let microtask = 0; microtask < 8; microtask += 1) {
        await Promise.resolve();
      }
      stable = dirty ? 0 : stable + 1;
    }
    assert.ok(stable >= 4, "hook did not settle");
    return result as T;
  }

  function unmount(): void {
    for (const effect of effects.values()) effect.cleanup?.();
    effects.clear();
  }

  return { react, settle, unmount };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

const previousWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
after(() => {
  if (previousWindow) Object.defineProperty(globalThis, "window", previousWindow);
  else Reflect.deleteProperty(globalThis, "window");
});

type WindowListener = (event: Event) => void;

function installWindow(): (profileId: string | null) => void {
  const listeners = new Map<string, Set<WindowListener>>();
  const window = {
    addEventListener: (type: string, listener: WindowListener) => {
      const set = listeners.get(type) ?? new Set<WindowListener>();
      set.add(listener);
      listeners.set(type, set);
    },
    removeEventListener: (type: string, listener: WindowListener) => {
      listeners.get(type)?.delete(listener);
    },
    dispatchEvent: (event: Event) => {
      for (const listener of listeners.get(event.type) ?? []) listener(event);
      return true;
    },
    location: { protocol: "http:" },
  };
  Object.defineProperty(globalThis, "window", {
    configurable: true,
    value: window,
  });
  return (profileId: string | null) => {
    window.dispatchEvent(
      new CustomEvent("unsloth:connection-profile-selected", {
        detail: { profileId },
      }),
    );
  };
}

const LOCAL_LIFECYCLE_COMMANDS = [
  "desktop_preflight",
  "start_server",
  "start_managed_server",
  "start_install",
  "start_managed_repair",
  "stop_server",
];

const REMOTE_STATE: ProfileState = {
  profiles: [
    { id: "office", name: "Office", hubUrl: "https://studio.example.com/base" },
    { id: "tailnet", name: "Tailnet", hubUrl: "http://studio.tail1234.ts.net:8000" },
  ],
  selectedProfileId: "office",
};

type HookResult = {
  status: string;
  error: string | null;
  remoteRecovery: { retry: () => Promise<void> } | null;
};

function backendHarness(
  t: TestContext,
  options: {
    profileState: ProfileState;
    verify?: () => Promise<unknown>;
    verifyNative?: (hubUrl: string) => Promise<unknown>;
    synchronize?: () => Promise<{ reloadRequired: boolean }>;
    preflight?: () => unknown;
    waitForManagedServerPort?: () => Promise<unknown>;
    startManagedServer?: () => Promise<unknown>;
    createPortWakeSignal?: () => { wait: () => Promise<unknown>; notify: () => void };
  },
) {
  const runtime = reactRuntime();
  t.after(() => runtime.unmount());
  const fireSelection = installWindow();
  t.after(() => {
    if (previousWindow) Object.defineProperty(globalThis, "window", previousWindow);
    else Reflect.deleteProperty(globalThis, "window");
  });
  const storedState: ProfileState = {
    profiles: options.profileState.profiles.map((profile) => ({ ...profile })),
    selectedProfileId: options.profileState.selectedProfileId,
  };
  const commands: string[] = [];
  const invocations: Array<{ command: string; args: unknown }> = [];
  const nativeVerifyCalls: string[] = [];
  const remoteTargets: Array<{ profileId: string; baseUrl: string }> = [];
  const localTargets: number[] = [];
  const syncPayloads: string[][] = [];
  const selected: Array<string | null> = [];
  const accountSwitches: Array<{ profileId: string | null; username: string }> = [];
  let relaunches = 0;
  let targetGeneration = 1;
  let target: ApiTarget = { kind: "local", port: 0 };
  const backendEvents = new Map<
    string,
    Set<(event: { payload: unknown }) => void>
  >();
  const hook = loadWithStubs<{ useTauriBackend: () => HookResult }>(
    new URL("../src/hooks/use-tauri-backend.ts", import.meta.url),
    {
      react: runtime.react,
      "@/lib/api-base": {
        isTauri: true,
        setApiBase: (port: number) => {
          localTargets.push(port);
          target = { kind: "local", port };
          targetGeneration += 1;
        },
        getApiTarget: () => target,
        getApiTargetGeneration: () => targetGeneration,
      },
      "@/lib/api-target": {
        setRemoteApiBase: (profileId: string, baseUrl: string) => {
          remoteTargets.push({ profileId, baseUrl });
          target = { kind: "remote", profileId, baseUrl };
          targetGeneration += 1;
        },
      },
      "@/lib/toast": { toast: { error: () => undefined } },
      "@/hooks/use-hardware-info": { invalidateHardwareInfo: () => undefined },
      "@/hooks/backend-preflight-message": {
        MANAGED_ENVIRONMENT_BUSY: "busy",
        MANAGED_ENVIRONMENT_UPDATING: "updating",
        preflightStaleMessage: () => "stale",
        runtimeRepairFailureMessage: () => "repair failed",
        runtimeRepairRecurrenceMessage: () => "repair recurred",
        isLlamaRuntimeReason: () => false,
      },
      "@/hooks/runtime-repair-history": {
        recordRuntimeRepair: () => undefined,
        wasRuntimeRepairedRecently: () => false,
      },
      "@/lib/tauri-diagnostics": {
        copySupportDiagnostics: async () => ({ copied: true }),
      },
      "@/features/auth": {
        clearTauriAuthFailure: () => undefined,
        getTauriAuthFailure: () => null,
        CONNECTION_PROFILE_SELECTED_EVENT: "unsloth:connection-profile-selected",
        loadConnectionProfiles: () => storedState,
        readProfileSession: () => ({ accessToken: null }),
        sessionAccount: () => null,
        selectConnectionProfile: (profileId: string | null) => {
          selected.push(profileId);
          storedState.selectedProfileId = profileId;
        },
        verifyStudioHub:
          options.verify ??
          (async () => ({ service: "Unsloth UI Backend", studioRootId: "root" })),
      },
      "@/lib/account-transition": {
        switchBrowserAccountProfile: async (
          profileId: string | null,
          username: string,
        ) => {
          accountSwitches.push({ profileId, username });
          return false;
        },
      },
      "@/components/tauri/closing-signal": {
        APP_CLOSING_CANCELLED_EVENT: "closing-cancelled",
        APP_CLOSING_EVENT: "closing",
        clearAppClosing: () => undefined,
        isAppClosing: () => false,
        markAppClosing: () => undefined,
        subscribeAppClosing: () => () => undefined,
      },
      "@/components/tauri/startup-messages": {
        INITIAL_STARTUP_MESSAGE: { title: "initial" },
        SERVER_STARTUP_MESSAGE: { title: "server" },
        UPDATE_STARTUP_MESSAGE: { title: "update" },
        startupMessageFromLog: (current: unknown) => current,
      },
      "./server-stop-intent": {
        clearServerStopIntent: () => undefined,
        hasServerStopIntent: () => false,
        markServerStopIntent: () => undefined,
      },
      "./managed-server-port": {
        createPortWakeSignal:
          options.createPortWakeSignal ??
          (() => ({ wait: async () => null, notify: () => undefined })),
        waitForManagedServerPort:
          options.waitForManagedServerPort ?? (async () => ({ status: "aborted" })),
      },
      "@tauri-apps/api/core": {
        invoke: async (command: string, args?: unknown) => {
          commands.push(command);
          invocations.push({ command, args });
          if (command === "sync_remote_profiles") {
            syncPayloads.push(
              (args as { hubUrls?: string[] } | undefined)?.hubUrls ?? [],
            );
            return (
              options.synchronize?.() ?? Promise.resolve({ reloadRequired: false })
            );
          }
          if (command === "desktop_preflight") {
            return (
              options.preflight?.() ?? {
                disposition: "not_installed",
                reason: null,
                port: null,
                can_auto_repair: false,
                managed_bin: null,
              }
            );
          }
          if (command === "verify_remote_hub") {
            nativeVerifyCalls.push(
              (args as { baseUrl?: string } | undefined)?.baseUrl ?? "",
            );
            return (
              options.verifyNative?.(
                (args as { baseUrl?: string } | undefined)?.baseUrl ?? "",
              ) ?? { service: "Unsloth UI Backend", studioRootId: "root" }
            );
          }
          if (command === "start_managed_server") {
            return options.startManagedServer?.() ?? null;
          }
          return null;
        },
      },
      "@tauri-apps/api/event": {
        listen: async (
          name: string,
          callback: (event: { payload: unknown }) => void,
        ) => {
          const listeners =
            backendEvents.get(name) ??
            new Set<(event: { payload: unknown }) => void>();
          listeners.add(callback);
          backendEvents.set(name, listeners);
          return () => {
            listeners.delete(callback);
          };
        },
      },
      "@tauri-apps/plugin-process": {
        relaunch: async () => {
          relaunches += 1;
        },
      },
    },
  );

  return {
    commands,
    invocations,
    remoteTargets,
    localTargets,
    syncPayloads,
    nativeVerifyCalls,
    selected,
    accountSwitches,
    settle: () => runtime.settle(() => hook.useTauriBackend()),
    fireSelection,
    mutateLocalTarget: (port: number) => {
      localTargets.push(port);
      target = { kind: "local", port };
      targetGeneration += 1;
    },
    emit: (name: string, payload?: unknown) => {
      for (const listener of backendEvents.get(name) ?? []) {
        listener({ payload });
      }
    },
    get relaunches() {
      return relaunches;
    },
  };
}

test("hydration verifies stored hubs natively and synchronizes every verified origin", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  await run.settle();
  assert.deepEqual(run.nativeVerifyCalls, [
    "https://studio.example.com/base",
    "http://studio.tail1234.ts.net:8000",
  ]);
  assert.deepEqual(run.syncPayloads, [
    ["https://studio.example.com/base", "http://studio.tail1234.ts.net:8000"],
  ]);

  const local = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
  });
  await local.settle();
  assert.deepEqual(local.syncPayloads, [
    ["https://studio.example.com/base", "http://studio.tail1234.ts.net:8000"],
  ]);
});

test("an unverified stored hub is excluded from hydration synchronization", async (t) => {
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    verifyNative: async (hubUrl) => {
      if (hubUrl.includes("tail1234")) throw new Error("hub offline");
      return { service: "Unsloth UI Backend", studioRootId: "root" };
    },
  });
  await run.settle();

  assert.deepEqual(run.syncPayloads, [["https://studio.example.com/base"]]);
});

test("retry recovers a failed hydration mirror sync before reconnecting", async (t) => {
  let syncCalls = 0;
  const run = backendHarness(t, {
    profileState: REMOTE_STATE,
    synchronize: async () => {
      syncCalls += 1;
      if (syncCalls === 1) throw new Error("origin mirror unavailable");
      return { reloadRequired: false };
    },
  });
  let result = await run.settle();
  assert.notEqual(result.status, "running");
  assert.match(result.error ?? "", /origin mirror unavailable/);
  assert.ok(result.remoteRecovery);

  await result.remoteRecovery!.retry();
  result = await run.settle();

  assert.equal(syncCalls, 2, "Retry did not rerun the mirror sync");
  assert.equal(result.status, "running");
  assert.deepEqual(run.remoteTargets, [
    { profileId: "office", baseUrl: "https://studio.example.com/base" },
  ]);
});

test("a black-holed hub verification times out and surfaces an error", async () => {
  const { verifyStudioHub } = loadWithStubs<{
    verifyStudioHub: (baseUrl: string, timeoutMs?: number) => Promise<unknown>;
  }>(new URL("../src/features/auth/remote-hub.ts", import.meta.url), {
    "@/lib/api-target": { ...apiTargetModule, normalizeHubUrl },
  });
  const originalFetch = globalThis.fetch;
  globalThis.fetch = ((_url: unknown, init?: RequestInit) =>
    new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => {
        reject(init.signal?.reason ?? new Error("aborted"));
      });
    })) as typeof fetch;
  try {
    await assert.rejects(
      verifyStudioHub("https://studio.example.com", 10),
      /did not respond in time/,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("native code verifies hub health before CSP and registers the command", () => {
  const rust = readFileSync(
    new URL("../../src-tauri/src/remote_profiles.rs", import.meta.url),
    "utf8",
  );
  const main = readFileSync(
    new URL("../../src-tauri/src/main.rs", import.meta.url),
    "utf8",
  );
  assert.match(rust, /#\[tauri::command\]\s*pub async fn verify_remote_hub/);
  assert.match(rust, /reqwest::Client::builder\(\)/);
  assert.match(rust, /\.redirect\(reqwest::redirect::Policy::none\(\)\)/);
  assert.match(rust, /\/api\/health/);
  assert.match(rust, /Unsloth UI Backend/);
  assert.match(main, /remote_profiles::verify_remote_hub/);
});

test("selecting a hub from Settings activates it in-process without local lifecycle calls", async (t) => {
  const run = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
  });
  let result = await run.settle();
  assert.equal(result.status, "not-installed");
  const lifecycleBeforeSelection = run.commands.length;

  run.fireSelection("office");
  result = await run.settle();

  assert.equal(result.status, "running");
  assert.deepEqual(run.remoteTargets, [
    { profileId: "office", baseUrl: "https://studio.example.com/base" },
  ]);
  assert.equal(
    run.commands
      .slice(lifecycleBeforeSelection)
      .some((command) => LOCAL_LIFECYCLE_COMMANDS.includes(command)),
    false,
  );
});

test("switching to another hub retires account-scoped state even for identical owner names", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  let result = await run.settle();
  assert.equal(result.status, "running");

  run.fireSelection("tailnet");
  result = await run.settle();

  // Startup reconciles the persisted hub first; the announced switch follows it.
  assert.deepEqual(run.accountSwitches, [
    { profileId: "office", username: "unsloth" },
    { profileId: "tailnet", username: "unsloth" },
  ]);
  assert.equal(result.status, "running");
  assert.deepEqual(run.remoteTargets.at(-1), {
    profileId: "tailnet",
    baseUrl: "http://studio.tail1234.ts.net:8000",
  });
});

test("an explicit local selection retires account-scoped state before preflight", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  let result = await run.settle();
  assert.equal(result.status, "running");

  run.fireSelection(null);
  result = await run.settle();

  // Startup reconciles the persisted hub first; the local selection follows it.
  assert.deepEqual(run.accountSwitches, [
    { profileId: "office", username: "unsloth" },
    { profileId: null, username: "unsloth" },
  ]);
  assert.deepEqual(run.selected, [null]);
  assert.equal(result.status, "not-installed");
  assert.equal(
    run.commands.filter((command) => command === "desktop_preflight").length,
    1,
  );
});

test("an explicit local selection after a remote hub performs one ordinary preflight", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  let result = await run.settle();
  assert.equal(result.status, "running");

  run.fireSelection(null);
  result = await run.settle();

  assert.equal(result.status, "not-installed");
  assert.deepEqual(run.selected, [null]);
  assert.equal(
    run.commands.filter((command) => command === "desktop_preflight").length,
    1,
  );
  assert.equal(run.commands.includes("stop_server"), false);
});

test("an in-flight managed-server start cannot publish local state after remote activation", async (t) => {
  const startCommand = deferred<unknown>();
  const port = deferred<unknown>();
  const run = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
    preflight: () => ({
      disposition: "managed_ready",
      reason: null,
      port: null,
      can_auto_repair: false,
      managed_bin: null,
    }),
    startManagedServer: () => startCommand.promise,
    waitForManagedServerPort: () => port.promise,
  });
  let result = await run.settle();
  assert.equal(result.status, "starting");
  assert.equal(run.commands.includes("start_managed_server"), true);

  run.fireSelection("office");
  result = await run.settle();
  assert.equal(result.status, "running");
  const publishedBefore = run.localTargets.length;

  startCommand.resolve(null);
  await run.settle();
  port.resolve({ status: "ready", port: 8888 });
  result = await run.settle();

  assert.equal(result.status, "running");
  assert.equal(
    run.localTargets.length,
    publishedBefore,
    "the managed-server start republished a local target after remote activation",
  );
  assert.equal(run.localTargets.includes(8888), false);
});

test("a suppressed stale preflight restarts when local mode returns instead of staying at checking", async (t) => {
  const stale = deferred<unknown>();
  let preflightCalls = 0;
  const run = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
    preflight: () => {
      preflightCalls += 1;
      return preflightCalls === 1
        ? stale.promise
        : {
            disposition: "attached_ready",
            reason: null,
            port: 8888,
            can_auto_repair: false,
            managed_bin: null,
          };
    },
  });
  let result = await run.settle();
  assert.equal(result.status, "checking");
  assert.equal(preflightCalls, 1);

  run.fireSelection("office");
  await run.settle();
  run.fireSelection(null);
  result = await run.settle();
  assert.equal(result.status, "checking");

  stale.resolve({
    disposition: "attached_ready",
    reason: null,
    port: 8888,
    can_auto_repair: false,
    managed_bin: null,
  });
  result = await run.settle();

  assert.equal(preflightCalls, 2, "the suppressed preflight never restarted");
  assert.equal(result.status, "running");
  assert.equal(run.localTargets.at(-1), 8888);
});

test("a benign local target mutation does not discard a valid in-flight preflight", async (t) => {
  const preflight = deferred<unknown>();
  const run = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
    preflight: () => preflight.promise,
  });
  let result = await run.settle();
  assert.equal(result.status, "checking");
  assert.equal(
    run.commands.filter((command) => command === "desktop_preflight").length,
    1,
  );

  run.mutateLocalTarget(9999);
  preflight.resolve({
    disposition: "attached_ready",
    reason: null,
    port: 8888,
    can_auto_repair: false,
    managed_bin: null,
  });
  result = await run.settle();

  assert.equal(
    run.commands.filter((command) => command === "desktop_preflight").length,
    1,
    "the valid local probe was silently lost",
  );
  assert.equal(result.status, "running");
  assert.equal(run.localTargets.at(-1), 8888);
});

test("local to remote to local settles a managed start and server-port wake without stranding", async (t) => {
  const starts: Array<{ promise: Promise<unknown>; resolve: (value: unknown) => void }> = [];
  let notified = false;
  let waiters: Array<() => void> = [];
  const wake = {
    wait: () =>
      new Promise<unknown>((resolve) => {
        if (notified) {
          notified = false;
          resolve(null);
          return;
        }
        waiters.push(() => resolve(null));
      }),
    notify: () => {
      if (waiters.length === 0) {
        notified = true;
        return;
      }
      const pending = waiters;
      waiters = [];
      for (const resolve of pending) resolve();
    },
  };
  const run = backendHarness(t, {
    profileState: { profiles: REMOTE_STATE.profiles, selectedProfileId: null },
    preflight: () => ({
      disposition: "managed_ready",
      reason: null,
      port: null,
      can_auto_repair: false,
      managed_bin: null,
    }),
    startManagedServer: () => {
      const deferredStart = deferred<unknown>();
      starts.push(deferredStart);
      return deferredStart.promise;
    },
    createPortWakeSignal: () => wake,
    waitForManagedServerPort: (async (
      getPort: () => number | null,
      isStarting: () => boolean,
      wait: () => Promise<unknown>,
    ) => {
      if (getPort()) return { status: "ready", port: getPort() };
      await Promise.race([
        wait(),
        new Promise((resolve) => setTimeout(resolve, 5)),
      ]);
      if (!isStarting()) return { status: "aborted" };
      const port = getPort();
      return port ? { status: "ready", port } : { status: "aborted" };
    }) as unknown as () => Promise<unknown>,
  });
  let result = await run.settle();
  assert.equal(result.status, "starting");
  assert.equal(starts.length, 1);

  run.fireSelection("office");
  result = await run.settle();
  assert.equal(result.status, "running");
  run.emit("server-port", 8888);
  await run.settle();
  assert.equal(run.localTargets.includes(8888), false);

  run.fireSelection(null);
  await run.settle();
  starts[0]?.resolve(null);
  await run.settle();
  assert.equal(starts.length, 2, "the discarded start was never restarted locally");
  run.emit("server-port", 8888);
  starts[1]?.resolve(null);
  result = await run.settle();

  assert.equal(result.status, "running");
  assert.equal(run.localTargets.at(-1), 8888);
});

test("local crash, timeout, install, and repair events cannot overwrite a remote session", async (t) => {
  const run = backendHarness(t, { profileState: REMOTE_STATE });
  let result = await run.settle();
  assert.equal(result.status, "running");

  run.emit("server-crashed");
  run.emit("server-start-timeout", "The backend did not start in time");
  run.emit("install-failed", { message: "install failed", diskFull: false });
  run.emit("repair-failed", "repair failed");
  result = await run.settle();

  assert.equal(result.status, "running");
  assert.equal(result.error, null);
});

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

test("the Remote and LAN settings tab renders the connection profiles panel", () => {
  const tab = readFileSync(
    new URL("../src/features/settings/tabs/remote-lan-tab.tsx", import.meta.url),
    "utf8",
  );
  assert.match(tab, /ConnectionProfilesPanel/);
  assert.match(tab, /<ConnectionProfilesPanel\s*\/>/);
});

test("the provider passes remote recovery into the real startup screen", () => {
  const provider = readFileSync(
    new URL("../src/app/provider.tsx", import.meta.url),
    "utf8",
  );
  assert.match(provider, /remoteRecovery/);
  assert.match(
    provider,
    /<StartupScreen[\s\S]{0,900}?remoteRecovery=\{remoteRecovery\}/,
  );
});

test("the settings panel and the backend share one profile-selection event name", () => {
  const panel = readFileSync(PANEL_URL, "utf8");
  const hook = readFileSync(
    new URL("../src/hooks/use-tauri-backend.ts", import.meta.url),
    "utf8",
  );
  const shared = readFileSync(
    new URL("../src/features/auth/connection-profiles.ts", import.meta.url),
    "utf8",
  );
  assert.match(shared, /"unsloth:connection-profile-selected"/);
  assert.match(panel, /CONNECTION_PROFILE_SELECTED_EVENT/);
  assert.match(hook, /CONNECTION_PROFILE_SELECTED_EVENT/);
});
