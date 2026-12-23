// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { atDefaultUiScale, readSrc } from "./helpers/kit.ts";

const APP_SIDEBAR = atDefaultUiScale(readSrc("components/app-sidebar.tsx"));

// The chat spinner is anchored at right-N off the row edge, so measure from that edge.
const TAILWIND_UNIT = 4;

function inset(classes: string, prefix: string): number {
  const m = new RegExp(`(?:^| )${prefix}-([0-9.]+)(?: |$)`).exec(classes);
  return m ? Number(m[1]) * TAILWIND_UNIT : 0;
}

function grab(source: string, pattern: RegExp, what: string): string {
  const m = pattern.exec(source);
  assert.ok(m, `could not find ${what} in app-sidebar.tsx`);
  return m[1];
}

test("nav and Recents spinners land on one trailing column", async () => {

  const navRow = grab(
    APP_SIDEBAR,
    /className="(sidebar-nav-btn h-\[33px\] rounded-full[^"]*)"/,
    "NavItem row",
  );
  const navSpinner = grab(
    APP_SIDEBAR,
    /<Spinner className="(ml-auto[^"]*group-data-\[collapsible=icon\]:hidden)"/,
    "NavItem spinner",
  );
  const chatSpinnerAnchor = grab(
    APP_SIDEBAR,
    /className=\{cn\(\s*"(pointer-events-none absolute right-[0-9.]+[^"]*)"[\s\S]{0,1200}?data-testid="chat-row-spinner"/,
    "Recents chat spinner anchor",
  );

  const nav = inset(navRow, "pr") + inset(navSpinner, "mr");
  const chat = inset(chatSpinnerAnchor, "right");

  assert.equal(
    nav,
    chat,
    `nav spinner sits ${nav}px in, chat spinner ${chat}px`,
  );
  assert.equal(nav, 16);

  assert.ok(
    !/data-testid="chat-row-spinner"[\s\S]{0,400}?className="ml-auto/.test(APP_SIDEBAR),
    "the chat spinner is back in the flow, where the row's padding-right moves it",
  );
});

// The kebab overlays the row's right edge, so a spinner row must pad past it; the spinner, approval
// dot and unread dot share one slot, and a dot off that centre reads as misaligned.
test("the Recents spinner, the approval mark and the unread dot share one centre", () => {
  const centre = (anchor: string, box: string) => inset(anchor, "right") + inset(box, "size") / 2;
  const spinnerAnchor = grab(
    APP_SIDEBAR,
    /className=\{cn\(\s*"(pointer-events-none absolute right-[0-9.]+[^"]*)"[\s\S]{0,1200}?data-testid="chat-row-spinner"/,
    "Recents chat spinner anchor",
  );
  const spinner = grab(
    APP_SIDEBAR,
    /data-testid="chat-row-spinner"[\s\S]{0,400}?className="([^"]*)"/,
    "Recents chat spinner",
  );
  const approvalBox = grab(
    APP_SIDEBAR,
    /<ApprovalMark testId="chat-row-approval" className="([^"]*)"/,
    "approval mark",
  );
  const unreadAnchor = grab(
    APP_SIDEBAR,
    /\{showUnreadDot \? \([\s\S]{0,200}?className=\{cn\(\s*"([^"]*)"/,
    "unread dot anchor",
  );

  const spinnerCentre = centre(spinnerAnchor, spinner);
  assert.equal(spinnerCentre, 23);
  assert.equal(centre(spinnerAnchor, approvalBox), spinnerCentre);
  assert.equal(centre(unreadAnchor, unreadAnchor), spinnerCentre, "the unread dot left the spinner's column");
});

test("every trailing mark yields to the row actions on hover, an open menu and keyboard focus", () => {
  const marks: [string, RegExp][] = [
    ["spinner", /\{showWorkSpinner \? \([\s\S]{0,1600}?\{awaitingApproval \? \(/],
    ["paused queue mark", /\{showPausedMark \? \([\s\S]{0,1000}?PauseIcon/],
    ["unread dot", /\{showUnreadDot \? \([\s\S]{0,900}?aria-hidden/],
    ["fork mark", /\{showForkMark \? \([\s\S]{0,1600}?<GitBranchIcon/],
  ];
  for (const [name, pattern] of marks) {
    const block = pattern.exec(APP_SIDEBAR)?.[0] ?? "";
    assert.match(block, /\bmarkFade,/, `the ${name} does not fade`);
  }
  const [project, recent] = grab(APP_SIDEBAR, /const markFade =([^;]*);/, "mark fade").split(" : ");
  assert.match(project, /group-hover\/project-chat-item:opacity-0/);
  assert.match(recent, /group-hover\/recent-item:opacity-0/);
  for (const fade of [
    // The actions follow the mark in the row, so the mark looks at its later siblings.
    "[&:has(~.sidebar-row-action[data-state=open])]:opacity-0",
    "[&:has(~.sidebar-row-action:focus-visible)]:opacity-0",
  ]) {
    assert.ok(project.includes(fade) && recent.includes(fade), fade);
  }
});

test("a working Recents row clears the kebab on hover", async () => {
  const [source, css] = await Promise.all([
    atDefaultUiScale(readSrc("components/app-sidebar.tsx")),
    atDefaultUiScale(readSrc("index.css")),
  ]);

  const kebabInset =
    inset(grab(css, /\.sidebar-row-action \{\s*@apply ([^;]*);/, "row action"), "pr") +
    inset(grab(css, /\.sidebar-row-action-glyph \{\s*@apply ([^;]*);/, "action glyph"), "size");
  assert.equal(kebabInset, 27);

  const working = grab(
    source,
    /A spinner glyph cannot truncate[\s\S]{0,240}?showWorkSpinner \? "pr-([0-9.]+)"/,
    "the showWorkSpinner padding",
  );
  assert.ok(
    Number(working) * TAILWIND_UNIT >= kebabInset,
    `${Number(working) * TAILWIND_UNIT}px padding, needs ${kebabInset}px to clear the kebab`,
  );

  // focus-visible reveals the actions without hover, so rows reserve room there too.
  const focusPads = [...source.matchAll(/:has\(~\.sidebar-row-action:focus-visible\)\]:pr-([0-9.]+)/g)].map(
    (m) => Number(m[1]) * TAILWIND_UNIT,
  );
  assert.equal(focusPads.length, 2, `expected 2 focus paddings, got ${focusPads.length}`);
  for (const pad of focusPads) {
    assert.ok(pad >= kebabInset, `${pad}px focus padding, needs ${kebabInset}px`);
  }
});

// The later options button would steal pin clicks if their padding overlapped.
test("the pin and options buttons do not overlap", () => {
  const css = atDefaultUiScale(readSrc("index.css"));

  const px = (value: string) =>
    value.trim().endsWith("rem")
      ? Number.parseFloat(value) * 16
      : Number.parseFloat(value);
  // Escape every metacharacter, backslash included.
  const quote = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const decl = (selector: string, prop: string) => {
    const block = new RegExp(`${quote(selector)} \\{([^}]*)\\}`).exec(css);
    assert.ok(block, `could not find ${selector} in index.css`);
    const m = new RegExp(`(?:^|;|\\n)\\s*${quote(prop)}:\\s*([^;]+)`).exec(
      block[1],
    );
    assert.ok(m, `${selector} does not set ${prop}`);
    return px(m[1]);
  };

  const base = grab(css, /\.sidebar-row-action \{\s*@apply ([^;]*);/, "row action");
  const glyph = inset(
    grab(css, /\.sidebar-row-action-glyph \{\s*@apply ([^;]*);/, "action glyph"),
    "size",
  );

  const optionsWidth =
    decl(".sidebar-row-action.is-unpin-action + .sidebar-row-action", "padding-left") +
    glyph +
    inset(base, "pr");
  const pinRight = decl(".sidebar-row-action.is-unpin-action", "right");

  assert.ok(
    pinRight >= optionsWidth,
    `the pin starts ${pinRight}px in, ${optionsWidth - pinRight}px under the options button`,
  );
  assert.ok(pinRight - optionsWidth <= 4, `${pinRight - optionsWidth}px of dead space between them`);
});

// A pending capability must not look like a measured "cannot".
test("a pending row spins instead of blacking out", async () => {
  const { resolveNavRowState } = await import("../src/components/nav-row-state.ts");

  const pending = resolveNavRowState({
    disabled: true,
    tooltip: "Training needs an NVIDIA or AMD GPU.",
    pending: true,
  });
  assert.equal(pending.disabled, false, "the guessed gray-out still renders");
  assert.equal(pending.spinner, true, "nothing tells the user the check is still running");
  assert.equal(
    pending.tooltip,
    undefined,
    "a reason for a verdict nobody has reached yet is shown on hover",
  );
});

// Detection is a cold `import torch` and can take minutes, so say what it waits for.
test("a pending row says what it is waiting for", async () => {
  const { resolveNavRowState } = await import("../src/components/nav-row-state.ts");

  const pending = resolveNavRowState({
    disabled: true,
    tooltip: "Training needs an NVIDIA or AMD GPU.",
    pending: true,
    pendingTooltip: "Checking this machine for training support...",
  });
  assert.equal(pending.spinner, true);
  assert.equal(pending.disabled, false);
  assert.equal(pending.tooltip, "Checking this machine for training support...");
});

// Both renderers hid the tooltip for enabled rows, and a pending row is enabled.
test("a pending row is marked so both renderers can show its tooltip", async () => {
  const { resolveNavRowState } = await import("../src/components/nav-row-state.ts");

  assert.equal(
    resolveNavRowState({ pending: true, pendingTooltip: "Checking..." }).pending,
    true,
  );
  assert.equal(resolveNavRowState({ disabled: true, tooltip: "x" }).pending, false);
  assert.equal(resolveNavRowState({ spinner: true }).pending, false);
});

test("the expanded row and the flyout both show a pending tooltip", async () => {
  const [sidebar, appSidebar] = await Promise.all([
    atDefaultUiScale(readSrc("components/ui/sidebar.tsx")),
    atDefaultUiScale(readSrc("components/app-sidebar.tsx")),
  ]);

  assert.match(
    sidebar,
    /hidden=\{isMobile \|\| \(!isDisabled && !alwaysTooltip && state !== "collapsed"\)\}/,
    "SidebarMenuButton still hides every enabled row's tooltip while expanded",
  );
  assert.match(
    appSidebar,
    /alwaysTooltip=\{\s*rowState\.pending \|\|\s*Boolean\(row\.dimmed\) \|\|\s*\(sidebarRowsLabelled && Boolean\(row\.description\)\)\s*\}/,
    "the inline rows never ask for the exception",
  );
  assert.match(appSidebar, /^\s*title=\{tooltip\}$/m, "MoreMenuItem drops a pending title");
  assert.ok(
    !appSidebar.includes("title={disabled ? tooltip : undefined}"),
    "MoreMenuItem still gates its title on disabled",
  );
});

test("both capability rows carry a pending tooltip", async () => {
  for (const row of ["train", "video"]) {
    const block = APP_SIDEBAR.slice(APP_SIDEBAR.indexOf(`    ${row}: {`));
    const body = block.slice(0, block.indexOf("\n    },"));
    assert.match(
      body,
      /pendingTooltip: t\("shell\.navigation\.\w+Checking"\)/,
      `the ${row} row spins without saying why`,
    );
  }
});

test("a measured row is left exactly as it was", async () => {
  const { resolveNavRowState } = await import("../src/components/nav-row-state.ts");

  const measured = resolveNavRowState({
    disabled: true,
    tooltip: "Training needs MLX. Run `unsloth studio update` to enable Train.",
    spinner: false,
  });
  assert.equal(measured.disabled, true, "a real chat-only host was let into Train");
  assert.equal(measured.tooltip, "Training needs MLX. Run `unsloth studio update` to enable Train.");
  assert.equal(measured.spinner, false);

  const working = resolveNavRowState({ spinner: true });
  assert.equal(working.spinner, true);
  assert.equal(working.disabled, undefined);
});

test("both nav render sites resolve pending the same way", async () => {
  const resolves = APP_SIDEBAR.match(/const rowState = resolveNavRowState\(row\);/g) ?? [];
  assert.equal(resolves.length, 2, `expected both render sites to resolve, got ${resolves.length}`);
  for (const raw of ["disabled={row.disabled}", "tooltip={row.tooltip}", "spinner={row.spinner}"]) {
    assert.ok(!APP_SIDEBAR.includes(raw), `a render site still passes ${raw} unresolved`);
  }
});
