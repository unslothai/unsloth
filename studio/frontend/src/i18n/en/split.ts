// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Which English strings load with the app and which load with the lazy surface that shows them.
// locales/en.ts stays the one hand-edited catalog; the two parts are derived from it here.

import type { MessageTree } from "../types.ts";

/**
 * Namespaces whose strings load with their surface, each with the subtrees a startup module
 * also renders (those stay in the startup part). A new key under one of these namespaces is
 * lazy by default; tests/i18n-surface-strings.test.ts names any startup module that uses one.
 */
export const LAZY_SURFACES: Readonly<Record<string, readonly string[]>> = {
  chatPage: [],
  chatComposer: [],
  chatCompare: [],
  chatExtras: [
    "chatExtras.continuation",
    "chatExtras.infoHint",
    "chatExtras.nativeDrop",
    "chatExtras.projectSwitcher.loadFailed",
    "chatExtras.projectSwitcher.loadingRow",
  ],
  messageActions: [],
  notifications: [],
  permissionMenu: [],
  promptQueue: [],
  runSettings: [
    "runSettings.preset",
  ],
  composerModelPicker: [
    "composerModelPicker.hubFailure",
    "composerModelPicker.npu",
  ],
  modelConfigPage: [
    "modelConfigPage.batch",
    "modelConfigPage.chatTemplate",
    "modelConfigPage.checkpoints",
    "modelConfigPage.context",
    "modelConfigPage.extraArgs",
    "modelConfigPage.gpuMemory",
    "modelConfigPage.helpers",
    "modelConfigPage.kvCache",
    "modelConfigPage.loadMode",
    "modelConfigPage.parallel",
    "modelConfigPage.speculative",
    "modelConfigPage.tensorParallel",
  ],
  characters: [
    "characters.assistants.new",
    "characters.chat",
    "characters.newCharacter",
    "characters.noChatsYet",
    "characters.speakerModel.fallbackBody",
    "characters.speakerModel.fallbackTitle",
  ],
  translate: [],
  skills: [],
  decisions: [],
  claw: [
    // The root layout's notifier speaks before the Claw window loads.
    "claw.notify",
    "claw.approvals.allow",
    "claw.approvals.deny",
    "claw.approvals.action",
    // Named by Settings search.
    "claw.replies.expand",
    "claw.replies.view",
    "claw.settings.approvals.custom",
    "claw.settings.browser.label",
    "claw.settings.claw.label",
    "claw.settings.library.label",
    "claw.settings.limits.jobTime",
    "claw.settings.limits.toolCalls",
    "claw.settings.menu.title",
    "claw.settings.studio.knowledge",
    "claw.settings.telegram.label",
    "claw.settings.timezone.label",
  ],
};

type Tree = { [key: string]: string | Tree };

function clone(tree: MessageTree): Tree {
  return JSON.parse(JSON.stringify(tree)) as Tree;
}

function take(tree: Tree, path: string[], from: string): string | Tree {
  let node: string | Tree = tree;
  for (const segment of path.slice(0, -1)) {
    node = typeof node === "string" ? node : (node[segment] as string | Tree);
    if (node === undefined || typeof node === "string") {
      throw new Error(`LAZY_SURFACES names "${from}", which locales/en.ts does not define.`);
    }
  }
  const last = path[path.length - 1] as string;
  const value = (node as Tree)[last];
  if (value === undefined) {
    throw new Error(`LAZY_SURFACES names "${from}", which locales/en.ts does not define.`);
  }
  delete (node as Tree)[last];
  return value;
}

function put(tree: Tree, path: string[], value: string | Tree): void {
  let node = tree;
  for (const segment of path.slice(0, -1)) {
    node = (node[segment] ??= {}) as Tree;
  }
  const last = path[path.length - 1] as string;
  if (Object.hasOwn(node, last)) {
    throw new Error(`LAZY_SURFACES keeps "${path.join(".")}" after a path inside it; list the outer path only.`);
  }
  node[last] = value;
}

/** Splits the complete English catalog into the startup part and the lazy-surface part. */
export function splitEnglish(en: MessageTree): { startup: MessageTree; surfaces: MessageTree } {
  const startup = clone(en);
  const surfaces: Tree = {};
  for (const [namespace, keep] of Object.entries(LAZY_SURFACES)) {
    surfaces[namespace] = take(startup, [namespace], namespace);
    for (const path of keep) {
      const segments = path.split(".");
      if (segments[0] !== namespace) {
        throw new Error(`LAZY_SURFACES lists "${path}" under "${namespace}".`);
      }
      put(startup, segments, take(surfaces, segments, path));
    }
  }
  return { startup, surfaces };
}
