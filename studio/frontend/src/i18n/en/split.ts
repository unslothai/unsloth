// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MessageTree } from "../types.ts";

/** Listed subtrees load at startup; other keys under these namespaces, new ones too, load with their surface. */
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
  folderBrowser: [],
  messageActions: [
    "messageActions.toast.chatDeleted",
  ],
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
    "modelConfigPage.actions.reloadModel",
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

/** `agent` is the `claw` namespace: it loads with the Agent's own modules, the other surfaces with theirs. */
export function splitEnglish(en: MessageTree): {
  startup: MessageTree;
  surfaces: MessageTree;
  agent: MessageTree;
} {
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
  const { claw, ...others } = surfaces;
  return { startup, surfaces: others, agent: { claw } as MessageTree };
}
