// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import vm from "node:vm";

import * as documentAnnotations from "../../src/features/chat/utils/document-annotations.ts";
import * as projectFiles from "../../src/features/chat/utils/project-files.ts";
import { open, type Props, react } from "./component-view.ts";
import { readSrc } from "./kit.ts";
import { loadWithStubs } from "./module-stubs.ts";
import ts from "./typescript.mjs";

const noop = () => undefined;
export const part = (source: string, from: string, to: string) => source.slice(source.indexOf(from), source.indexOf(to, source.indexOf(from)));
export const run = (source: string, result: string, known: Props) =>
  vm.runInNewContext(`${ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React } }).outputText}; ${result}`, known);

/** Each call is the draft store after a reload. */
export function draftStore() {
  const saved = new Map<string, { key: string }>();
  class Dexie {
    drafts = {
      put: async (draft: { key: string }) => void saved.set(draft.key, structuredClone(draft)),
      get: async (key: string) => saved.get(key),
      orderBy: () => ({ reverse: () => ({ primaryKeys: async () => [...saved.keys()] }) }),
    };
    version = () => ({ stores: noop });
  }
  return () =>
    loadWithStubs<typeof import("../../src/features/chat/utils/draft-files.ts")>(new URL("../../src/features/chat/utils/draft-files.ts", import.meta.url), {
      dexie: { default: Dexie },
      "../../../lib/account-transition.ts": { DRAFT_FILES_DATABASE: "drafts" },
      "../open-document-accept.ts": {},
      "./pasted-text.ts": { pastedTextOf: noop },
      "./document-annotations.ts": documentAnnotations,
      "./project-files.ts": projectFiles,
    });
}

/** What the chat offers the side panel, and the files it attached. */
export async function chatHost(attached: { file?: File }[] = [], { saveDraftPlaces } = draftStore()()) {
  const page = readSrc("features/chat/chat-page.tsx");
  const source = part(page, "function useBrowserChatHost(", "// Compare keeps the base view") + part(page, "function sendDocumentAnnotations(", "\nfunction useStoredChatTitle(");
  const state: Props = {};
  const added: File[] = [];
  const composer = { getState: () => ({ text: "", attachments: attached }), addAttachment: async (file: File) => void added.push(file) };
  const host = run(source, "useBrowserChatHost", {
    ...react, ...projectFiles, ...documentAnnotations, saveDraftPlaces, COMPOSER_INPUT_SELECTOR: "",
    document: { querySelectorAll: () => [], querySelector: () => null },
    useIsMobile: () => false, useAui: () => ({ composer: () => composer }),
    setPanelViewsAvailable: noop, setBrowserPanelAvailable: noop, setInAppLinkHandler: noop, openUrlInBrowser: noop,
    useChatArtifactsStore: { getState: () => ({ stageFixPrompt: noop }) },
    useBrowserStore: { setState: (patch: Props) => Object.assign(state, patch) },
  }) as (active: boolean) => void;
  const view = open(() => void host(true));
  await view.settle();
  const shown = { ...state };
  view.close();
  return { state: shown, added };
}
