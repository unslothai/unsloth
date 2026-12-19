// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The browser stores only need the chat feature to close its artifact surface, to see a temporary chat and to
// report agent questions as waiting approvals; stub those. Reported questions collect in __approvalSyncs.
const CHAT_STUB =
  "data:text/javascript," +
  encodeURIComponent(
    "export const useChatArtifactsStore = { getState: () => ({ closeArtifactSurface() {} }) };" +
      " const runtime = { incognito: false, setIncognito: (incognito) => void (runtime.incognito = incognito) };" +
      " export const useChatRuntimeStore = { getState: () => runtime };" +
      " export const useChatNavigationStore = { getState: () => ({}) };" +
      " export const onChatThreadsDeleted = (listener) => void (globalThis.__chatDeleted = listener);" +
      " export const visibleChatItems = () => globalThis.__chatItems ?? [];" +
      " export const getStoredChatThread = async (id) => (globalThis.__storedThreads?.has(id) ? { id } : undefined);" +
      " export const openChatItemById = (item) => void (globalThis.__openedChats ??= []).push(item);" +
      " export const syncApprovalWaiting = (waiting, now, source) =>" +
      " void (globalThis.__approvalSyncs ??= []).push({ waiting, source });",
  );

const I18N_STUB =
  "data:text/javascript," +
  encodeURIComponent("export const getLocale = () => \"en\"; export const translate = (key) => key;");

const TOAST_STUB =
  "data:text/javascript," +
  encodeURIComponent(
    "const toast = (message, options) => void (globalThis.__toasts ??= []).push({ message, options });" +
      " toast.error = toast.success = toast.warning = toast; export { toast };",
  );

const AUTH_STUB =
  "data:text/javascript," +
  encodeURIComponent(
    "export const authFetch = (...args) => {" +
      " if (globalThis.__authFetch) return globalThis.__authFetch(...args);" +
      " throw new Error(\"no network in tests\"); };",
  );

// The browser stores import these chat modules directly rather than through the chat index.
const CHAT_SPECIFIERS = new Set([
  "@/features/chat",
  "@/features/chat/stores/chat-runtime-store",
  "@/features/chat/utils/chat-thread-tombstones",
  "@/features/chat/utils/chat-history-storage",
  "@/features/chat/utils/approval-waiting",
]);

export function resolve(specifier, context, next) {
  if (specifier === "@/features/auth") return { url: AUTH_STUB, shortCircuit: true };
  if (specifier === "@/lib/toast") return { url: TOAST_STUB, shortCircuit: true };
  if (CHAT_SPECIFIERS.has(specifier)) return { url: CHAT_STUB, shortCircuit: true };
  if (specifier === "@/i18n") return { url: I18N_STUB, shortCircuit: true };
  if (specifier.startsWith("@/lib/") || specifier.startsWith("@/components/")) {
    return next(new URL(`../../src/${specifier.slice(2)}.ts`, import.meta.url).href, context);
  }
  if (specifier.startsWith("./") && context.parentURL?.includes("/src/features/browser/") && !/\.\w+$/.test(specifier)) {
    return next(`${specifier}.ts`, context);
  }
  return next(specifier, context);
}
