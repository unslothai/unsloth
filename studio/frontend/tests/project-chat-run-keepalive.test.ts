// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Unmounting the provider detaches the runtime and the backend cancels the run.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const page = readSrc("features/chat/chat-page.tsx");
const provider = readSrc("features/chat/runtime-provider.tsx");

function componentSource(source: string, declaration: string): string {
  const start = source.indexOf(declaration);
  assert.notEqual(start, -1, `${declaration} not found`);
  const ends = ["\n}\n", "\n});\n"]
    .map((closer) => source.indexOf(closer, start))
    .filter((index) => index !== -1);
  assert.notEqual(ends.length, 0, `end of ${declaration} not found`);
  return source.slice(start, Math.min(...ends));
}

test("one runtime provider sits above the project/single switch", () => {
  const mounts = page.match(/<ChatRuntimeProvider/g) ?? [];
  assert.equal(
    mounts.length,
    2,
    "one shared provider plus ComparePane's own; a third means a view built its own again",
  );

  // ComparePane keeps its own: useRemoteThreadListRuntime throws when providers nest.
  const comparePane = componentSource(page, "function ComparePane({");
  assert.equal(
    (comparePane.match(/<ChatRuntimeProvider/g) ?? []).length,
    1,
    "ComparePane owns exactly one",
  );

  for (const declaration of [
    "const SingleContent = memo(function SingleContent({",
    "function ProjectLanding({",
  ]) {
    assert.equal(
      componentSource(page, declaration).includes("<ChatRuntimeProvider"),
      false,
      `${declaration} must render under the shared provider, not build one`,
    );
  }
});

test("the shared provider is never keyed", () => {
  const openingTags = page.match(/<ChatRuntimeProvider[\s\S]*?\n\s*>/g) ?? [];
  assert.equal(openingTags.length, 2);
  for (const tag of openingTags) {
    assert.equal(tag.includes("key="), false, `keyed provider: ${tag}`);
  }

  assert.match(
    page,
    /const \[projectNewThreadNonce, setProjectNewThreadNonce\] = useState\(/,
  );
});

test("compare hides the shared provider instead of unmounting it", () => {
  assert.match(page, /const baseBackgrounded = view\.mode === "compare";/);
  assert.match(page, /inert=\{baseBackgrounded \|\| undefined\}/);
  assert.match(page, /\{view\.mode === "compare" \? \(\s*<CompareContent/);
  assert.equal(
    /\) : \(\s*<CompareContent/.test(page),
    false,
    "compare must be a sibling of the provider, not its alternative",
  );

  assert.match(page, /backgrounded=\{baseBackgrounded\}/);
  for (const gated of [
    /const ownsActiveChat = modelType === "base" && !pairId && !backgrounded && !detached;/,
    /<ActiveThreadSync\s+enabled=\{ownsActiveChat[\s\S]*?\}/,
    /<ThreadScopedSettingsSync\s+enabled=\{ownsActiveChat\}/,
    /<ActiveBranchRegistrar\s+enabled=\{ownsActiveChat\}/,
    /<ThreadContextUsageRecount\s+enabled=\{ownsActiveChat\}/,
    /<ThreadNewChatSwitch[\s\S]*?nonce=\{newThreadNonce\}[\s\S]*?paused=\{backgrounded\}[\s\S]*?\/>/,
    // requestTemporaryPromptQueueStop() hits every queue, so a hidden pane must pause.
    /<ThreadAutoSwitch[\s\S]*?paused=\{backgrounded\}[\s\S]*?\/>/,
  ]) {
    assert.match(provider, gated);
  }

  const savedThreadSwitch = componentSource(
    provider,
    "function ThreadAutoSwitch({",
  );
  assert.match(savedThreadSwitch, /if \(isLoading \|\| paused\) \{/);
});

test("a switch that never opens releases its nonce", () => {
  const switchSource = componentSource(
    provider,
    "function ThreadNewChatSwitch({",
  );
  assert.match(
    switchSource,
    /void Promise\.resolve\([\s\S]*?aui\.threads\(\)\.switchToNewThread\(\),?\s*\)\.then\(/,
  );
  assert.match(
    switchSource,
    /returningToOwnChat && recorded\s*\?\s*aui\.threads\(\)\.switchToThread\(recorded\)/,
  );
  assert.match(
    switchSource,
    /if \(\s*switchStateNow\.attempt === attempt &&\s*switchStateNow\.activeNonce === nonce\s*\) \{\s*switchStateNow\.activeNonce = null;\s*\}/,
  );
  assert.match(switchSource, /const attempt = switchState\.attempt \+ 1;/);
  assert.match(
    switchSource,
    /void Promise\.resolve\(aui\.composer\(\)\.clearAttachments\(\)\)\.catch\(\s*\(\) => undefined,\s*\);/,
  );
});

test("compare preserves a materialized project chat", () => {
  const landing = componentSource(page, "function ProjectLanding({");
  assert.match(landing, /const wasActiveRef = useRef\(active\);/);
  assert.match(
    landing,
    /const resumed = active && !wasActiveRef\.current;\s*wasActiveRef\.current = active;\s*if \(!active\) \{\s*return;\s*\}/,
  );
  assert.match(
    landing,
    /if \(resumed && pendingNewThreadId\) \{[\s\S]*?useChatRuntimeStore\.getState\(\)\.setActiveThreadId\(pendingNewThreadId\);\s*return;/,
  );
});

test("a staged attachment does not follow the user into another project", () => {
  assert.match(
    provider,
    /if \(switchState\.activeNonce === nonce\) \{\s*switchState\.plainDraft = plainDraft\(\);\s*return;\s*\}/,
  );
  assert.match(
    provider,
    /const clearAfterSwitch =[\s\S]{0,160}?switchState\.activeNonce === null \|\| switchState\.savedShown === true\);/,
  );
  const switchSource = componentSource(
    provider,
    "function ThreadNewChatSwitch({",
  );
  assert.equal(
    switchSource.includes("useRef<NewThreadSwitchState>"),
    false,
    "the nonce guard must outlive ThreadNewChatSwitch mounts",
  );
  const runtimeProvider = componentSource(
    provider,
    "export function ChatRuntimeProvider({",
  );
  assert.match(
    runtimeProvider,
    /const newThreadSwitchStateRef = useRef<NewThreadSwitchState>\(\{\s*activeNonce: null,\s*hasSwitched: false,\s*attempt: 0,\s*draftAttempt: 0,\s*plainDraft: null,\s*pendingSavedThreadIds: \[\],\s*nonceThread: null,\s*landedAttempt: 0,\s*\}\);/,
  );
  assert.match(
    runtimeProvider,
    /if \(!initialThreadId && !newThreadNonce\) \{\s*[^}]*\} = useChatRuntimeStore\.getState\(\);[^}]*\} = newThreadSwitchStateRef\.current;[^}]*newThreadSwitchStateRef\.current\.hasSwitched = true;[^}]*\}/,
  );
  assert.match(
    runtimeProvider,
    /<ThreadNewChatSwitch[\s\S]*?newThreadSwitchStateRef=\{newThreadSwitchStateRef\}[\s\S]*?\/>/,
  );
  const savedThreadSwitch = componentSource(
    provider,
    "function ThreadAutoSwitch({",
  );
  assert.match(
    savedThreadSwitch,
    /newThreadSwitchStateRef\.current\.activeNonce = null;/,
  );
  assert.match(
    runtimeProvider,
    /<ThreadAutoSwitch[\s\S]*?newThreadSwitchStateRef=\{newThreadSwitchStateRef\}[\s\S]*?\/>/,
  );
});

test("the outgoing thread id is captured before the provider blanks it", () => {
  assert.match(
    page,
    /const \[initialActiveThreadId\] = useState\(\s*\(\) => useChatRuntimeStore\.getState\(\)\.activeThreadId,\s*\);/,
  );
  assert.match(
    page,
    /if \(\s*activeThreadId === initialActiveThreadId \|\|\s*activeThreadId === pendingNewThreadId\s*\) \{/,
  );
  assert.equal(
    page.includes("initialActiveThreadRef"),
    false,
    "no effect-assigned ref left behind",
  );
});

test("a nonce only owns a thread its own switch opened", () => {
  const switchSource = componentSource(provider, "function ThreadNewChatSwitch(");
  assert.match(
    switchSource,
    /if \(mainThreadId && switchState\.landedAttempt === switchState\.attempt\) \{\s*switchState\.nonceThread = \{ nonce, threadId: mainThreadId \};/,
  );
  assert.match(
    switchSource,
    /if \(switchStateNow\.attempt === attempt\) \{\s*switchStateNow\.landedAttempt = attempt;/,
  );
});

test("the remembered thread is looked up defensively", () => {
  const switchSource = componentSource(provider, "function ThreadNewChatSwitch(");
  // getItemById throws on a dropped id, so optional chaining is no guard.
  assert.match(
    switchSource,
    /try \{\s*recordedRemoteId = runtimeThreads\?\.threads\s*\.getItemById\(recorded\)\s*\.getState\(\)\?\.remoteId;\s*\} catch \{/,
  );
});

test("every active-thread publication stands down while backgrounded", () => {
  const publications = provider.match(/setActiveThreadId\(/g) ?? [];
  assert.ok(publications.length >= 6, "expected the publications to still be here");
  assert.match(
    provider,
    /!backgroundedRef\?\.current &&\s*!switchInFlight\s*\) \{[\s\S]*?store\.setActiveThreadId\(remoteId\);/,
  );
  assert.match(
    provider,
    /!backgroundedRef\.current &&\s*!switchInFlight\s*\) \{[\s\S]*?store\.setActiveThreadId\(remoteId\);/,
  );
  assert.match(
    provider,
    /createRuntimeHook\(\s*modelType,\s*pairId,\s*initialThreadId,\s*onInitialHistoryReady,\s*backgroundedRef,\s*newThreadSwitchStateRef,\s*detached,\s*side,\s*\),\s*\[\s*initialThreadId,\s*modelType,\s*onInitialHistoryReady,\s*pairId,\s*detached,\s*side,?\s*\],/,
  );
});

test("a publication landing mid-switch does not reclaim the view", () => {
  // mainThreadId is still the outgoing thread until the async switch resolves.
  const guards =
    provider.match(
      /const switchInFlight[\s\S]{0,240}?switchState\.landedAttempt !== switchState\.attempt/g,
    ) ?? [];
  assert.equal(guards.length, 2, "both publications need the same stand-down");
  for (const guard of guards) {
    assert.match(guard, /activeNonce !== null/);
  }
  assert.match(
    provider,
    /<ThreadBackendAutosave[\s\S]*?newThreadSwitchStateRef=\{newThreadSwitchStateRef\}[\s\S]*?\/>/,
  );
});

test("the landing does not restore a chat that was deleted while it was away", () => {
  const restore = page.slice(
    page.indexOf("const resumed = active && !wasActiveRef.current;"),
  );
  const guard = restore.slice(0, restore.indexOf("// Leaving a created chat"));
  assert.match(guard, /if \(!isChatThreadDeleted\(pendingNewThreadId\)\) \{/);
  assert.ok(
    guard.indexOf("isChatThreadDeleted(pendingNewThreadId)") <
      guard.indexOf("setActiveThreadId(pendingNewThreadId)"),
    "the check has to come before the restore it guards",
  );
  // Fall through so the rotate below leaves a fresh thread.
  assert.doesNotMatch(guard, /isChatThreadDeleted\(pendingNewThreadId\)\) \{\s*return;/);
  assert.match(page, /import \{ isChatThreadDeleted \} from "\.\/utils\/chat-thread-tombstones";/);
});

test("no restore path puts a deleted chat back on screen", () => {
  // Deletes tombstone storage, not runtime.threads.delete(), so restore paths need the guard.
  const restore = componentSource(provider, "function NonceThreadResumeRestore({");
  assert.match(restore, /if \(isChatThreadDeleted\(remoteId\)\) \{\s*return;\s*\}/);
  assert.ok(
    restore.indexOf("isChatThreadDeleted(remoteId)") <
      restore.indexOf("setActiveThreadId(mainThreadId)"),
    "the check has to come before the publication it guards",
  );
  assert.match(
    provider,
    /const returningToOwnChat = Boolean\(\s*recorded && recordedRemoteId && !isChatThreadDeleted\(recordedRemoteId\),\s*\);/,
  );
});

test("a delayed first send keeps the creation inputs it was sent under", () => {
  const thread = readSrc("components/assistant-ui/thread.tsx");
  const claim = thread.indexOf("claimThreadCreation(preStreamThreadIds,");
  const send = thread.indexOf("aui.composer().send();");
  assert.ok(
    claim >= 0 && claim < send,
    "the stamp has to be taken before send() starts awaiting, not after",
  );
  assert.match(
    thread,
    /if \(initializingFreshThread\) \{\s*claimThreadCreation\(\[state\.id, state\.remoteId\], \{\s*projectId: projectIdAtQueueStart,\s*incognito: incognitoAtQueueStart,/,
  );
  assert.doesNotMatch(provider, /claimThreadCreation\(/);
  assert.match(provider, /const claim = readThreadCreationClaim\(threadId\);/);
  for (const field of [
    /const incognitoAtInit =\s*detached \|\| \(claim \? claim\.incognito : runtimeStateAtInit\.incognito\);/,
    /const modelIdAtInit = claim\s*\? claim\.modelId/,
    /const createdAtInit = claim \? claim\.createdAt : Date\.now\(\);/,
    /const projectIdAtInit = claim \? claim\.projectId : projectId;/,
  ]) {
    assert.match(provider, field);
  }
  // A claim of null/false must win; `??` would treat it as no claim.
  assert.doesNotMatch(provider, /claim\?\.(projectId|incognito|modelId|createdAt) \?\?/);

  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /const creationClaim = unstable_threadId\s*\? readThreadCreationClaim\(unstable_threadId\)\s*: undefined;\s*const composerProjectIdAtSend = creationClaim\s*\? creationClaim\.projectId/,
  );
  // No ordering between the two readers, so the claim must outlive initialize().
  assert.doesNotMatch(provider, /releaseThreadCreationClaim/);
  const claimModule = readSrc("features/chat/utils/chat-thread-creation-claim.ts");
  assert.doesNotMatch(claimModule, /export function releaseThreadCreationClaim/);
});

test("compare lists its threads once before it waits on any run", () => {
  const globalWaits =
    page.match(
      /const anyRunning = useChatRuntimeStore\(\s*\(s\) => Object\.keys\(s\.runningByThreadId\)\.length > 0,\s*\);/g,
    ) ?? [];
  assert.equal(globalWaits.length, 1, "General Compare waits on every pane run");
  const localWaits =
    page.match(
      /const anyRunning = useChatRuntimeStore\(\s*\(s\) => Object\.keys\(s\.localRunByThreadId\)\.length > 0,\s*\);/g,
    ) ?? [];
  assert.equal(localWaits.length, 1, "LoRA Compare waits only on local runs");
  assert.match(
    page,
    /if \(anyRunning && listedPairRef\.current === pairId\) return;\s*listedPairRef\.current = pairId;/,
    "LoRA Compare must exempt its first list",
  );
  assert.match(page, /\}, \[pairId, anyRunning\]\);/);
  assert.match(page, /initialThreads=\{compareRead\.threads\}/);
  assert.match(page, /const busy = anyRunning \|\| comparing;/);
  assert.match(
    page,
    /const wasBusy = wasBusyRef\.current;\s*wasBusyRef\.current = busy;\s*if \(busy \|\| !wasBusy\) return;[\s\S]*?\}, \[pairId, busy\]\);/,
    "the settle edge is what re-lists; without it a fresh pair never learns its ids",
  );
});

test("a fresh new-chat draft starts with Codex Fast mode off", () => {
  const switchSource = componentSource(provider, "function ThreadNewChatSwitch({");
  assert.match(
    switchSource,
    /if \(!returningToOwnChat\) \{[\s\S]*?useChatRuntimeStore\.getState\(\)\.resetDraftChatSettings\(\)/,
  );
});
