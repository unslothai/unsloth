// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/*
 * assistant-ui's MessageClient with part clients made on request. Upstream mounts four nested resources
 * and a store subscription for every part of every message, but only the rows near the reader are on
 * screen, so a long agent chat held thousands of clients nobody asked for: most of its memory, and most
 * of the freeze on opening it. A part has no state of its own, so its state is derived from the message
 * here, and its client is built the first time `part()` asks. The rest follows @assistant-ui/core 0.1.17
 * (dist/store/runtime-clients/message-runtime-client.js).
 */

import { tapClientLookup, tapClientResource } from "@assistant-ui/store";
import { resource, tapEffect, tapMemo, tapResource, tapState, withKey } from "@assistant-ui/tap";
import { symbolInnerMessage } from "../../node_modules/@assistant-ui/core/dist/runtime/utils/external-store-message.js";
import { toMessagePartStatus } from "../../node_modules/@assistant-ui/core/dist/runtime/api/message-runtime.js";
import { AttachmentRuntimeClient } from "../../node_modules/@assistant-ui/core/dist/store/runtime-clients/attachment-runtime-client.js";
import { ComposerClient } from "../../node_modules/@assistant-ui/core/dist/store/runtime-clients/composer-runtime-client.js";
import { tapSubscribable } from "../../node_modules/@assistant-ui/core/dist/store/runtime-clients/tap-subscribable.js";
import { getClientState } from "../../node_modules/@assistant-ui/store/dist/tapClientResource.js";
import {
  SYMBOL_CLIENT_INDEX,
  tapClientStack,
} from "../../node_modules/@assistant-ui/store/dist/utils/tap-client-stack-context.js";

/* eslint-disable @typescript-eslint/no-explicit-any -- upstream's runtime layer, which it types internally */
type Runtime = any;
type PartState = Record<string, unknown>;

/** The store's private "current output" symbol: the one property getClientState reads. */
const SYMBOL_GET_OUTPUT: symbol = (() => {
  let seen: string | symbol | undefined;
  getClientState(
    new Proxy({}, { get: (_target, prop) => ((seen = prop), {}) }) as Parameters<typeof getClientState>[0],
  );
  if (typeof seen !== "symbol") throw new Error("assistant-ui store: client output symbol not found");
  return seen;
})();

const partKey = (part: any, index: number): string =>
  "toolCallId" in part && part.toolCallId != null ? `toolCallId-${part.toolCallId}` : `index-${index}`;

/** Upstream's ShallowMemoizeSubject rule: the keys of the new state decide. */
const sameState = (next: PartState, previous: PartState | undefined): boolean =>
  previous !== undefined && Object.keys(next).every((key) => Object.is(next[key], previous[key]));

const partState = (message: any, index: number): PartState => {
  const part = message.content[index];
  return Object.freeze({
    ...part,
    ...{ [symbolInnerMessage]: part[symbolInnerMessage] },
    status: toMessagePartStatus(message, index, part),
  });
};

type Parts = { content: readonly any[]; keys: string[]; index: Map<string, number>; states: PartState[] };
const NO_PARTS: Parts = { content: [], keys: [], index: new Map(), states: [] };

function deriveParts(message: any, previous: Parts): Parts {
  const { content } = message;
  let same = content.length === previous.keys.length;
  const keys: string[] = [];
  const index = new Map<string, number>();
  const states: PartState[] = [];
  for (let i = 0; i < content.length; i++) {
    const key = partKey(content[i], i);
    if (index.has(key)) throw new Error(`Duplicate key ${key} in message parts`);
    index.set(key, i);
    keys.push(key);
    const at = previous.keys[i] === key ? i : previous.index.get(key);
    const last = at === undefined ? undefined : previous.states[at];
    // A streamed token replaces one part: the others are the same objects.
    const kept =
      last !== undefined &&
      content[i] === previous.content[at as number] &&
      last.status === toMessagePartStatus(message, i, content[i]);
    const next = kept ? last : partState(message, i);
    const state = kept || sameState(next, last) ? (last as PartState) : next;
    states.push(state);
    if (at !== i || state !== last) same = false;
  }
  return same ? previous : { content, keys, index, states };
}

/** What `part()` returns: upstream's client proxy surface over one part. */
function createPartClient(message: Runtime, state: PartState, partIndex: number, clientIndex: number) {
  const committed = { state, partIndex };
  let runtime: Runtime;
  let runtimeIndex = -1;
  const getRuntime = () => {
    if (runtimeIndex !== committed.partIndex) {
      runtimeIndex = committed.partIndex;
      runtime = message.getMessagePartByIndex(runtimeIndex);
    }
    return runtime;
  };
  const output = {
    getState: () => committed.state,
    addToolResult: (result: unknown) => getRuntime().addToolResult(result),
    resumeToolCall: (payload: unknown) => getRuntime().resumeToolCall(payload),
    __internal_getRuntime: getRuntime,
  };
  const client = Object.defineProperties({ ...output }, {
    [SYMBOL_GET_OUTPUT]: { value: output },
    [SYMBOL_CLIENT_INDEX]: { value: clientIndex },
    toJSON: { value: () => "ClientProxy" },
  });
  return { committed, client: Object.freeze(client) };
}

type PartClient = ReturnType<typeof createPartClient>;

function tapPartClients(runtime: Runtime, message: any) {
  const clientIndex = tapClientStack().length;
  const store = tapMemo(() => ({ parts: NO_PARTS, clients: new Map<string, PartClient>() }), [runtime, clientIndex]);
  const parts = tapMemo(() => (store.parts = deriveParts(message, store.parts)), [store, message]);

  tapEffect(() => {
    // A client whose part is gone keeps its last state, as upstream's does.
    for (const [key, { committed }] of store.clients) {
      const index = parts.index.get(key);
      if (index === undefined) store.clients.delete(key);
      else {
        committed.state = parts.states[index];
        committed.partIndex = index;
      }
    }
  }, [store, parts]);

  return tapMemo(() => {
    const at = (index: number) => {
      const key = parts.keys[index];
      let entry = store.clients.get(key);
      if (!entry) store.clients.set(key, (entry = createPartClient(runtime, parts.states[index], index, clientIndex)));
      return entry.client;
    };
    return {
      state: parts.states,
      get: (lookup: { index: number } | { key: string }) => {
        if ("index" in lookup) {
          if (lookup.index < 0 || lookup.index >= parts.keys.length) {
            throw new Error(`tapClientLookup: Index ${lookup.index} out of bounds (length: ${parts.keys.length})`);
          }
          return at(lookup.index);
        }
        const index = parts.index.get(lookup.key);
        if (index === undefined) throw new Error(`tapClientLookup: Key "${lookup.key}" not found`);
        return at(index);
      },
    };
  }, [store, parts, runtime, clientIndex]);
}

const MessageAttachmentClientByIndex = resource(({ runtime, index }: { runtime: Runtime; index: number }) => {
  const attachmentRuntime = tapMemo(() => runtime.getAttachmentByIndex(index), [runtime, index]);
  return tapResource(AttachmentRuntimeClient({ runtime: attachmentRuntime }));
});

export const MessageClient = resource(({ runtime, threadIdRef }: { runtime: Runtime; threadIdRef: any }) => {
  const runtimeState: any = tapSubscribable(runtime);
  const [isCopiedState, setIsCopied] = tapState(false);
  const [isHoveringState, setIsHovering] = tapState(false);
  const messageIdRef = tapMemo(
    () => ({
      get current() {
        return runtime.getState().id;
      },
    }),
    [runtime],
  );
  const composer = tapClientResource(ComposerClient({ runtime: runtime.composer, threadIdRef, messageIdRef }) as never) as any;
  const parts = tapPartClients(runtime, runtimeState);
  const attachments = tapClientLookup(
    () =>
      (runtimeState.attachments ?? []).map((attachment: any, idx: number) =>
        withKey(attachment.id, MessageAttachmentClientByIndex({ runtime, index: idx }) as never),
      ),
    [runtimeState.attachments, runtime],
  ) as any;
  const state = tapMemo(
    () => ({
      ...runtimeState,
      parts: parts.state,
      composer: composer.state,
      isCopied: isCopiedState,
      isHovering: isHoveringState,
    }),
    [runtimeState, parts.state, composer.state, isCopiedState, isHoveringState],
  );
  return {
    getState: () => state,
    composer: () => composer.methods,
    reload: (config: unknown) => runtime.reload(config),
    speak: () => runtime.speak(),
    stopSpeaking: () => runtime.stopSpeaking(),
    submitFeedback: (feedback: unknown) => runtime.submitFeedback(feedback),
    switchToBranch: (options: unknown) => runtime.switchToBranch(options),
    getCopyText: () => runtime.unstable_getCopyText(),
    part: (selector: { index: number } | { toolCallId: string }) =>
      "index" in selector ? parts.get({ index: selector.index }) : parts.get({ key: `toolCallId-${selector.toolCallId}` }),
    attachment: (selector: { id: string } | { index: number }) =>
      "id" in selector ? attachments.get({ key: selector.id }) : attachments.get(selector),
    setIsCopied,
    setIsHovering,
    __internal_getRuntime: () => runtime,
  };
});
