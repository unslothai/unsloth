// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { create } from "zustand";

import { ImageInputUnavailableError } from "../src/features/chat/utils/image-input-support.ts";
import type { NativeIntent } from "../src/features/native-intents/types.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const source = ts.createSourceFile(
  "thread.tsx",
  readFileSync(
    new URL("../src/components/assistant-ui/thread.tsx", import.meta.url),
    "utf8",
  ),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);

function findNode(predicate: (node: ts.Node) => boolean): ts.Node {
  let result: ts.Node | undefined;
  function visit(node: ts.Node) {
    if (!result && predicate(node)) result = node;
    if (!result) ts.forEachChild(node, visit);
  }
  visit(source);
  assert.ok(result, "expected the native attachment consumer source");
  return result;
}

function evaluate<T>(body: string, bindings: Record<string, unknown>): T {
  const { outputText } = ts.transpileModule(body, {
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.CommonJS,
    },
  });
  return new Function(...Object.keys(bindings), outputText)(
    ...Object.values(bindings),
  ) as T;
}

type Kind = "Image" | "OpenDocument" | "Audio" | "Video";
type Destination = {
  key: string;
  runtimeId: string;
  epoch?: number;
  liveEpoch?: number;
  remoteId?: string;
  routeId?: string;
};
const original: Destination = {
  key: "project:project-a:draft-one",
  runtimeId: "__LOCALID_shared",
};

function attachment(kind: Kind, name?: string): NativeIntent {
  name ??= {
    Image: "photo.png",
    OpenDocument: "notes.txt",
    Audio: "clip.wav",
    Video: "movie.mp4",
  }[kind];
  return {
    id: name,
    kind: "attachment",
    sourceKind: "drop",
    displayLabel: name,
    path: {
      token: name,
      kind: "attachment",
      displayLabel: name,
      allowedOperations: ["attach"],
      expiresAtMs: Date.now() + 60_000,
    },
  };
}

// Just enough React for one hook: slots survive a render, and effects rerun when a dependency changes.
function hookHost() {
  type Slot = {
    current?: unknown;
    dependencies?: unknown[];
    cleanup?: (() => void) | undefined;
  };
  let slots: Slot[] = [];
  let cursor = 0;
  let effects: Array<() => void> = [];
  const slot = (initial: Slot) => (slots[cursor++] ??= initial);
  return {
    react: {
      useRef: (initial: unknown) => slot({ current: initial }),
      useState: (initial: unknown) => {
        const state = slot({ current: initial });
        return [state.current, (next: unknown) => (state.current = next)];
      },
      useEffect: (run: () => (() => void) | undefined, next: unknown[]) => {
        const effect = slot({});
        if (effect.dependencies?.every((value, i) => Object.is(value, next[i]))) return;
        effect.dependencies = next;
        effects.push(() => {
          effect.cleanup?.();
          effect.cleanup = run();
        });
      },
    },
    render<T>(hook: () => T): T {
      cursor = 0;
      effects = [];
      const result = hook();
      for (const run of effects) run();
      return result;
    },
    unmount() {
      for (const { cleanup } of slots) cleanup?.();
      slots = [];
    },
  };
}

async function settle() {
  // Native reads and normalization cross promise boundaries; a macrotask settles all continuations.
  await new Promise<void>((resolve) => setImmediate(resolve));
}

function harness(
  kind: Kind,
  stage:
    | "native read"
    | "adapter add"
    | "destination refused"
    | "no delay" = "native read",
  { disabled = false, temporary = false, names = [undefined] as Array<string | undefined> } = {},
) {
  const { useNativeIntentStore: store } = loadWithStubs<
    typeof import("../src/features/native-intents/store.ts")
  >(
    new URL("../src/features/native-intents/store.ts", import.meta.url),
    { zustand: { create } },
    { relativePassthrough: true },
  );
  let destination = original;
  let gated = disabled;
  let firstRead = true;
  let firstAdd = true;
  let addAttempts = 0;
  let reads = 0;
  let blocked!: () => void;
  const suspended = new Promise<void>((resolve) => {
    blocked = resolve;
  });
  let release!: () => void;
  const readGate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const attached: Array<{ key: string; name: string }> = [];
  const errors: string[] = [];
  const cancelled: string[] = [];
  const cancelledAdds = new WeakSet<File>();
  let incognito = temporary;
  let saved = false;
  const aui = {
    threadListItem: () => ({ getState: () => ({ remoteId: temporary && destination === original ? "thread" : undefined }) }),
    composer: () => ({
      addAttachment: async (file: File) => {
        cancelledAdds.delete(file);
        addAttempts += 1;
        assert.ok(
          addAttempts <= 3,
          "a cancelled add must not loop through the same drain",
        );
        if (stage === "destination refused") {
          cancelledAdds.add(file);
          return;
        }
        if (file.name.startsWith("refused")) throw new Error("refused");
        if (file.name.startsWith("no-vision")) {
          throw new ImageInputUnavailableError("no vision");
        }
        const owner = ownerFor(destination);
        if (firstAdd && stage === "adapter add") {
          firstAdd = false;
          blocked();
          await readGate;
          if (ownerFor(destination) !== owner || incognito !== temporary) {
            cancelledAdds.add(file);
            return;
          }
        }
        attached.push({ key: destination.key, name: file.name });
      },
    }),
  };
  const intents = names.map((name) => attachment(kind, name));
  const host = hookHost();
  const { nativeAttachmentOwner, useNativeAttachmentDrain } = loadWithStubs<
    typeof import("../src/components/assistant-ui/use-native-attachment-drain.ts")
  >(
    new URL(
      "../src/components/assistant-ui/use-native-attachment-drain.ts",
      import.meta.url,
    ),
    {
      react: host.react,
      "@assistant-ui/react": { useAui: () => aui },
      "@/i18n": { translate: (key: string) => key },
      "@/lib/toast": {
        toast: {
          error: (_: string, { id }: { id: string }) => errors.push(id),
        },
      },
      "@/features/chat/draft-attachment-adapter": {
        wasAttachmentAddCancelled: (file: File) => cancelledAdds.has(file),
      },
      "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({
        incognito, draftEpoch: destination.liveEpoch ?? destination.epoch ?? 0,
      }) } },
      "@/features/chat/utils/chat-history-storage": { isThreadIncognito: () => !saved },
      "@/features/chat/utils/image-input-support": {
        ImageInputUnavailableError,
      },
      "@/features/native-intents": {
        useNativeIntentStore: Object.assign(
          <T>(select: (state: ReturnType<typeof store.getState>) => T) =>
            select(store.getState()),
          store,
        ),
        nativeAttachmentIntentToFile: async (item: NativeIntent) => {
          reads += 1;
          if (firstRead) {
            firstRead = false;
            if (stage === "native read") {
              blocked();
              await readGate;
            }
          }
          if (item.displayLabel.startsWith("unreadable")) {
            throw new Error("unreadable");
          }
          return new File(["fixture"], item.displayLabel);
        },
      },
    },
  );
  const ownerFor = ({ runtimeId, epoch = 0, remoteId }: Destination) =>
    nativeAttachmentOwner(runtimeId, epoch, remoteId !== undefined);
  const { useNativeAttachmentTargetKey } = loadWithStubs<
    typeof import("../src/features/native-intents/attachment-target.ts")
  >(
    new URL("../src/features/native-intents/attachment-target.ts", import.meta.url),
    { react: {
      createContext: () => null,
      useContext: () => ({ key: destination.key, threadId: destination.routeId ?? null }),
    } },
  );
  const cancelQueuedSendRef = {
    current: () => void cancelled.push(destination.key),
  };
  const prepare = async (file: File) => {
    if (file.name.startsWith("unconvertible")) throw new Error("unconvertible");
    return file;
  };
  const render = () =>
    host.render(() =>
      useNativeAttachmentDrain(
        kind,
        {
          targetKey: useNativeAttachmentTargetKey(destination.runtimeId, destination.remoteId),
          owner: ownerFor(destination),
          draftEpoch: destination.remoteId ? undefined : destination.epoch ?? 0,
          disabled: gated,
          cancelQueuedSendRef,
        },
        prepare,
      ),
    );

  function mount(next: Destination, remount = false) {
    destination = next;
    if (remount) host.unmount();
    render();
  }

  store.getState()[`add${kind}Attachments`](original.key, intents);
  mount(original);
  assert.equal(
    firstRead,
    disabled,
    "the originating composer must have started reading the file",
  );
  return {
    store,
    owner: nativeAttachmentOwner,
    intent: intents[0]!,
    attached,
    errors,
    cancelled,
    render,
    suspended,
    get addAttempts() {
      return addAttempts;
    },
    get reads() {
      return reads;
    },
    mount,
    turnTemporaryOff() {
      incognito = false;
    },
    saveToHistory() {
      saved = true;
      incognito = false;
    },
    enable() {
      gated = false;
      render();
    },
    async finishRead() {
      release();
      await settle();
    },
    cleanup() {
      release();
      host.unmount();
    },
    pending(key: string) {
      return store.getState()[`take${kind}Attachments`](key);
    },
  };
}

for (const kind of ["Image", "OpenDocument", "Audio", "Video"] as const) {
  for (const stage of ["native read", "adapter add"] as const) {
    for (const [label, next, remount] of [
      [
        "another project",
        {
          ...original,
          key: "project:project-b:draft-one",
          epoch: 1,
        },
        true,
      ],
      [
        "a new draft in the same project",
        { ...original, key: "project:project-a:draft-two", epoch: 1 },
        false,
      ],
      [
        "the chat after a temporary one",
        { ...original, key: "single:next", epoch: 1 },
        false,
      ],
    ] as const) {
      test(`${kind}: a delayed ${stage} stays with its draft when the runtime ID is reused for ${label}`, async () => {
        const h = harness(kind, stage);
        try {
          await h.suspended;
          h.mount(next, remount);
          await h.finishRead();
          assert.deepEqual(
            h.attached,
            [],
            "the newly opened composer must not receive the previous draft's file",
          );
          assert.deepEqual(h.pending(next.key), []);
          assert.deepEqual(
            h.pending(original.key),
            [h.intent],
            "the originating draft keeps the file available",
          );
          assert.deepEqual(h.errors, []);
          assert.deepEqual(h.cancelled, []);
        } finally {
          h.cleanup();
        }
      });
    }

    for (const remount of [false, true]) {
      test(`${kind}: first persistence ${remount ? "with a remount" : "under the mounted composer"} preserves a delayed ${stage}`, async () => {
        const h = harness(kind, stage);
        const persisted = { ...original, key: "single:persisted-thread" };
        try {
          await h.suspended;
          h.mount(persisted, remount);
          await h.finishRead();
          assert.deepEqual(h.attached, [
            { key: persisted.key, name: h.intent.displayLabel },
          ]);
          assert.deepEqual(h.pending(original.key), []);
          assert.deepEqual(h.pending(persisted.key), []);
          assert.equal(h.render(), false, "the send gate must reopen");
          assert.deepEqual(h.errors, []);
        } finally {
          h.cleanup();
        }
      });
    }
  }
}

for (const kind of ["Image", "OpenDocument", "Audio", "Video"] as const) {
  for (const [label, next, remount] of [
    ["the first message swaps the message box", original, true],
    ["New chat is pressed again", { ...original, key: "single:again" }, false],
  ] as const) {
    test(`${kind}: Send stays held for a file still being read when ${label}`, async () => {
      const h = harness(kind);
      try {
        await h.suspended;
        h.mount(next, remount);
        assert.equal(h.render(), true);
        await h.finishRead();
        assert.deepEqual(h.attached.map(({ key }) => key), [next.key]);
        assert.equal(h.render(), false);
      } finally {
        h.cleanup();
      }
    });
  }

  test(`${kind}: a file still being read when another chat opens waits for its own, and holds no Send there`, async () => {
    const h = harness(kind);
    try {
      await h.suspended;
      h.mount({ ...original, key: "single:saved" });
      h.mount({ key: "single:saved", runtimeId: "saved" }, true);
      assert.equal(h.render(), false);
      await h.finishRead();
      assert.deepEqual([h.attached, h.pending("single:saved")], [[], []]);
      assert.deepEqual(h.pending(original.key), [h.intent]);
    } finally {
      h.cleanup();
    }
  });
}

test("a render from before the draft switch cannot claim a project's waiting drop", async () => {
  const h = harness("OpenDocument");
  try {
    await h.suspended;
    h.mount({ key: "single:saved", runtimeId: "saved" });
    await h.finishRead();
    assert.equal(h.reads, 1);
    h.mount({ ...original, key: "single:new", liveEpoch: 1 });
    h.mount({ ...original, key: "single:new", epoch: 1 });
    await settle();
    assert.deepEqual(h.attached, []);
    assert.deepEqual(h.pending(original.key), [h.intent]);
  } finally {
    h.cleanup();
  }
});

test("a saved project's delayed read cannot follow the route ahead of the runtime", async () => {
  const h = harness("OpenDocument");
  const saved = { ...original, remoteId: "saved", routeId: "saved" };
  try {
    await h.suspended;
    h.mount(saved);
    h.mount({ ...original, key: "single:new", remoteId: "saved" });
    h.store.getState().addOpenDocumentAttachments("single:new", [attachment("OpenDocument", "new.txt")]);
    await h.finishRead();
    assert.deepEqual(h.attached, []);
    h.mount({ key: "single:new", runtimeId: "fresh" });
    await settle();
    const fresh = { key: "single:new", name: "new.txt" };
    assert.deepEqual(h.attached, [fresh]);
    h.mount(saved);
    await settle();
    assert.deepEqual(h.attached, [fresh, { key: original.key, name: h.intent.displayLabel }]);
  } finally {
    h.cleanup();
  }
});

test("overlapping reads release the owner's counter only after the last file", async () => {
  const h = harness("Image");
  await h.suspended;
  const { countReading, readingDrops } = h.store.getState();
  const [key] = Object.keys(readingDrops);
  assert.ok(key);
  countReading(key, 1);
  await h.finishRead();
  assert.equal(h.render(), true);
  countReading(key, -1);
  assert.equal(h.render(), false);
  assert.deepEqual(h.store.getState().readingDrops, {});
  h.cleanup();
});

test("a sent chat keeps the drop owner its draft had, and the next draft on its thread has another", () => {
  const { owner } = harness("Image", "no delay");
  const draft = owner("thread", 1, false);
  assert.equal(owner("thread", 1, true), draft, "sent");
  assert.equal(owner("thread", 5, true), draft, "opened again after other chats");
  assert.notEqual(owner("unsent", 1, false), owner("unsent", 2, false), "given up");
});

for (const kind of ["Image", "OpenDocument", "Audio", "Video"] as const) {
  test(`${kind}: a destination that keeps refusing the add is retried once, not looped`, async () => {
    const h = harness(kind, "destination refused");
    try {
      await h.finishRead();
      assert.equal(h.addAttempts, 2);
      assert.deepEqual(h.attached, []);
      assert.deepEqual(h.pending(original.key), []);
      assert.deepEqual(h.cancelled, [original.key]);
    } finally {
      h.cleanup();
    }
  });
}

test("a Library handoff add the draft-scoped adapter cancels is refused, so the file stays held", async () => {
  const effect = findNode(
    (node) =>
      ts.isCallExpression(node) &&
      node.expression.getText(source) === "useEffect" &&
      node.arguments[0]?.getText(source).includes("attachLibraryChatFiles("),
  );
  let addDeclaration: ts.Node | undefined;
  ts.forEachChild(effect, function visit(node) {
    if (
      !addDeclaration &&
      ts.isVariableDeclaration(node) &&
      node.name.getText(source) === "add"
    ) {
      addDeclaration = node;
    }
    if (!addDeclaration) ts.forEachChild(node, visit);
  });
  assert.ok(addDeclaration);
  const cancelled = new WeakSet<File>();
  const add = evaluate<(file: File) => Promise<void>>(
    `const ${addDeclaration.getText(source)}; return add;`,
    {
      disposed: false,
      targetKey: "single:library",
      nativeAttachmentTargetKeyRef: { current: "single:library" },
      aui: {
        composer: () => ({
          addAttachment: async (file: File) => {
            cancelled.add(file);
          },
        }),
      },
      wasAttachmentAddCancelled: (file: File) => cancelled.has(file),
    },
  );
  await assert.rejects(add(new File(["fixture"], "notes.pdf")));
});

for (const kind of ["Image", "OpenDocument", "Audio", "Video"] as const) {
  test(`${kind}: a queued file waits until the runtime reaches the route's thread`, async () => {
    // The route already names the saved chat while aui.composer() is still the previous one.
    const h = harness(kind, "no delay", { disabled: true });
    try {
      await settle();
      assert.deepEqual(h.attached, []);
      h.enable();
      await settle();
      assert.deepEqual(h.attached, [
        { key: original.key, name: h.intent.displayLabel },
      ]);
    } finally {
      h.cleanup();
    }
  });

  test(`${kind}: a file the adapter refuses does not lose the rest of the drop`, async () => {
    const h = harness(kind, "no delay", { names: ["refused", "b", "c"] });
    try {
      await settle();
      assert.deepEqual(h.attached.map(({ name }) => name), ["b", "c"]);
      assert.deepEqual(h.cancelled, [original.key]);
      assert.deepEqual(h.pending(original.key), []);
      assert.equal(h.render(), false);
    } finally {
      h.cleanup();
    }
  });

  test(`${kind}: files that cannot be read share one toast and the rest attach`, async () => {
    const h = harness(kind, "no delay", {
      names: ["unreadable-a", "unconvertible-b", "c"],
    });
    try {
      await settle();
      assert.equal(h.errors.length, 2);
      assert.equal(new Set(h.errors).size, 1);
      assert.deepEqual(h.attached.map(({ name }) => name), ["c"]);
    } finally {
      h.cleanup();
    }
  });

  test(`${kind}: a failed registration cancels a parked send in its own chat only`, () => {
    const h = harness(kind, "no delay", { disabled: true });
    const gate = kind === "OpenDocument" ? "Image" : kind;
    try {
      h.store.getState()[`fail${gate}DropRegistration`]("single:other");
      h.render();
      assert.deepEqual(h.cancelled, []);
      h.store.getState()[`fail${gate}DropRegistration`](original.key);
      h.render();
      assert.deepEqual(h.cancelled, [original.key]);
    } finally {
      h.cleanup();
    }
  });
}

test("Image: a chat that takes no images refuses the drop after one read", async () => {
  const h = harness("Image", "no delay", {
    names: ["no-vision-a", "no-vision-b", "no-vision-c"],
  });
  try {
    await settle();
    assert.equal(h.reads, 1);
    assert.deepEqual(h.cancelled, [original.key], "a later refusal would cancel a new send");
    assert.deepEqual(h.pending(original.key), []);
    assert.equal(h.render(), false, "the send gate must reopen");
  } finally {
    h.cleanup();
  }
});

test("OpenDocument: an image the chat cannot take does not lose a later document", async () => {
  const h = harness("OpenDocument", "no delay", {
    names: ["no-vision-a", "notes.txt"],
  });
  try {
    await settle();
    assert.deepEqual(h.attached.map(({ name }) => name), ["notes.txt"]);
  } finally {
    h.cleanup();
  }
});

for (const kind of ["Image", "OpenDocument", "Audio", "Video"] as const) {
  test(`${kind} finishes importing when the same temporary chat is saved to history`, async () => {
    const h = harness(kind, "native read", { temporary: true });
    try {
      await h.suspended;
      h.saveToHistory();
      await h.finishRead();
      assert.deepEqual([h.attached.map(({ key }) => key), h.cancelled], [[original.key], []]);
    } finally {
      h.cleanup();
    }
  });
  test(`${kind} dropped on a temporary chat that was saved waits for it while New chat is open`, async () => {
    const h = harness(kind, "native read", { temporary: true });
    try {
      await h.suspended;
      h.saveToHistory();
      h.mount({ key: "single:next", runtimeId: "next" });
      await h.finishRead();
      assert.deepEqual(h.attached, []);
      h.mount(original);
      await settle();
      assert.deepEqual(h.attached.map(({ key }) => key), [original.key]);
    } finally {
      h.cleanup();
    }
  });
  for (const stage of ["native read", "adapter add"] as const)
    test(`${kind} dropped on a temporary chat does not land in the ordinary one that follows during ${stage}`, async () => {
      const h = harness(kind, stage, { temporary: true, names: ["first", "second"] });
      try {
        await h.suspended;
        h.turnTemporaryOff();
        await h.finishRead();
        assert.deepEqual([h.attached, h.pending(original.key), h.cancelled], [[], [], [original.key]]);
        assert.equal(h.reads, 1);
      } finally {
        h.cleanup();
      }
    });
}
