// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Backend modules are stubbed to throw so a delete without remoteId cannot hit them silently.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import type { ExportedMessageRepository } from "@assistant-ui/react";

// The resolver adds vite's extensionless resolution and stubs the chat api and history storage.
register("./helpers/delete-thread-message-resolver.mjs", import.meta.url);

const { deleteThreadMessage } = await import(
  "../src/features/chat/utils/delete-thread-message.ts"
);

type Role = "user" | "assistant";

function message(id: string, role: Role) {
  return {
    id,
    role,
    content: [{ type: "text" as const, text: `text-${id}` }],
    createdAt: new Date(0),
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {},
    },
    ...(role === "user"
      ? { attachments: [] }
      : { status: { type: "complete" as const, reason: "stop" as const } }),
  };
}

function linear(pairs: number): ExportedMessageRepository {
  const messages: {
    parentId: string | null;
    message: ReturnType<typeof message>;
  }[] = [];
  let parentId: string | null = null;
  for (let i = 1; i <= pairs; i++) {
    messages.push({ parentId, message: message(`u${i}`, "user") });
    parentId = `u${i}`;
    messages.push({ parentId, message: message(`a${i}`, "assistant") });
    parentId = `a${i}`;
  }
  return { headId: parentId, messages } as ExportedMessageRepository;
}

function threadOver(exported: ExportedMessageRepository) {
  let imported: ExportedMessageRepository | null = null;
  return {
    thread: {
      export: () => exported,
      import: (data: ExportedMessageRepository) => {
        imported = data;
      },
    },
    result: () => imported,
  };
}

function idsOf(repo: ExportedMessageRepository | null): string[] {
  return (repo?.messages ?? []).map(({ message: m }) => m.id);
}

function parentOf(
  repo: ExportedMessageRepository | null,
  id: string,
): string | null | undefined {
  return repo?.messages.find(({ message: m }) => m.id === id)?.parentId;
}

function headOf(
  repo: ExportedMessageRepository | null,
): string | null | undefined {
  return repo?.headId;
}

function regenerated(): ExportedMessageRepository {
  return {
    headId: "a1b",
    messages: [
      { parentId: null, message: message("u1", "user") },
      { parentId: "u1", message: message("a1a", "assistant") },
      { parentId: "u1", message: message("a1b", "assistant") },
    ],
  } as ExportedMessageRepository;
}

test("deleting the only message empties the thread", async () => {
  const t = threadOver({
    headId: "u1",
    messages: [{ parentId: null, message: message("u1", "user") }],
  } as ExportedMessageRepository);
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "u1",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), []);
});

test("deleting a prompt takes its reply with it and leaves the rest in order", async () => {
  const t = threadOver(linear(4));
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "u3",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), ["u1", "a1", "u2", "a2", "u4", "a4"]);
});

test("the survivors are relinked onto the deleted prompt's parent", async () => {
  const t = threadOver(linear(4));
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "u3",
    remoteId: undefined,
  });
  assert.equal(parentOf(t.result(), "u4"), "a2");
  for (const { parentId, message: m } of t.result()?.messages ?? []) {
    if (parentId !== null) {
      assert.ok(
        idsOf(t.result()).includes(parentId),
        `${m.id} points at missing parent ${parentId}`,
      );
    }
  }
});

test("deleting the first prompt cascades and leaves no dangling root", async () => {
  const t = threadOver(linear(3));
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "u1",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), ["u2", "a2", "u3", "a3"]);
  assert.equal(parentOf(t.result(), "u2"), null);
});

test("deleting the last message removes exactly that one", async () => {
  const t = threadOver(linear(3));
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "a3",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), ["u1", "a1", "u2", "a2", "u3"]);
});

test("deleting an assistant reply does NOT cascade to its prompt", async () => {
  const t = threadOver(linear(3));
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "a2",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), ["u1", "a1", "u2", "u3", "a3"]);
});

test("every reply on a branched prompt is cascaded, not just the visible one", async () => {
  const t = threadOver(regenerated());
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "u1",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), []);
});

test("nothing is imported when the id is not in the thread", async () => {
  const t = threadOver(linear(2));
  await assert.rejects(
    deleteThreadMessage({
      thread: t.thread,
      messageId: "nope",
      remoteId: undefined,
    }),
  );
  assert.equal(t.result(), null);
});

test("what is left is still pointed at by a head that exists", async () => {
  // import() passes headId to resetHead, which throws on an unknown id after the backend prune ran.
  for (const [exported, messageId] of [
    [linear(3), "a3"],
    [linear(3), "u1"],
    [linear(4), "u3"],
    [regenerated(), "a1b"],
  ] as const) {
    const t = threadOver(exported);
    await deleteThreadMessage({
      thread: t.thread,
      messageId,
      remoteId: undefined,
    });
    const head = headOf(t.result());
    assert.ok(
      idsOf(t.result()).some((id) => id === head),
      `head ${String(head)} is not a message in the thread after deleting ${messageId}`,
    );
  }

  const empty = threadOver({
    headId: "u1",
    messages: [{ parentId: null, message: message("u1", "user") }],
  } as ExportedMessageRepository);
  await deleteThreadMessage({
    thread: empty.thread,
    messageId: "u1",
    remoteId: undefined,
  });
  assert.equal(headOf(empty.result()), null);
});

test("deleting the shown reply falls back to the sibling it was regenerated from", async () => {
  const t = threadOver(regenerated());
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "a1b",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), ["u1", "a1a"]);
  assert.equal(headOf(t.result()), "a1a");
});

test("deleting a hidden branch leaves the shown message shown", async () => {
  const t = threadOver({
    headId: "a2",
    messages: [
      { parentId: null, message: message("u1", "user") },
      { parentId: "u1", message: message("a1a", "assistant") },
      { parentId: "u1", message: message("a1b", "assistant") },
      { parentId: "a1a", message: message("u2", "user") },
      { parentId: "u2", message: message("a2", "assistant") },
    ],
  } as ExportedMessageRepository);
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "a1b",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), ["u1", "a1a", "u2", "a2"]);
  assert.equal(headOf(t.result()), "a2");
});

function toolStep(id: string) {
  return {
    ...message(id, "assistant"),
    content: [
      {
        type: "tool-call" as const,
        toolCallId: id,
        toolName: "search",
        args: {},
        argsText: "{}",
        result: "found",
      },
    ],
  };
}

test("deleting an imported question takes all search replies and preserves edits and later turns", async () => {
  const t = threadOver({
    headId: "a3",
    messages: [
      ...linear(1).messages,
      { parentId: "a1", message: message("u2", "user") },
      { parentId: "u2", message: toolStep("search1") },
      { parentId: "search1", message: toolStep("search2") },
      { parentId: "search2", message: message("a2", "assistant") },
      { parentId: "a2", message: message("u3", "user") },
      { parentId: "u3", message: message("a3", "assistant") },
      { parentId: "u2", message: toolStep("retry") },
      { parentId: "retry", message: message("alternate", "assistant") },
      { parentId: "u2", message: message("plain", "assistant") },
      { parentId: "a1", message: message("edit", "user") },
    ],
  } as ExportedMessageRepository);
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "u2",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()).sort(), ["a1", "a3", "edit", "u1", "u3"]);
  assert.equal(parentOf(t.result(), "u3"), "a1");
  assert.equal(parentOf(t.result(), "edit"), "a1");
  assert.equal(headOf(t.result()), "a3");
});

test("a reply split into several messages goes up to the next user or system message", async () => {
  for (const boundary of [
    message("next", "user"),
    { ...message("system", "assistant"), role: "system" },
  ]) {
    const t = threadOver({
      headId: "other",
      messages: [
        { parentId: null, message: message("u1", "user") },
        { parentId: "u1", message: message("Let me look.", "assistant") },
        { parentId: "Let me look.", message: toolStep("read") },
        { parentId: "read", message: message("One more page.", "assistant") },
        { parentId: "One more page.", message: toolStep("read2") },
        { parentId: "read2", message: message("answer", "assistant") },
        { parentId: "answer", message: boundary },
        { parentId: boundary.id, message: message("other", "assistant") },
      ],
    } as ExportedMessageRepository);
    await deleteThreadMessage({
      thread: t.thread,
      messageId: "u1",
      remoteId: undefined,
    });
    assert.deepEqual(idsOf(t.result()), [boundary.id, "other"]);
    assert.equal(parentOf(t.result(), boundary.id), null);
    assert.equal(headOf(t.result()), "other");
  }
});

function lastSearch(): ExportedMessageRepository {
  return {
    headId: "a2",
    messages: [
      ...linear(1).messages,
      { parentId: "a1", message: message("u2", "user") },
      { parentId: "u2", message: toolStep("search") },
      { parentId: "search", message: message("a2", "assistant") },
    ],
  } as ExportedMessageRepository;
}

test("deleting a single assistant step preserves the rest of the reply", async () => {
  for (const messageId of ["search", "a2"]) {
    const t = threadOver(lastSearch());
    await deleteThreadMessage({
      thread: t.thread,
      messageId,
      remoteId: undefined,
    });
    const kept = messageId === "search" ? "a2" : "search";
    assert.deepEqual(idsOf(t.result()), ["u1", "a1", "u2", kept]);
    assert.equal(parentOf(t.result(), kept), "u2");
    assert.equal(headOf(t.result()), kept);
  }
});

test("deleting the last question stops playback only for removed messages", async () => {
  for (const speaking of ["a2", "search", "a1"]) {
    const t = threadOver(lastSearch());
    let stops = 0;
    await deleteThreadMessage({
      thread: t.thread,
      messageId: "u2",
      remoteId: undefined,
      speech: {
        messageId: speaking,
        stop: () => {
          stops++;
        },
      },
    });
    assert.equal(stops, speaking === "a1" ? 0 : 1);
    assert.deepEqual(idsOf(t.result()), ["u1", "a1"]);
    assert.equal(headOf(t.result()), "a1");
  }
});

test("duplicate reply ids in an export are deleted once without failing", async () => {
  const dup = message("a2", "assistant");
  const t = threadOver({
    headId: "a3",
    messages: [
      ...linear(1).messages,
      { parentId: "a1", message: message("u2", "user") },
      { parentId: "u2", message: toolStep("search") },
      { parentId: "search", message: dup },
      { parentId: "search", message: dup },
      { parentId: "a2", message: message("u3", "user") },
      { parentId: "u3", message: message("a3", "assistant") },
    ],
  } as ExportedMessageRepository);
  await deleteThreadMessage({
    thread: t.thread,
    messageId: "u2",
    remoteId: undefined,
  });
  assert.deepEqual(idsOf(t.result()), ["u1", "a1", "u3", "a3"]);
  assert.equal(parentOf(t.result(), "u3"), "a1");
  assert.equal(headOf(t.result()), "a3");
});
