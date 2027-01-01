// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  isOpenWebUIRecord,
  openWebUIRecordToConversation,
} from "../src/features/chat/utils/openwebui-import.ts";

type Part = { type: string; [key: string]: unknown };

function parts(conversation: { messages: { content: unknown }[] }, index: number): Part[] {
  return conversation.messages[index].content as Part[];
}

function text(conversation: { messages: { content: unknown }[] }, index: number): string {
  return parts(conversation, index)
    .filter((part) => part.type === "text")
    .map((part) => part.text as string)
    .join("\n");
}

function chatRecord(chat: Record<string, unknown>, outer: Record<string, unknown> = {}) {
  return { id: "rec", user_id: "u", title: "t", chat, created_at: 1_700_000_000, ...outer };
}

function recordOf(
  messages: Record<string, unknown>[],
  currentId: string | null,
  chat: Record<string, unknown> = {},
) {
  return chatRecord({ ...chat, history: historyOf(messages, currentId) });
}

function historyOf(messages: Record<string, unknown>[], currentId: string | null) {
  const map: Record<string, unknown> = {};
  for (const message of messages) map[message.id as string] = message;
  return { messages: map, currentId };
}

test("detection separates an Open WebUI record from the OpenAI and ShareGPT lines we already import", () => {
  assert.equal(isOpenWebUIRecord(recordOf([], null)), true);
  assert.equal(
    isOpenWebUIRecord({
      id: "c",
      title: "old",
      messages: [{ id: "m", role: "user", content: "hi", timestamp: 1 }],
    }),
    true,
  );
  assert.equal(
    isOpenWebUIRecord({ messages: [{ role: "user", content: "hi" }] }),
    false,
  );
  assert.equal(
    isOpenWebUIRecord({ conversations: [{ from: "human", value: "hi" }] }),
    false,
  );
  assert.equal(isOpenWebUIRecord(null), false);
});

test("the branch the user had open is imported last, so the thread reopens where they left it", () => {
  const record = recordOf(
    [
      { id: "u1", parentId: null, childrenIds: ["a1", "a2", "a3"], role: "user", content: "q", timestamp: 100 },
      { id: "a1", parentId: "u1", childrenIds: [], role: "assistant", content: "first", timestamp: 101 },
      { id: "a2", parentId: "u1", childrenIds: [], role: "assistant", content: "kept", timestamp: 102 },
      { id: "a3", parentId: "u1", childrenIds: [], role: "assistant", content: "third", timestamp: 103 },
    ],
    "a2",
    { title: "regens" },
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 4);
  assert.equal(text(conversation, 3), "kept");
  const userId = conversation.messages[0].id;
  assert.deepEqual(
    conversation.messages.slice(1).map((message) => message.parentId),
    [userId, userId, userId],
  );
  // Strictly increasing timestamps: studio sorts by createdAt, so equal stamps would reshuffle them.
  const stamps = conversation.messages.map((message) => message.createdAt);
  assert.deepEqual([...stamps].sort((a, b) => a - b), stamps);
  assert.equal(new Set(stamps).size, stamps.length);
  // Order-preserving timestamps are synthetic, so mark them estimated.
  assert.equal(conversation.messages[3].metadata?.createdAtEstimated, true);
});

test("a parent cycle and a dangling currentId are imported instead of hanging or dropping the chat", () => {
  const cycle = recordOf(
    [
      { id: "a", parentId: "b", childrenIds: ["b"], role: "user", content: "one", timestamp: 1 },
      { id: "b", parentId: "a", childrenIds: ["a"], role: "assistant", content: "two", timestamp: 2 },
    ],
    "b",
  );
  const fromCycle = openWebUIRecordToConversation(cycle, "fallback");
  assert.ok(fromCycle);
  assert.equal(fromCycle.messages.length, 2);

  const dangling = recordOf(
    [
      { id: "u", parentId: null, childrenIds: ["a"], role: "user", content: "q", timestamp: 1 },
      { id: "a", parentId: "u", childrenIds: [], role: "assistant", content: "a", timestamp: 2 },
    ],
    "does-not-exist",
  );
  const fromDangling = openWebUIRecordToConversation(dangling, "fallback");
  assert.ok(fromDangling);
  assert.equal(fromDangling.messages.length, 2);
});

test("a message whose parent was deleted becomes a root rather than vanishing", () => {
  const record = recordOf(
    [{ id: "orphan", parentId: "gone", childrenIds: [], role: "assistant", content: "kept", timestamp: 5 }],
    "orphan",
  );
  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 1);
  assert.equal(conversation.messages[0].parentId, null);
});

test("a turn that renders to nothing is dropped and its children relink to the surviving ancestor", () => {
  const record = recordOf(
    [
      { id: "u1", parentId: null, childrenIds: ["err"], role: "user", content: "q", timestamp: 1 },
      { id: "err", parentId: "u1", childrenIds: ["u2"], role: "assistant", content: "", error: { content: "boom" }, timestamp: 2 },
      { id: "u2", parentId: "err", childrenIds: [], role: "user", content: "retry", timestamp: 3 },
    ],
    "u2",
  );
  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 2);
  assert.equal(conversation.messages[1].parentId, conversation.messages[0].id);
});

test("older assistant turns keep their inlined tool call and reasoning as real parts", () => {
  const content =
    '<details type="reasoning" done="true" duration="7">\n<summary>Thought for 7 seconds</summary>\n> weighing options\n</details>\n' +
    '<details type="tool_calls" done="true" id="call_1" name="get_weather" arguments="{&quot;city&quot;: &quot;Lisbon&quot;}" result="{&quot;c&quot;: 21}">\n<summary>Tool Executed</summary>\n</details>\n' +
    "It is 21 degrees.";
  const record = recordOf(
    [{ id: "a", parentId: null, childrenIds: [], role: "assistant", content, timestamp: 1 }],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const [reasoning, toolCall, body] = parts(conversation, 0);
  assert.deepEqual(reasoning, { type: "reasoning", text: "weighing options" });
  assert.equal(toolCall.type, "tool-call");
  assert.equal(toolCall.toolCallId, "call_1");
  assert.equal(toolCall.toolName, "get_weather");
  assert.deepEqual(toolCall.args, { city: "Lisbon" });
  assert.deepEqual(toolCall.result, { c: 21 });
  assert.deepEqual(body, { type: "text", text: "It is 21 degrees." });
});

test("escaped thinking and doubly encoded tool arguments are decoded", () => {
  // As Open WebUI 0.7.2 stores them: html.escape("> ...") and html.escape(json.dumps(arguments)).
  const content =
    '<details type="reasoning" done="true" duration="2">\n<summary>Thought for 2 seconds</summary>\n' +
    "&gt; x &lt; 5 &amp;&amp; y\n&gt; \n&gt; List&lt;int&gt;\n</details>\n" +
    '<details type="tool_calls" done="true" id="c1" name="search" ' +
    'arguments="&quot;{\\&quot;count\\&quot;: 3}&quot;" result="&quot;ok&quot;">\n' +
    "<summary>Tool Executed</summary>\n</details>\nDone.";
  const conversation = openWebUIRecordToConversation(
    recordOf([{ id: "a", parentId: null, role: "assistant", content, timestamp: 1 }], "a"),
    "fallback",
  );
  assert.ok(conversation);
  const [reasoning, toolCall] = parts(conversation, 0);
  assert.equal(reasoning.text, "x < 5 && y\n\nList<int>");
  assert.deepEqual(toolCall.args, { count: 3 });
});

test("a tool result that contains a code fence is still lifted into a tool-call part", () => {
  const content =
    "Here is what the tool said.\n" +
    '<details type="tool_calls" done="true" id="call_7" name="run_python">\n' +
    "<summary>Tool Executed</summary>\n" +
    "```json\n{\"rows\": 3}\n```\n" +
    "</details>\n" +
    "So there are three rows.";
  const record = recordOf(
    [{ id: "a", parentId: null, childrenIds: [], role: "assistant", content, timestamp: 1 }],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const [before, toolCall, after] = parts(conversation, 0);
  assert.deepEqual(before, { type: "text", text: "Here is what the tool said." });
  assert.equal(toolCall.type, "tool-call");
  assert.equal(toolCall.toolName, "run_python");
  assert.ok(String(toolCall.result).includes('{"rows": 3}'));
  assert.deepEqual(after, { type: "text", text: "So there are three rows." });
  assert.ok(!text(conversation, 0).includes("<details"));
});

test("a details block quoted inside a code fence stays text, because the chat is about the markup", () => {
  const content =
    "Look at this:\n\n```html\n" +
    '<details type="tool_calls" done="true" name="not_a_call">\n<summary>example</summary>\n</details>\n' +
    "```\n\nThat is the markup.";
  const record = recordOf(
    [{ id: "a", parentId: null, childrenIds: [], role: "assistant", content, timestamp: 1 }],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.equal(parts(conversation, 0).every((part) => part.type === "text"), true);
  assert.ok(text(conversation, 0).includes('<details type="tool_calls"'));
  assert.ok(text(conversation, 0).includes("That is the markup."));
});

test("modern assistant turns rebuild their tool call from the output items, result included", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        childrenIds: [],
        role: "assistant",
        content: "Lisbon is sunny.",
        timestamp: 1,
        output: [
          { type: "reasoning", id: "rs_1", summary: [{ type: "output_text", text: "check the tool" }] },
          { type: "function_call", call_id: "call_9", name: "web_search", arguments: '{"query":"lisbon"}' },
          {
            type: "function_call_output",
            call_id: "call_9",
            output: [
              { type: "input_text", text: "sunny, 21C" },
              { type: "input_text", text: "windy" },
              { type: "input_image", image_url: "data:image/png;base64,AAAA" },
            ],
          },
          { type: "message", id: "msg_1", role: "assistant", content: [{ type: "output_text", text: "Lisbon is sunny." }] },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const [reasoning, toolCall, image, body] = parts(conversation, 0);
  assert.equal(reasoning.type, "reasoning");
  assert.equal(toolCall.type, "tool-call");
  assert.deepEqual(toolCall.args, { query: "lisbon" });
  assert.equal(toolCall.result, "sunny, 21C\nwindy");
  assert.deepEqual(image, { type: "image", image: "data:image/png;base64,AAAA" });
  assert.deepEqual(body, { type: "text", text: "Lisbon is sunny." });
  // `content` mirrors the final output message, so it must not be appended twice.
  assert.equal(parts(conversation, 0).filter((part) => part.type === "text").length, 1);
});

test("an inline image survives; a document keeps its name but not the text Open WebUI extracted", () => {
  const record = recordOf(
    [
      {
        id: "u",
        parentId: null,
        childrenIds: [],
        role: "user",
        content: "what is in these?",
        timestamp: 1,
        files: [
          { type: "image", url: "data:image/png;base64,IMG" },
          { type: "image", url: "/api/v1/files/abc" },
          {
            type: "file",
            id: "f1",
            name: "spec.pdf",
            url: "/api/v1/files/f1",
            file: { filename: "spec.pdf", data: { content: "SECRET EXTRACTED TEXT" } },
          },
        ],
      },
    ],
    "u",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const content = parts(conversation, 0);
  assert.deepEqual(
    content.filter((part) => part.type === "image"),
    [{ type: "image", image: "data:image/png;base64,IMG" }],
  );

  const attachments = conversation.messages[0]
    .attachments as unknown as Array<Record<string, unknown>>;
  assert.equal(attachments.length, 1);
  assert.equal(attachments[0].name, "spec.pdf");
  // Replaying the extracted text into attachment content would resend a whole PDF on the next turn.
  assert.deepEqual(attachments[0].content, []);
  assert.ok(!JSON.stringify(conversation.messages).includes("SECRET EXTRACTED TEXT"));
});

test("a chat with no history falls back to the flat active branch, and archived carries over", () => {
  const record = chatRecord(
    {
      title: "flat",
      messages: [
        { id: "m1", role: "user", content: "q", timestamp: 10 },
        { id: "m2", role: "assistant", content: "a", timestamp: 11 },
      ],
    },
    { archived: true },
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.title, "flat");
  assert.equal(conversation.archived, true);
  assert.equal(conversation.messages.length, 2);
  assert.equal(conversation.messages[1].parentId, conversation.messages[0].id);
});

test("an empty chat imports as nothing rather than as a blank thread", () => {
  assert.equal(openWebUIRecordToConversation(recordOf([], null), "x"), null);
  assert.equal(openWebUIRecordToConversation(chatRecord({}), "x"), null);
});

test("epoch seconds on the record and milliseconds on the blob both land in the same era", () => {
  const seconds = openWebUIRecordToConversation(
    chatRecord({ history: historyOf([{ id: "m", parentId: null, role: "user", content: "hi" }], "m") }, { created_at: 1_700_000_000 }),
    "x",
  );
  assert.ok(seconds);
  assert.equal(seconds.createdAt, 1_700_000_000_000);

  const millis = openWebUIRecordToConversation(
    {
      chat: {
        timestamp: 1_700_000_000_000,
        history: historyOf([{ id: "m", parentId: null, role: "user", content: "hi" }], "m"),
      },
    },
    "x",
  );
  assert.ok(millis);
  assert.equal(millis.createdAt, 1_700_000_000_000);
});

test("a tool result stored as a plain string is kept, not flattened to nothing", () => {
  // The Responses API allows `output` as a string or a content array.
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        childrenIds: [],
        role: "assistant",
        content: "Lisbon is sunny.",
        timestamp: 1,
        output: [
          { type: "function_call", call_id: "call_1", name: "web_search", arguments: '{"query":"lisbon"}' },
          { type: "function_call_output", call_id: "call_1", output: '{"temp":"21C"}' },
          { type: "message", id: "msg_1", role: "assistant", content: [{ type: "output_text", text: "Lisbon is sunny." }] },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const toolCall = parts(conversation, 0).find((part) => part.type === "tool-call");
  assert.ok(toolCall);
  assert.equal(toolCall.result, '{"temp":"21C"}');

  const orphan = openWebUIRecordToConversation(
    recordOf(
      [
        {
          id: "a",
          parentId: null,
          role: "assistant",
          timestamp: 1,
          output: [{ type: "function_call_output", call_id: "call_gone", output: "21C" }],
        },
      ],
      "a",
    ),
    "fallback",
  );
  assert.ok(orphan);
  assert.equal(text(orphan, 0), "21C");
});

test("a user turn that uploaded a file without typing survives, and keeps its descendants", () => {
  // Open WebUI sends an empty prompt with an upload, so upload-only turns are real.
  const record = recordOf(
    [
      {
        id: "u",
        parentId: null,
        childrenIds: ["a"],
        role: "user",
        content: "",
        timestamp: 1,
        files: [{ type: "file", id: "f1", name: "spec.pdf", url: "/api/v1/files/f1" }],
      },
      { id: "a", parentId: "u", childrenIds: [], role: "assistant", content: "It is a spec.", timestamp: 2 },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 2);
  const attachments = conversation.messages[0]
    .attachments as unknown as Array<Record<string, unknown>>;
  assert.equal(attachments[0].name, "spec.pdf");
  assert.equal(conversation.messages[1].parentId, conversation.messages[0].id);

  const failed = openWebUIRecordToConversation(
    chatRecord({
      history: historyOf([{ id: "u", parentId: null, role: "user", content: "", timestamp: 1 }], "u"),
    }),
    "fallback",
  );
  assert.equal(failed, null);
});

test("a chat thousands of messages deep converts instead of exhausting the call stack", () => {
  // A long chain would overflow a recursive walk and abort the export.
  const messages = Array.from({ length: 20_000 }, (_, index) => ({
    id: `m${index}`,
    parentId: index === 0 ? null : `m${index - 1}`,
    role: index % 2 === 0 ? "user" : "assistant",
    content: `turn ${index}`,
    timestamp: index + 1,
  }));
  const conversation = openWebUIRecordToConversation(
    recordOf(messages, "m19999"),
    "fallback",
  );
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 20_000);
  assert.equal(text(conversation, 0), "turn 0");
  assert.equal(text(conversation, 19_999), "turn 19999");
});

test("details markup a user typed stays text rather than becoming reasoning", () => {
  const typed =
    'Why does this render oddly?\n<details type="reasoning" done="true">\n<summary>Thought</summary>\n> a plan\n</details>';
  const conversation = openWebUIRecordToConversation(
    recordOf(
      [
        { id: "u", parentId: null, role: "user", content: typed, timestamp: 1 },
        { id: "a", parentId: "u", role: "assistant", content: typed, timestamp: 2 },
      ],
      "a",
    ),
    "fallback",
  );
  assert.ok(conversation);
  assert.deepEqual(parts(conversation, 0), [{ type: "text", text: typed }]);
  assert.equal(parts(conversation, 1).some((part) => part.type === "reasoning"), true);
});

test("a legacy flat chat drops repeated ids without rescanning what it already collected", () => {
  const flat = Array.from({ length: 20_000 }, (_, index) => ({
    id: `f${index % 19_000}`,
    role: index % 2 === 0 ? "user" : "assistant",
    content: `turn ${index}`,
    timestamp: index + 1,
  }));
  const conversation = openWebUIRecordToConversation(chatRecord({ messages: flat }), "fallback");
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 19_000);
  assert.equal(conversation.messages[1].parentId, conversation.messages[0].id);
});

test("a prompt keeps the whitespace it was written with", () => {
  // Leading indentation is a markdown code block, so trimming rewrites the prompt.
  const indented = "    const x = 1;\n    const y = 2;\n";
  const conversation = openWebUIRecordToConversation(
    recordOf(
      [{ id: "u", parentId: null, role: "user", content: indented, timestamp: 1 }],
      "u",
    ),
    "fallback",
  );
  assert.ok(conversation);
  assert.deepEqual(parts(conversation, 0), [{ type: "text", text: indented }]);
});

test("a legacy chat with no chat-level date is dated from its earliest message", () => {
  const bare = {
    title: "legacy",
    history: historyOf(
      [
        { id: "m1", parentId: null, role: "user", content: "q", timestamp: 1_600_000_000 },
        { id: "m2", parentId: "m1", role: "assistant", content: "a", timestamp: 1_600_000_060 },
      ],
      "m2",
    ),
  };

  const conversation = openWebUIRecordToConversation(bare, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.createdAt, 1_600_000_000_000);
  assert.equal(conversation.messages[0].createdAt, 1_600_000_000_000);
  assert.equal(conversation.messages[1].createdAt, 1_600_000_060_000);
});

test("the assistant answer survives next to a tool result no call in this turn matched", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content: "It is sunny in Lisbon.",
        output: [{ type: "function_call_output", call_id: "call_earlier", output: "sunny, 21C" }],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.ok(text(conversation, 0).includes("sunny, 21C"));
  assert.ok(text(conversation, 0).includes("It is sunny in Lisbon."));
});

test("an updated-only chat is still dated from its first message, not its last edit", () => {
  const bare = {
    updated_at: 1_600_100_000,
    history: historyOf(
      [
        { id: "m1", parentId: null, role: "user", content: "q", timestamp: 1_600_000_000 },
        { id: "m2", parentId: "m1", role: "assistant", content: "a", timestamp: 1_600_000_060 },
      ],
      "m2",
    ),
  };

  const conversation = openWebUIRecordToConversation(bare, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.createdAt, 1_600_000_000_000);
  assert.equal(conversation.messages[1].createdAt, 1_600_000_060_000);
});

test("a timestamped OpenAI conversation is not mistaken for an Open WebUI chat", () => {
  // `timestamp` alone is generic; routing this record here would drop tool_calls.
  const oaiToolConversation = {
    messages: [
      { role: "user", content: "weather?", timestamp: 1 },
      { role: "assistant", content: "", tool_calls: [{ id: "c1", function: { name: "w", arguments: "{}" } }], timestamp: 2 },
      { role: "tool", tool_call_id: "c1", content: "21C", timestamp: 3 },
    ],
  };
  assert.equal(isOpenWebUIRecord(oaiToolConversation), false);
  assert.equal(
    isOpenWebUIRecord({
      messages: oaiToolConversation.messages.map((message, index) => ({ ...message, id: `m${index}` })),
    }),
    false,
  );
  assert.equal(
    isOpenWebUIRecord({
      messages: [{ role: "user", content: "hi", parentId: null, childrenIds: [], timestamp: 1 }],
    }),
    true,
  );
});

test("a timestamped legacy function-call conversation is not mistaken for an Open WebUI chat", () => {
  assert.equal(
    isOpenWebUIRecord({
      messages: [
        { role: "user", content: "weather?", timestamp: 1 },
        { role: "assistant", content: "", function_call: { name: "w", arguments: "{}" }, timestamp: 2 },
        { role: "function", name: "w", content: "21C", timestamp: 3 },
      ],
    }),
    false,
  );
});

test("a generated image comes over as an image, not as a dropped output item", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content: "Here it is.",
        output: [
          { type: "image_generation_call", id: "img_1", result: "AAAA", output_format: "png" },
          { type: "message", id: "msg_1", role: "assistant", content: [{ type: "output_text", text: "Here it is." }] },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.deepEqual(
    parts(conversation, 0).filter((part) => part.type === "image"),
    [{ type: "image", image: "data:image/png;base64,AAAA" }],
  );
});

test("a plain details block the model wrote keeps its markup", () => {
  const answer = "Here:\n<details><summary>Spoiler</summary>secret</details>\nDone.";
  const conversation = openWebUIRecordToConversation(
    recordOf(
      [{ id: "a", parentId: null, role: "assistant", content: answer, timestamp: 1 }],
      "a",
    ),
    "fallback",
  );
  assert.ok(conversation);
  assert.ok(text(conversation, 0).includes("<summary>Spoiler</summary>"));
  assert.ok(text(conversation, 0).includes("Done."));
});

test("an empty history map falls back to the flat branch instead of dropping the chat", () => {
  for (const messages of [{}, { m1: "not an object" }]) {
    const conversation = openWebUIRecordToConversation(
      chatRecord({
        history: { messages, currentId: "m1" },
        messages: [
          { id: "m1", role: "user", content: "q", timestamp: 1 },
          { id: "m2", role: "assistant", content: "a", timestamp: 2 },
        ],
      }),
      "fallback",
    );
    assert.ok(conversation);
    assert.equal(conversation.messages.length, 2);
    assert.equal(conversation.messages[1].parentId, conversation.messages[0].id);
  }
});

test("built-in Responses tools import as tool parts rather than disappearing", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content: "Lisbon is sunny.",
        output: [
          {
            type: "web_search_call",
            id: "ws_1",
            status: "completed",
            action: { type: "search", query: "lisbon weather" },
          },
          { type: "shell_call", call_id: "sh_1", action: { type: "exec", commands: ["ls -la"] } },
          { type: "shell_call_output", call_id: "sh_1", output: "total 0" },
          { type: "message", id: "msg_1", role: "assistant", content: [{ type: "output_text", text: "Lisbon is sunny." }] },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const calls = parts(conversation, 0).filter((part) => part.type === "tool-call");
  assert.deepEqual(
    calls.map((call) => call.toolName),
    ["web_search", "code_execution"],
  );
  assert.deepEqual(calls[0].args, { type: "search", query: "lisbon weather", _server_tool: true });
  assert.deepEqual(calls[1].args, { kind: "bash", command: "ls -la", _server_tool: true });
  assert.equal(calls[1].result, "total 0");
});

test("non-function call items keep their name, arguments and result", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content: "done",
        output: [
          {
            type: "mcp_call",
            id: "mcp_1",
            name: "read_file",
            server_label: "filesystem",
            arguments: '{"path":"/tmp/notes.txt"}',
            output: "file contents",
            status: "completed",
          },
          {
            type: "code_interpreter_call",
            id: "ci_1",
            code: "print(2 + 2)",
            container_id: "cnt_1",
            status: "completed",
          },
          { type: "message", id: "msg_1", role: "assistant", content: [{ type: "output_text", text: "done" }] },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const calls = parts(conversation, 0).filter((part) => part.type === "tool-call");
  assert.equal(calls[0].toolName, "filesystem__read_file");
  assert.deepEqual(calls[0].args, { path: "/tmp/notes.txt", _server_tool: true });
  assert.equal(calls[0].result, "file contents");
  assert.equal(calls[1].toolName, "code_execution");
  assert.deepEqual(calls[1].args, { command: "print(2 + 2)", _server_tool: true });
});

test("builtin calls keep inline outputs and results arrays", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content: "done",
        output: [
          {
            type: "code_interpreter_call",
            id: "ci_1",
            code: "print(2 + 2)",
            outputs: [{ type: "logs", logs: "4" }],
            status: "completed",
          },
          {
            type: "file_search_call",
            id: "fs_1",
            queries: ["revenue"],
            results: [{ file_id: "f1", filename: "q3.pdf", score: 0.9, text: "rev" }],
            status: "completed",
          },
          {
            type: "local_shell_call",
            id: "ls_1",
            action: { type: "exec", command: ["ls", "-la"] },
            status: "in_progress",
          },
          { type: "web_search_call", id: "ws_1", action: { type: "search", query: "cats" } },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const calls = parts(conversation, 0).filter((part) => part.type === "tool-call");
  assert.deepEqual(calls[0].result, [{ type: "logs", logs: "4" }]);
  assert.deepEqual(calls[1].result, [
    { file_id: "f1", filename: "q3.pdf", score: 0.9, text: "rev" },
  ]);
  // Client-run calls keep no status-based result and no hosted marker; hosted calls default to completed.
  assert.equal(calls[2].result, undefined);
  assert.equal((calls[2].args as Record<string, unknown>)._server_tool, undefined);
  assert.equal(calls[3].result, "completed");
  assert.equal((calls[3].args as Record<string, unknown>)._server_tool, true);
});

test("a multimodal turn keeps its text and image when detection routes it here", () => {
  // Chat Completions records with id and timestamp also match isOpenWebUIRecord.
  const record = {
    title: "vision",
    messages: [
      {
        id: "1",
        role: "user",
        timestamp: 1_700_000_000,
        content: [
          { type: "text", text: "what is this" },
          { type: "image_url", image_url: { url: "data:image/png;base64,AAA" } },
        ],
      },
      { id: "2", role: "assistant", timestamp: 1_700_000_001, content: "a cat" },
    ],
  };

  assert.equal(isOpenWebUIRecord(record), true);
  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 2);
  assert.equal(text(conversation, 0), "what is this");
  assert.deepEqual(
    parts(conversation, 0).map((part) => part.type),
    ["text", "image"],
  );
  assert.equal(parts(conversation, 0)[1].image, "data:image/png;base64,AAA");
  assert.equal(text(conversation, 1), "a cat");
});

test("hex and decimal character references in details attributes are decoded", () => {
  // Open WebUI decodes with full html-entities, so &#x27; and &#39; both appear.
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content:
          '<details type="tool_calls" done="true" id="c1" name="ask" ' +
          'arguments="{&quot;q&quot;: &quot;it&#x27;s ok&quot;}" ' +
          'result="{&quot;a&quot;: &quot;it&#39;s done&quot;}">\n' +
          "<summary>Tool executed</summary>\n</details>\nfinished",
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const call = parts(conversation, 0).find((part) => part.type === "tool-call");
  assert.ok(call);
  assert.deepEqual(call.args, { q: "it's ok" });
  assert.deepEqual(call.result, { a: "it's done" });
});

test("a doubly escaped ampersand survives one decoding pass as literal text", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content:
          '<details type="tool_calls" done="true" id="c" name="n" ' +
          'arguments="{&quot;raw&quot;: &quot;&amp;#39;&quot;}">\n</details>',
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const call = parts(conversation, 0).find((part) => part.type === "tool-call");
  assert.ok(call);
  assert.deepEqual(call.args, { raw: "&#39;" });
});

test("an out of range timestamp is discarded rather than freezing the clock", () => {
  // Past 2^53 `previousTs + 1` stops advancing, breaking order.
  for (const stamp of [1e16, 1.7e18, Number.MAX_VALUE]) {
    const record = recordOf(
      [
        { id: "u", parentId: null, role: "user", content: "q", timestamp: stamp },
        { id: "a1", parentId: "u", role: "assistant", content: "one", timestamp: 0 },
        { id: "a2", parentId: "a1", role: "user", content: "two", timestamp: 0 },
        { id: "a3", parentId: "a2", role: "assistant", content: "three", timestamp: 0 },
      ],
      "a3",
    );

    const conversation = openWebUIRecordToConversation(record, "fallback");
    assert.ok(conversation);
    const stamps = conversation.messages.map((message) => message.createdAt);
    assert.equal(new Set(stamps).size, stamps.length, `duplicate stamps for ${stamp}`);
    for (let i = 1; i < stamps.length; i++) {
      assert.ok(stamps[i] > stamps[i - 1], `not increasing for ${stamp}`);
    }
    const last = stamps[stamps.length - 1];
    assert.ok(
      Number.isSafeInteger(last) && last <= 8.64e15,
      `outside Date's range for ${stamp}`,
    );
  }

  const ok = recordOf(
    [{ id: "u", parentId: null, role: "user", content: "q", timestamp: 1_700_000_000 }],
    "u",
  );
  const inRange = openWebUIRecordToConversation(ok, "f");
  assert.ok(inRange);
  assert.equal(inRange.messages[0].createdAt, 1_700_000_000_000);
});

test("a generated image given as a url is not wrapped into a broken data url", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        content: "",
        timestamp: 1,
        output: [
          { type: "image_generation_call", result: "https://example.com/a.png" },
          { type: "message", content: [{ type: "output_text", text: "there" }] },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const image = parts(conversation, 0).find((part) => part.type === "image");
  assert.ok(image);
  assert.equal(image.image, "https://example.com/a.png");
});

test("malformed tool arguments stay readable instead of posing as an args object", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content:
          '<details type="tool_calls" done="true" id="c" name="n" arguments="not json">\n</details>',
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const call = parts(conversation, 0).find((part) => part.type === "tool-call");
  assert.ok(call);
  assert.equal(typeof call.args, "object");
  assert.deepEqual(call.args, { arguments: "not json" });
});

test("a tool that returned only images carries no empty result body", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        content: "",
        timestamp: 1,
        output: [
          { type: "function_call", call_id: "c1", name: "plot", arguments: "{}" },
          {
            type: "function_call_output",
            call_id: "c1",
            output: [{ type: "input_image", image_url: "data:image/png;base64,BBB" }],
          },
          { type: "message", content: [{ type: "output_text", text: "done" }] },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const call = parts(conversation, 0).find((part) => part.type === "tool-call");
  assert.ok(call);
  assert.equal(call.result, undefined);
  assert.ok(parts(conversation, 0).some((part) => part.type === "image"));
});

test("a tool result keeps its text under any of the three part names, and portable image urls", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        output: [
          { type: "function_call", call_id: "c1", name: "lookup", arguments: "{}" },
          {
            type: "function_call_output",
            call_id: "c1",
            output: [
              { type: "output_text", text: "first" },
              { type: "text", text: " second" },
              { type: "input_text", text: " third" },
              { type: "input_image", image_url: "https://example.com/chart.png" },
              { type: "input_image", image_url: "/api/v1/files/local-only" },
            ],
          },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const [call] = parts(conversation, 0).filter((part) => part.type === "tool-call");
  assert.equal(call.result, "first\n second\n third");
  assert.deepEqual(
    parts(conversation, 0).filter((part) => part.type === "image"),
    [{ type: "image", image: "https://example.com/chart.png" }],
  );
});

test("details markup inside a fence that was never closed stays code", () => {
  const cut =
    'Like this:\n```markdown\n<details type="reasoning" done="true">\n<summary>Thought</summary>\n> not mine\n</details>\n';
  const conversation = openWebUIRecordToConversation(
    recordOf(
      [{ id: "a", parentId: null, role: "assistant", content: cut, timestamp: 1 }],
      "a",
    ),
    "fallback",
  );
  assert.ok(conversation);
  assert.equal(parts(conversation, 0).some((part) => part.type === "reasoning"), false);
  assert.ok(text(conversation, 0).includes('<details type="reasoning"'));
});

test("a disconnected cycle does not displace the branch the user had open", () => {
  const record = recordOf(
    [
      { id: "u", parentId: null, role: "user", content: "question", timestamp: 1 },
      { id: "a", parentId: "u", role: "assistant", content: "the answer", timestamp: 2 },
      { id: "c1", parentId: "c2", role: "user", content: "orphaned one", timestamp: 3 },
      { id: "c2", parentId: "c1", role: "assistant", content: "orphaned two", timestamp: 4 },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 4);
  // Unsloth reopens on the last message, so it has to be the selected branch.
  assert.equal(text(conversation, conversation.messages.length - 1), "the answer");
});

test("a stray inline fence does not swallow the tool calls after it", () => {
  // Fences open only at line start; a mid-line ``` must not swallow the message.
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content:
          "let me compute ```\n" +
          '<details type="tool_calls" done="true" id="c1" name="calculator" ' +
          'arguments="{}" result="7">\n<summary>Tool Executed</summary>\n</details>\n' +
          "the answer is 7",
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const call = parts(conversation, 0).find((part) => part.type === "tool-call");
  assert.ok(call, "the tool call was swallowed by the stray fence");
  assert.equal(call.toolName, "calculator");
  assert.equal(call.result, 7);
});

test("a reasoning block quoting one backtick run keeps the next tool call", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content:
          '<details type="reasoning" done="true">\n<summary>Thought</summary>\n' +
          "> the user asked about ```\n</details>\n" +
          '<details type="tool_calls" done="true" id="c9" name="real_tool" ' +
          'arguments="{}" result="42">\n<summary>Tool Executed</summary>\n</details>\n' +
          "final answer",
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.deepEqual(
    parts(conversation, 0).map((part) => part.type),
    ["reasoning", "tool-call", "text"],
  );
});

test("reasoning survives an empty summary next to populated content", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        output: [
          { type: "reasoning", id: "rs_1", summary: [], content: [{ type: "reasoning_text", text: "weighed it up" }] },
          { type: "message", id: "msg_1", role: "assistant", content: [{ type: "output_text", text: "Done." }] },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  assert.deepEqual(
    parts(conversation, 0).filter((part) => part.type === "reasoning"),
    [{ type: "reasoning", text: "weighed it up" }],
  );
  const both = openWebUIRecordToConversation(
    recordOf(
      [
        {
          id: "a",
          parentId: null,
          role: "assistant",
          timestamp: 1,
          output: [
            { type: "reasoning", summary: [{ type: "summary_text", text: "the summary" }], content: [{ type: "reasoning_text", text: "the raw trace" }] },
          ],
        },
      ],
      "a",
    ),
    "fallback",
  );
  assert.ok(both);
  assert.deepEqual(parts(both, 0), [{ type: "reasoning", text: "the summary" }]);
});

test("missing send times are distinguished from real Open WebUI timestamps", () => {
  const conversation = openWebUIRecordToConversation(recordOf([
    { id: "u", role: "user", content: "unknown", parentId: null },
    { id: "a", role: "assistant", content: "known", parentId: "u", timestamp: 1_700_000_100 },
  ], "a"), "Imported");
  assert.ok(conversation);
  assert.equal(conversation.messages[0].metadata?.createdAtEstimated, true);
  assert.notEqual(conversation.messages[1].metadata?.createdAtEstimated, true);
});

const qwenAnswer = (content_list: unknown[], fields: Record<string, unknown> = {}) =>
  openWebUIRecordToConversation(
    recordOf(
      [
        { id: "u", parentId: null, childrenIds: ["a"], role: "user", content: "Which shop?", timestamp: 1 },
        { id: "a", parentId: "u", childrenIds: [], role: "assistant", content: "", content_list, timestamp: 2, ...fields },
      ],
      "a",
    ),
    "fallback",
  );

const qwenSummary = (titles: string[], thoughts: string[]) => ({
  phase: "thinking_summary",
  content: "",
  extra: { summary_title: { content: titles }, summary_thought: { content: thoughts } },
});

test("a Qwen Chat answer keeps its thinking and its text, in order", () => {
  const conversation = qwenAnswer([
    qwenSummary(["Compare prices", "Check stock"], ["Two shops sell it.", "Both have it."]),
    {
      phase: "web_search",
      role: "function",
      content: "",
      extra: { web_search_info: [{ title: "SEARCHOUTPUT", url: "https://a.example", snippet: "SEARCHOUTPUT" }] },
    },
    { phase: "code_interpreter", role: "function", content: "CODEOUTPUT", extra: { tool_result: "CODEOUTPUT" } },
    { phase: "think", content: "Corner is cheaper.", extra: null },
    { phase: "answer", content: "Corner Books.", extra: null },
    { phase: "answer", content: "It costs 12 euros.", extra: null },
  ]);
  assert.ok(conversation);
  assert.equal(conversation.messages.length, 2);
  assert.deepEqual(parts(conversation, 1), [
    { type: "reasoning", text: "Compare prices\n\nTwo shops sell it.\n\nCheck stock\n\nBoth have it." },
    { type: "reasoning", text: "Corner is cheaper." },
    { type: "text", text: "Corner Books.\n\nIt costs 12 euros." },
  ]);
});

test("a Qwen Chat message with its own content is read from it, and one with nothing is dropped", () => {
  const list = [{ phase: "image_gen", content: "https://cdn.example/1.png" }, { phase: "answer", content: "twice" }];
  const conversation = qwenAnswer(list, { content: "https://cdn.example/1.png" });
  assert.ok(conversation);
  assert.deepEqual(parts(conversation, 1), [{ type: "text", text: "https://cdn.example/1.png" }]);
  assert.equal(qwenAnswer([{ phase: "answer", content: "" }, qwenSummary([], [])])?.messages.length, 1);
});

test("hosted calls replay cannot strip get no made-up result", () => {
  const record = recordOf(
    [
      {
        id: "a",
        parentId: null,
        role: "assistant",
        timestamp: 1,
        content: "done",
        output: [
          { type: "file_search_call", id: "fs_1", queries: ["revenue"], status: "completed" },
          { type: "mcp_call", id: "mcp_1", name: "read_file", server_label: "fs", arguments: "{}", status: "completed" },
          { type: "web_search_call", id: "ws_1", action: { type: "search", query: "cats" }, status: "completed" },
        ],
      },
    ],
    "a",
  );

  const conversation = openWebUIRecordToConversation(record, "fallback");
  assert.ok(conversation);
  const calls = parts(conversation, 0).filter((part) => part.type === "tool-call");
  assert.deepEqual(
    calls.map((call) => [call.toolName, call.result]),
    [
      ["file_search", undefined],
      ["fs__read_file", undefined],
      ["web_search", "completed"],
    ],
  );
});

const answerWith = (fields: Record<string, unknown>) => {
  const conversation = openWebUIRecordToConversation(
    recordOf(
      [
        { id: "u", parentId: null, childrenIds: ["a"], role: "user", content: "Which shop?", timestamp: 1 },
        { id: "a", parentId: "u", childrenIds: [], role: "assistant", timestamp: 2, ...fields },
      ],
      "a",
    ),
    "fallback",
  );
  assert.ok(conversation);
  return parts(conversation, 1);
};

const webSource = (...urls: string[]) => ({
  source: { name: "search", type: "web_search" },
  document: urls.map(() => "text"),
  metadata: urls.map((source) => ({ source })),
});

test("the numbers in a web answer link to the sources Open WebUI shows for them", () => {
  const sources = [
    webSource("https://a.example/1", "https://b.example/2", "https://a.example/1"),
    { source: { id: "file-1", name: "notes.pdf" }, document: ["x"], metadata: [{ source: "notes.pdf" }] },
    { source: { name: "Tool page", url: "https://c.example/4" }, document: ["x"], metadata: [{ source: "Tool page" }] },
  ];
  const content = "Corner [1][2], see [1, 3] and [4#2]. `row[1]` and ``row[1]`` stay, so do [7] and [1](https://own.example).\n\n```\nrow[2]\n```";
  const linked =
    "Corner [[1]](<https://a.example/1>)[[2]](<https://b.example/2>), see [[1]](<https://a.example/1>)[3] and [[4]](<https://c.example/4>). `row[1]` and ``row[1]`` stay, so do [7] and [1](https://own.example).\n\n```\nrow[2]\n```";
  assert.deepEqual(answerWith({ content, sources }), [{ type: "text", text: linked }]);
  assert.deepEqual(answerWith({ content, citations: sources }), [{ type: "text", text: linked }]);
  assert.deepEqual(
    answerWith({ content: "", sources, output: [{ type: "message", content: [{ type: "output_text", text: content }] }] }),
    [{ type: "text", text: linked }],
  );
});

test("a source only a tool call names is still listed under the answer", () => {
  const output = [
    { type: "function_call", call_id: "c", name: "fetch_url", arguments: '{"url":"https://a.example/1"}' },
    { type: "message", content: [{ type: "output_text", text: "Corner." }] },
  ];
  assert.deepEqual(answerWith({ content: "", output, sources: [webSource("https://a.example/1")] }).at(-1), {
    type: "text", text: "Corner.\n\n([a.example](<https://a.example/1>))",
  });
});

test("source numbers inside formulas and link addresses are left alone", () => {
  const sources = [webSource("https://a.example/1")];
  const kept = "$a[1]$, $2x[1] + 3$, $1/2 a[1]$, \\(b[1]\\), $$\nc[1]\n$$ and [API](https://docs.example/?v[1]=a_(b)) cost $5 ";
  assert.deepEqual(answerWith({ content: `${kept}[1] or $6.`, sources }), [
    { type: "text", text: `${kept}[[1]](<https://a.example/1>) or $6.` },
  ]);
  assert.deepEqual(answerWith({ content: "From $5[1] to $1.5M [1] or 10$.", sources }), [
    { type: "text", text: "From $5[[1]](<https://a.example/1>) to $1.5M [[1]](<https://a.example/1>) or 10$." },
  ]);
  const two = [webSource("https://a.example/1"), webSource("https://a.example/2")];
  assert.deepEqual(answerWith({ content: "It was $5 [1] and $6 [2].", sources: two }), [
    { type: "text", text: "It was $5 [[1]](<https://a.example/1>) and $6 [[2]](<https://a.example/2>)." },
  ]);
});

test("a closed code block after some words does not hide what follows it", () => {
  const sources = [webSource("https://a.example/1")];
  const code = "Run this:\n```py\nrow[1]\n```\n";
  assert.deepEqual(answerWith({ content: `${code}It works [1].\n\n~~~\nrow[1]`, sources }), [
    { type: "text", text: `${code}It works [[1]](<https://a.example/1>).\n\n~~~\nrow[1]` },
  ]);
  const quoted = ["```js\nconst fence = '```';\nrow[1]\n```", "````md\n```\nrow[1]\n```\nrow[1]\n````", "- ```py\n  row[1]\n  ```", "> ```py\n> row[1]\n> ```"];
  for (const block of quoted) {
    assert.deepEqual(answerWith({ content: `So:\n${block}\nIt works [1].`, sources }), [
      { type: "text", text: `So:\n${block}\nIt works [[1]](<https://a.example/1>).` },
    ]);
  }
  const thought = '<details type="reasoning"><summary>Thought</summary>\n> Hm.\n</details>';
  assert.deepEqual(answerWith({ content: `${code}${thought}\nDone.` }), [
    { type: "text", text: code.trim() },
    { type: "reasoning", text: "Hm." },
    { type: "text", text: "Done." },
  ]);
});

test("a source number inside a bare address is part of it", () => {
  const sources = [webSource("https://a.example/1")];
  const kept = "<https://api.example/?v[1]> and https://api.example/?v[1][name]=x&w[1]=y or https://b.example/2";
  assert.deepEqual(answerWith({ content: `${kept}[1].`, sources }), [
    { type: "text", text: `${kept}[[1]](<https://a.example/1>).` },
  ]);
});

test("a reference link the answer defines keeps its own address", () => {
  const sources = [webSource("https://a.example/1", "https://b.example/2")];
  const content = "See [docs][1] and [2].\n\n[1]: https://own.example/";
  assert.deepEqual(answerWith({ content, sources }), [
    {
      type: "text",
      text: "See [docs][1] and [[2]](<https://b.example/2>).\n\n[1]: https://own.example/\n\n([a.example](<https://a.example/1>))",
    },
  ]);
});

test("a source keeps the number Open WebUI saved with it", () => {
  assert.deepEqual(
    answerWith({ content: "Corner [5].", sources: [{ ...webSource("https://a.example/1"), citation_ids: [5] }] }),
    [{ type: "text", text: "Corner [[5]](<https://a.example/1>)." }],
  );
});

test("web sources an answer does not number follow it, once", () => {
  const sources = [webSource("https://www.a.example/1", "https://b.example/2")];
  assert.deepEqual(answerWith({ content: "Corner, says https://b.example/2 today.", sources }), [
    { type: "text", text: "Corner, says https://b.example/2 today.\n\n([a.example](<https://www.a.example/1>))" },
  ]);
});

test("sources without a web address leave the answer as it was", () => {
  const content = "See [1] and [2].";
  const sources = [
    { source: { id: "file-1", name: "notes.pdf" }, document: ["x", "y"], metadata: [{ source: "notes.pdf" }, { source: "javascript:alert(1)" }] },
  ];
  assert.deepEqual(answerWith({ content, sources }), [{ type: "text", text: content }]);
  assert.deepEqual(answerWith({ content }), [{ type: "text", text: content }]);
});

test("a later answer links the sources only an earlier turn holds", () => {
  const file = { source: { id: "file-1", name: "notes.pdf" }, document: ["x"], metadata: [{ source: "notes.pdf" }] };
  const turn = (id: string, parentId: string | null, content: string, fields = {}) => ({
    id, parentId, childrenIds: [], role: id.startsWith("u") ? "user" : "assistant", content, timestamp: 1, ...fields,
  });
  const conversation = openWebUIRecordToConversation(
    recordOf(
      [
        turn("u1", null, "Which shop?"),
        turn("a1", "u1", "Corner [1][2].", { sources: [webSource("https://a.example/1", "https://b.example/2")] }),
        turn("u2", "a1", "Sure [1]?"),
        turn("a2", "u2", "Yes [2], as said [3]."),
        turn("u3", "a2", "And today?"),
        turn("a3", "u3", "Open [1][2][4].", {
          sources: [file, { ...webSource("https://d.example/4"), citation_ids: [4] }],
        }),
        turn("a2b", "u2", "No [4]."),
        turn("a2c", "u2", "No [2] or [4]."),
      ],
      "a3",
    ),
    "fallback",
  );
  assert.ok(conversation);
  assert.deepEqual(
    conversation.messages.map((_, index) => parts(conversation, index)[0].text as string).sort(),
    [
      "Which shop?",
      "Corner [[1]](<https://a.example/1>)[[2]](<https://b.example/2>).",
      "Sure [1]?",
      "Yes [[2]](<https://b.example/2>), as said [3].",
      "And today?",
      "Open [1][[2]](<https://b.example/2>)[[4]](<https://d.example/4>).",
      "No [4].",
      "No [[2]](<https://b.example/2>) or [4].",
    ].sort(),
  );
});
