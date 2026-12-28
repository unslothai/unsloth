// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { after, before, test } from "node:test";

import { strToU8, zipSync } from "fflate";
import type { ViteDevServer } from "vite";
import type { ParsedConversation } from "../src/features/chat/types.ts";
import { parseSourcesFromResult } from "../src/features/chat/utils/document-citation-source.ts";
import { serviceExportToRecord } from "../src/features/chat/utils/service-export-import.ts";
import { zipEntries } from "../src/features/chat/utils/zip-entries.ts";
import { createSsrServer } from "./helpers/vite-ssr.ts";

let vite: ViteDevServer;
let parseImportText: (text: string, filename: string) => ParsedConversation[];

before(async () => {
  vite = await createSsrServer();
  const loaded = await vite.ssrLoadModule("/src/features/chat/utils/chat-import.ts");
  parseImportText = loaded.parseImportText as typeof parseImportText;
});

after(async () => {
  await vite.close();
});

const importedTimes = (record: unknown) => {
  const [conversation] = parseImportText(JSON.stringify(record), "conversations.json");
  return conversation.messages.map(({ createdAt, metadata }) => [
    createdAt,
    metadata?.createdAtEstimated === true ? "estimated" : "real",
  ]);
};

const plain = (value: unknown) => JSON.parse(JSON.stringify(value));

const node = (id: string, parent: string | null, message: unknown) => ({
  id,
  parent,
  children: [],
  message,
});

test("a ChatGPT export keeps the branch the user last saw, with its tool calls", () => {
  const record = serviceExportToRecord({
    title: "Plot it",
    create_time: 1_760_000_000.5,
    current_node: "a2",
    mapping: {
      root: node("root", null, null),
      sys: node("sys", "root", {
        author: { role: "system" },
        content: { content_type: "text", parts: [""] },
      }),
      u1: node("u1", "sys", {
        author: { role: "user" },
        content: { content_type: "text", parts: ["Plot x squared"] },
      }),
      old: node("old", "u1", {
        author: { role: "assistant" },
        recipient: "all",
        content: { content_type: "text", parts: ["Regenerated away"] },
      }),
      think: node("think", "u1", {
        author: { role: "assistant" },
        content: { content_type: "thoughts", thoughts: [{ summary: "Plan", content: "Use matplotlib" }] },
      }),
      code: node("code", "think", {
        id: "code",
        author: { role: "assistant" },
        recipient: "python",
        content: { content_type: "code", text: "plot(x**2)" },
      }),
      out: node("out", "code", {
        author: { role: "tool", name: "python" },
        content: { content_type: "execution_output", text: "ok" },
      }),
      a2: node("a2", "out", {
        author: { role: "assistant" },
        recipient: "all",
        content: { content_type: "text", parts: ["Done \ue200cite\ue202turn0search0\ue201here."] },
      }),
    },
  });
  assert.ok(record);
  assert.equal(record.title, "Plot it");
  assert.equal(record.created_at, 1_760_000_000_500);
  assert.deepEqual(plain(record.messages), [
    { role: "user", content: "Plot x squared" },
    {
      role: "assistant",
      content: [{ type: "reasoning", text: "Use matplotlib" }],
      tool_calls: [
        { id: "code", function: { name: "python", arguments: JSON.stringify({ code: "plot(x**2)" }) } },
      ],
    },
    { role: "tool", tool_call_id: "code", content: "ok" },
    { role: "assistant", content: [{ type: "text", text: "Done here." }] },
  ]);
});

const marker = (kind: string, ...fields: unknown[]) =>
  `\ue200${[kind, ...fields.map((field) => (typeof field === "string" ? field : JSON.stringify(field)))].join("\ue202")}\ue201`;

const chatGPTAnswer = (text: string, content_references?: unknown[]) => {
  const record = serviceExportToRecord({
    title: "Trip",
    current_node: "a",
    mapping: { a: node("a", null, { author: { role: "assistant" }, metadata: { content_references }, content: { content_type: "text", parts: [text] } }) },
  });
  const [{ content }] = record?.messages as [{ content: { text: string }[] }];
  return content[0].text;
};

test("a ChatGPT answer keeps the names its markers show", () => {
  const lisbon = marker("entity", ["city", "Lisbon", "Portugal"]);
  const lamp = marker("product_entity", ["turn0product1", "Lamp X|2 *new* [red]"]);
  assert.equal(chatGPTAnswer(`Stay in ${lisbon}.`), "Stay in Lisbon.");
  assert.equal(
    chatGPTAnswer(`## ${lisbon}\n\n- **${lisbon}**\n- [${lisbon}](https://a.example)\n\n| Buy |\n|---|\n| ${lamp} |`),
    "## Lisbon\n\n- **Lisbon**\n- [Lisbon](https://a.example)\n\n| Buy |\n|---|\n| Lamp X\\|2 \\*new\\* [red] |",
  );
});

test("dollar signs in a ChatGPT answer's names do not start a formula", () => {
  const name = (value: string) => marker("entity", ["musician", value]);
  assert.equal(
    chatGPTAnswer(`${name("A$AP Rocky")} and ${marker("url", name("Joey Bada$$"), "https://a.example/")} on $x$`),
    "A\\$AP Rocky and [Joey Bada\\$\\$](<https://a.example/>) on $x$",
  );
});

test("a ChatGPT answer keeps its inline links, for web addresses only", () => {
  assert.equal(
    chatGPTAnswer(`See ${marker("url", "[PDF] guide", "https://a.example/x_(y)|z")}.`),
    "See [[PDF] guide](<https://a.example/x_(y)%7Cz>).",
  );
  assert.equal(
    chatGPTAnswer(`See ${marker("url", marker("entity", ["city", "Lisbon"]), "https://a.example/")}.`),
    "See [Lisbon](<https://a.example/>).",
  );
  const lamp = marker("product_entity", ["turn0product1", "Lamp X|2 *new*"]);
  assert.equal(
    chatGPTAnswer(`See ${marker("url", lamp, "https://a.example/")}.`),
    "See [Lamp X\\|2 \\*new\\*](<https://a.example/>).",
  );
  assert.equal(chatGPTAnswer(`See ${marker("url", "the docs", "turn0search0")}.`), "See the docs.");
  assert.equal(chatGPTAnswer(`See ${marker("url", "this", "javascript:alert(1)")}.`), "See this.");
});

test("a ChatGPT answer keeps its formulas, whether or not their LaTeX was escaped", () => {
  const widget = (content: string) => marker("genui", `{"math_block_widget_always_prefetch_v2":{"content":"${content}"}}`);
  const block = "Mean:\n\n$$\n\\frac{a}{b} \\neq \\theta\n$$\n\nDone.";
  assert.equal(chatGPTAnswer(`Mean:\n${widget("\\frac{a}{b} \\neq \\theta")}\nDone.`), block);
  assert.equal(chatGPTAnswer(`Mean:\n${widget("\\n\\\\frac{a}{b} \\\\neq \\\\theta\\n")}\nDone.`), block);
  assert.equal(chatGPTAnswer(widget("a \\nrightarrow b \\notag")), "$$\na \\nrightarrow b \\notag\n$$");
  assert.equal(chatGPTAnswer(widget("x + y\\nz + w")), "$$\nx + y\nz + w\n$$");
  assert.equal(chatGPTAnswer(widget("\\frac{a}{b}\\nz \\nu + \\nabla f")), "$$\n\\frac{a}{b}\nz \\nu + \\nabla f\n$$");
});

test("a ChatGPT formula keeps its rows, and its place in a list or quote", () => {
  const widget = (content: string) => marker("genui", `{"math_block":{"content":"${content}"}}`);
  const rows = "\\begin{aligned}a&=b\\\\x&=y\\\\\n\\nu&=1\\end{aligned}";
  assert.equal(chatGPTAnswer(widget(rows.replace("\n", "\\n"))), `$$\n${rows}\n$$`);
  assert.equal(chatGPTAnswer(widget(rows.replaceAll("\\", "\\\\").replace("\n", "\\n"))), `$$\n${rows}\n$$`);
  assert.equal(chatGPTAnswer(`1. So:\n   ${widget("x")}\n   then`), "1. So:\n   \n   $$\n   x\n   $$\n   \n   then");
  assert.equal(chatGPTAnswer(`> ${widget("x")}`), "> \n> $$\n> x\n> $$\n>");
});

test("ChatGPT markers with nothing to show, or that cannot be read, are still left out", () => {
  const dropped = [
    marker("cite", "turn0search0", "turn0search1"),
    marker("entity", '["city","Lis'),
    marker("entity", ["city"]),
    marker("url"),
    marker("genui", { chart: { data: [1, 2] } }),
    marker("genui", '{"math_block":{"content"'),
    marker("image_group", { query: ["Lisbon"] }),
    marker("memcite"),
  ];
  assert.equal(chatGPTAnswer(`Before${dropped.join("")} after.`), "Before after.");
});

// The first ref belongs to the item, the next ones to its supporting websites.
const cited = (...pages: [string, string][]) => ({
  type: "grouped_webpages",
  items: [
    {
      url: pages[0][1],
      supporting_websites: pages.slice(1).map(([, url]) => ({ url })),
      refs: pages.map(([page]) => {
        const [, turn, ref_type, index] = /^turn(\d+)([a-z]+)(\d+)$/.exec(page) as RegExpExecArray;
        return { turn_index: Number(turn), ref_type, ref_index: Number(index) };
      }),
    },
  ],
});
const cite = (...pages: string[]) => marker("cite", ...pages);
const corner = "[corner.example](<https://www.corner.example/prices>)";
const paper = "[b.example](<https://b.example/a_(b)%7Cc>)";
const sources = [
  cited(["turn0search1", "https://www.corner.example/prices"], ["turn0news19", "https://b.example/a_(b)|c"]),
  cited(["turn1view0", "https://b.example/a_(b)|c"]),
  cited(["turn0search7", "javascript:alert(1)"]),
];

test("a ChatGPT web answer keeps its links where it cited them", () => {
  assert.equal(chatGPTAnswer(`Done. ${cite("turn0search1", "turn0news19")}`, sources), `Done. (${corner}, ${paper})`);
  assert.equal(
    chatGPTAnswer(`It costs 12 euros ${cite("turn0search1")}, today.${cite("turn1view0L4-L9")}\nBye.`, sources),
    `It costs 12 euros (${corner}), today. (${paper})\nBye.`,
  );
  assert.equal(chatGPTAnswer(`Done ${cite("turn9search9")}here.`, sources), "Done here.");
  assert.equal(chatGPTAnswer(`Done ${cite("turn0search7")}here.`, sources), "Done here.");
  assert.equal(
    chatGPTAnswer(`- Cafe ($$) ${cite("turn0search1")}\n- Bistro ($$) ${cite("turn0news19")}`, sources),
    `- Cafe ($$) (${corner})\n- Bistro ($$) (${paper})`,
  );
});

test("a ChatGPT link never lands inside code or another link", () => {
  const answer = (text: string) => chatGPTAnswer(text, sources);
  const mark = cite("turn0search1");
  assert.equal(answer(`$$\nx = 2\n$$ ${mark}\nDone.`), `$$\nx = 2\n$$ \n\n(${corner})\nDone.`);
  assert.equal(answer(`\`\`\`bash\nnpm i ${mark}\n\`\`\`\nDone.`), `\`\`\`bash\nnpm i \n\`\`\`\n\n(${corner})\nDone.`);
  assert.equal(
    answer(`1. Run:\n   ~~~\n   npm i\n   ~~~ ${mark}\n2. Then:\n   ~~~\n   npm t${cite("turn1view0")}\n   ~~~\n3. Done.`),
    `1. Run:\n   ~~~\n   npm i\n   ~~~\n   (${corner})\n2. Then:\n   ~~~\n   npm t\n   ~~~\n   \n   (${paper})\n3. Done.`,
  );
  assert.equal(answer(`Run \`npm i${mark}\` now.`), `Run \`npm i\` (${corner}) now.`);
  assert.equal(answer(`See [the docs${mark}](https://c.example) first.`), `See [the docs](https://c.example) (${corner}) first.`);
  assert.equal(answer(`So:\n\`\`\`bash\nnpm i ${mark}`), "So:\n```bash\nnpm i");
});

test("a ChatGPT answer links a page once in a paragraph or table row", () => {
  const [shop, both] = [cite("turn0search1"), cite("turn0search1", "turn0news19")];
  assert.equal(
    chatGPTAnswer(`- One ${shop}\n- Two ${shop}\n- Three ${both}\n\nAgain. ${shop} ${shop}`, sources),
    `- One (${corner})\n- Two \n- Three (${paper})\n\nAgain. (${corner})`,
  );
  assert.equal(
    chatGPTAnswer(`| Shop | Source |\n|---|---|\n| A | ${shop} |\n| B | ${shop} |\n| C | 12 | ${shop}`, sources),
    `| Shop | Source |\n|---|---|\n| A | (${corner}) |\n| B | (${corner}) |\n| C | 12 (${corner}) |`,
  );
});

test("a ChatGPT tool call keeps its arguments when a link in them has markdown in its name", () => {
  const input = `{"name":"doc","content":"See ${marker("url", "Page | Site", "https://a.example/")}."}`;
  const record = serviceExportToRecord({
    title: "Doc",
    current_node: "a",
    mapping: {
      a: node("a", null, { author: { role: "assistant" }, recipient: "canmore.create_textdoc", content: { content_type: "text", parts: [input] } }),
    },
  });
  const [{ tool_calls }] = record?.messages as [{ tool_calls: { function: { arguments: string } }[] }];
  assert.deepEqual(JSON.parse(tool_calls[0].function.arguments), { name: "doc", content: "See ." });
});

test("a Claude export reads thinking, tools, attachments and the latest branch", () => {
  const record = serviceExportToRecord({
    uuid: "c1",
    name: "Search it",
    created_at: "2026-08-01T10:00:00Z",
    chat_messages: [
      {
        uuid: "m1",
        parent_message_uuid: "00000000-0000-4000-8000-000000000000",
        sender: "human",
        text: "Summarize",
        content: [{ type: "text", text: "Summarize" }],
        attachments: [{ file_name: "notes.txt", extracted_content: "Line one" }],
      },
      {
        uuid: "m2",
        parent_message_uuid: "m1",
        sender: "assistant",
        content: [{ type: "text", text: "Retried away" }],
      },
      {
        uuid: "m3",
        parent_message_uuid: "m1",
        sender: "assistant",
        content: [
          { type: "thinking", thinking: "Need the web" },
          { type: "tool_use", id: "t1", name: "web_search", input: { query: "notes" } },
          { type: "tool_result", tool_use_id: "t1", content: [{ type: "text", text: "3 hits" }] },
          { type: "text", text: "Here is the summary." },
        ],
      },
    ],
  });
  assert.ok(record);
  assert.equal(record.title, "Search it");
  assert.equal(record.created_at, Date.parse("2026-08-01T10:00:00Z"));
  assert.deepEqual(plain(record.messages), [
    { role: "user", content: "Summarize\n\nnotes.txt:\n\nLine one" },
    {
      role: "assistant",
      content: [{ type: "reasoning", text: "Need the web" }],
      tool_calls: [
        { id: "t1", function: { name: "web_search", arguments: JSON.stringify({ query: "notes" }) } },
      ],
    },
    { role: "tool", tool_call_id: "t1", content: "3 hits" },
    { role: "assistant", content: [{ type: "text", text: "Here is the summary." }] },
  ]);
});

test("an imported ChatGPT chat keeps the time of each message", () => {
  const text = (value: string) => ({ content_type: "text", parts: [value] });
  const march = Date.UTC(2025, 2, 10, 9) / 1000;
  const november = Date.UTC(2025, 10, 25, 18, 30) / 1000;
  const times = importedTimes({
    title: "Kyoto",
    create_time: march + 2,
    current_node: "a3",
    mapping: {
      u1: node("u1", null, { author: { role: "user" }, create_time: march, content: text("Plan a trip") }),
      think: node("think", "u1", {
        author: { role: "assistant" },
        create_time: march + 1,
        content: { content_type: "thoughts", thoughts: [{ content: "Check the weather" }] },
      }),
      call: node("call", "think", {
        id: "call",
        author: { role: "assistant" },
        recipient: "python",
        create_time: march + 4.25,
        content: { content_type: "code", text: "weather()" },
      }),
      out: node("out", "call", {
        author: { role: "tool" },
        create_time: march + 6,
        content: { content_type: "execution_output", text: "mild" },
      }),
      a1: node("a1", "out", { author: { role: "assistant" }, create_time: march + 9, content: text("Go in March") }),
      u2: node("u2", "a1", { author: { role: "user" }, create_time: november, content: text("And in winter?") }),
      a2: node("a2", "u2", { author: { role: "assistant" }, create_time: null, content: text("Pack layers") }),
      u3: node("u3", "a2", { author: { role: "user" }, create_time: november - 60, content: text("Thanks") }),
      a3: node("a3", "u3", { author: { role: "assistant" }, create_time: november + 90, content: text("Enjoy") }),
    },
  });
  assert.deepEqual(times, [
    [march * 1000, "real"],
    [march * 1000 + 4250, "real"],
    [march * 1000 + 9000, "real"],
    [november * 1000, "real"],
    [november * 1000 + 1, "estimated"],
    [november * 1000 + 2, "estimated"],
    [november * 1000 + 90_000, "real"],
  ]);
});

test("a chat created at a fraction of a second imports with whole times, which the server requires", () => {
  const text = (value: string) => ({ content_type: "text", parts: [value] });
  const chatGPT = {
    title: "Cheapest shop",
    create_time: 1_746_575_281.395516,
    current_node: "a1",
    mapping: {
      u1: node("u1", null, { author: { role: "user" }, create_time: null, content: text("Which shop?") }),
      a1: node("a1", "u1", { author: { role: "assistant" }, create_time: 1_746_575_284.612516, content: text("Corner Books") }),
    },
  };
  const messages = [{ role: "user", content: "hi" }, { role: "assistant", content: "hello" }];
  const conversations = [{ from: "human", value: "hi" }, { from: "gpt", value: "hello" }];
  for (const [record, createdAt, lastAt] of [
    [chatGPT, 1_746_575_281_396, 1_746_575_284_613],
    [{ created_at: 1_746_575_281.120934, messages }, 1_746_575_281_121, 1_746_575_281_122],
    [{ created_at: 1_746_575_281_120.934, messages }, 1_746_575_281_121, 1_746_575_281_122],
    [{ created_at: 1_746_575_281.120934, conversations }, 1_746_575_281_121, 1_746_575_281_122],
  ] as const) {
    const [conversation] = parseImportText(JSON.stringify(record), "chats.jsonl");
    assert.equal(conversation.thread?.createdAt, createdAt);
    assert.deepEqual(conversation.messages.map((message) => message.createdAt), [createdAt, lastAt]);
  }
});

test("an imported chat keeps its creation date when its first message is later", () => {
  const text = (value: string) => ({ content_type: "text", parts: [value] });
  const march = Date.UTC(2025, 2, 10, 9) / 1000;
  const november = Date.UTC(2025, 10, 25, 18, 30) / 1000;
  const [conversation] = parseImportText(
    JSON.stringify({
      title: "Edited",
      create_time: march,
      current_node: "a1",
      mapping: {
        root: node("root", null, null),
        u0: node("u0", "root", { author: { role: "user" }, create_time: march, content: text("First try") }),
        u1: node("u1", "root", { author: { role: "user" }, create_time: november, content: text("Edited") }),
        a1: node("a1", "u1", { author: { role: "assistant" }, create_time: november + 5, content: text("Sure") }),
      },
    }),
    "conversations.json",
  );
  assert.equal(conversation.messages[0].createdAt, november * 1000);
  assert.equal(conversation.thread?.createdAt, march * 1000);
});

test("an imported Claude chat keeps the time of each message", () => {
  const february = Date.parse("2025-02-02T08:00:00Z");
  const december = Date.parse("2025-12-01T16:45:00Z");
  const at = (ms: number) => new Date(ms).toISOString();
  const times = importedTimes({
    uuid: "c1",
    name: "Thesis",
    created_at: at(february),
    chat_messages: [
      { uuid: "m1", sender: "human", text: "Outline it", created_at: at(february) },
      {
        uuid: "m2",
        sender: "assistant",
        created_at: at(february + 1000),
        content: [
          { type: "thinking", thinking: "Search first", stop_timestamp: at(february + 3000) },
          { type: "tool_use", id: "t1", name: "web_search", input: {}, stop_timestamp: at(february + 5000) },
          { type: "tool_result", tool_use_id: "t1", content: "3 hits", stop_timestamp: at(february + 8000) },
          { type: "text", text: "Three chapters", stop_timestamp: at(february + 12_000) },
        ],
      },
      { uuid: "m3", sender: "human", text: "Add policy", created_at: at(december) },
      {
        uuid: "m4",
        sender: "assistant",
        created_at: at(december + 2000),
        content: [
          { type: "tool_use", id: "t2", name: "web_search", input: {} },
          { type: "tool_result", tool_use_id: "t2", content: "1 hit" },
          { type: "text", text: "Chapter four" },
        ],
      },
      { uuid: "m5", sender: "human", text: "Good", created_at: "not a date" },
    ],
  });
  assert.deepEqual(times, [
    [february, "real"],
    [february + 5000, "real"],
    [february + 12_000, "real"],
    [december, "real"],
    [december + 2000, "real"],
    [december + 2001, "estimated"],
    [december + 2002, "estimated"],
  ]);
});

test("time keys written into a plain messages file do not set message times", () => {
  const times = importedTimes({
    title: "Plain",
    created_at: 1_750_000_000_000,
    messages: [
      { role: "user", content: "hi", create_time: 1_700_000_000, created_at: "2024-01-01T00:00:00Z" },
      { role: "assistant", content: "hello", create_time: 1_700_000_500, created_at: "2024-01-02T00:00:00Z" },
    ],
  });
  assert.deepEqual(times, [
    [1_750_000_000_000, "estimated"],
    [1_750_000_000_001, "estimated"],
  ]);
});

const chatGPTUserTurns = (turns: unknown[]) => {
  const mapping: Record<string, unknown> = { root: node("root", null, null) };
  let parent = "root";
  turns.forEach((turn, index) => {
    mapping[`u${index}`] = node(`u${index}`, parent, { author: { role: "user" }, ...(turn as object) });
    parent = `u${index}`;
  });
  return serviceExportToRecord({ title: "Files", current_node: parent, mapping })?.messages;
};

const imagePart = { content_type: "image_asset_pointer", asset_pointer: "file-service://file-1" };

test("a ChatGPT turn that is only a photo or a file is kept under the file's name", () => {
  assert.deepEqual(
    chatGPTUserTurns([
      {
        content: { content_type: "multimodal_text", parts: [imagePart] },
        metadata: { attachments: [{ id: "file-1", name: "ticket.png", mime_type: "image/png" }] },
      },
      {
        content: { content_type: "text", parts: [""] },
        metadata: { attachments: [{ id: "file-2", name: "q3-report.pdf" }, { id: "file-3", name: "notes.txt" }] },
      },
      { content: { content_type: "multimodal_text", parts: [imagePart] } },
      {
        content: { content_type: "multimodal_text", parts: [imagePart, "What is in this photo?"] },
        metadata: { attachments: [{ id: "file-1", name: "cat.jpg" }] },
      },
    ]),
    [
      { role: "user", content: "ticket.png" },
      { role: "user", content: "q3-report.pdf\n\nnotes.txt" },
      { role: "user", content: "Image" },
      { role: "user", content: "What is in this photo?\n\ncat.jpg" },
    ],
  );
});

test("a ChatGPT turn with no text and no file is still left out", () => {
  assert.deepEqual(
    chatGPTUserTurns([
      { content: { content_type: "text", parts: [""] } },
      { content: { content_type: "text", parts: ["Hello"] }, metadata: { attachments: [] } },
      {
        content: { content_type: "text", parts: [""] },
        metadata: { is_visually_hidden_from_conversation: true, attachments: [{ id: "file-9", name: "hidden.txt" }] },
      },
    ]),
    [{ role: "user", content: "Hello" }],
  );
});

test("a Claude turn that is only a photo or a file is kept under the file's name", () => {
  const human = (fields: object) => ({ sender: "human", text: "", ...fields });
  const record = serviceExportToRecord({
    uuid: "c2",
    name: "Files",
    chat_messages: [
      human({ files: [{ file_name: "ticket.jpg" }] }),
      human({ attachments: [{ file_name: "scan.pdf", extracted_content: "" }] }),
      human({ text: "What is in this photo?", files: [{ file_name: "cat.jpg" }, { file_name: "dog.jpg" }] }),
      human({
        attachments: [{ file_name: "notes.pdf", extracted_content: "Line one" }],
        files: [{ file_name: "notes.pdf" }, { file_name: "chart.png" }],
      }),
      human({}),
    ],
  });
  assert.deepEqual(record?.messages, [
    { role: "user", content: "ticket.jpg" },
    { role: "user", content: "scan.pdf" },
    { role: "user", content: "What is in this photo?\n\ncat.jpg\n\ndog.jpg" },
    { role: "user", content: "notes.pdf:\n\nLine one\n\nchart.png" },
  ]);
});

test("an imported photo-only turn keeps its time", () => {
  const march = Date.UTC(2025, 2, 10, 9) / 1000;
  const times = importedTimes({
    title: "Photo",
    create_time: march,
    current_node: "a1",
    mapping: {
      u1: node("u1", null, {
        author: { role: "user" },
        create_time: march + 30,
        content: { content_type: "multimodal_text", parts: [imagePart] },
        metadata: { attachments: [{ id: "file-1", name: "ticket.png" }] },
      }),
      a1: node("a1", "u1", { author: { role: "assistant" }, create_time: march + 40, content: { content_type: "text", parts: ["A train ticket"] } }),
    },
  });
  assert.deepEqual(times, [
    [(march + 30) * 1000, "real"],
    [(march + 40) * 1000, "real"],
  ]);
});

const claudeAnswer = (text: string, cited: [string, string][]) => {
  const citations = cited.map(([claim, url], index) => ({
    uuid: `c${index}`,
    start_index: 0,
    end_index: [...text.slice(0, text.indexOf(claim) + claim.length)].length,
    details: { type: "web_search_citation", url },
  }));
  const record = serviceExportToRecord({
    uuid: "c3",
    name: "Shops",
    chat_messages: [{ sender: "assistant", content: [{ type: "text", text, citations }] }],
  });
  const [{ content }] = record?.messages as [{ content: { text: string }[] }];
  return content[0].text;
};

test("a Claude web answer keeps its links next to the words they back", () => {
  const shop = "https://www.corner.example/prices";
  const link = "([corner.example](<https://www.corner.example/prices>))";
  assert.equal(
    claudeAnswer("\u{1F600} It costs 12 euros. Delivery is free.", [["12 euros.", shop]]),
    `\u{1F600} It costs 12 euros. ${link} Delivery is free.`,
  );
  assert.equal(claudeAnswer("It costs 12 euros, today.", [["12 euros", shop]]), `It costs 12 euros ${link}, today.`);
  assert.equal(
    claudeAnswer("Both agree.", [["agree.", shop], ["agree.", "https://b.example/a_(b)|c"], ["agree.", shop]]),
    "Both agree. ([corner.example](<https://www.corner.example/prices>), [b.example](<https://b.example/a_(b)%7Cc>))",
  );
  assert.equal(claudeAnswer("Nothing to open.", [["open.", "javascript:alert(1)"]]), "Nothing to open.");
});

test("a Claude link never lands inside a table bar, code or another link", () => {
  const link = "([a.example](<https://a.example/>))";
  const cite = (text: string, claim: string) => claudeAnswer(text, [[claim, "https://a.example"]]);
  assert.equal(cite("| Shop | Price |\n|---|---|\n| Corner | 12 |\n\nCheap.", "| Corner | 12 |"), `| Shop | Price |\n|---|---|\n| Corner | 12 ${link} |\n\nCheap.`);
  assert.equal(cite("```bash\nnpm i\n```\n\nDone.", "npm i\n```"), `\`\`\`bash\nnpm i\n\`\`\`\n\n${link}\n\nDone.`);
  assert.equal(cite("````md\n```\nnpm i\n```\n````\n\nDone.", "npm i"), `\`\`\`\`md\n\`\`\`\nnpm i\n\`\`\`\n\`\`\`\`\n\n${link}\n\nDone.`);
  assert.equal(cite("```js\nconst f = '```';\nrun()\n```\n\nDone.", "run()"), `\`\`\`js\nconst f = '\`\`\`';\nrun()\n\`\`\`\n\n${link}\n\nDone.`);
  assert.equal(cite("Run `npm i` now.", "Run `npm"), `Run \`npm i\` ${link} now.`);
  assert.equal(cite("See [the docs](https://b.example) first.", "the docs"), `See [the docs](https://b.example) ${link} first.`);
  assert.equal(cite("See [Lisp](https://b.example/Lisp_(language)) first.", "Lisp"), `See [Lisp](https://b.example/Lisp_(language)) ${link} first.`);
  assert.equal(cite("Run ``a `b` c`` now.", "``a `b`"), `Run \`\`a \`b\` c\`\` ${link} now.`);
  assert.equal(cite("~~~py\nprint(1)\n~~~\n\nDone.", "print(1)"), `~~~py\nprint(1)\n~~~\n\n${link}\n\nDone.`);
});

test("Claude web results keep their title and address in the form the search card reads", () => {
  const result = (content: unknown) =>
    serviceExportToRecord({
      uuid: "c4",
      name: "Search",
      chat_messages: [
        {
          sender: "assistant",
          content: [
            { type: "tool_use", id: "t1", name: "web_search", input: {} },
            { type: "tool_result", tool_use_id: "t1", content },
          ],
        },
      ],
    })?.messages.at(-1)?.content as string;
  const text = result([
    { type: "knowledge", title: "Corner\nprice list", url: "https://corner.example/prices", text: "12 euros" },
    { type: "knowledge", title: "", url: "https://b.example/", is_missing: false },
  ]);
  assert.equal(
    text,
    "Title: Corner price list\nURL: https://corner.example/prices\nSnippet: 12 euros\n---\nTitle: https://b.example/\nURL: https://b.example/",
  );
  assert.deepEqual(
    parseSourcesFromResult(text).map(({ title, url }) => [title, url]),
    [["Corner price list", "https://corner.example/prices"], ["https://b.example/", "https://b.example/"]],
  );
  assert.equal(result([{ type: "text", text: "3 hits" }, { type: "text", text: "2 pages" }]), "3 hits\n\n2 pages");
  assert.equal(result([{ type: "knowledge", title: "Notes", text: "No address" }]), "No address");
});

test("other records are left to the existing readers", () => {
  assert.equal(serviceExportToRecord({ messages: [{ role: "user", content: "hi" }] }), null);
  assert.equal(serviceExportToRecord([1, 2]), null);
});

test("a zip streams only its chat files, in small reads", async () => {
  const archive = zipSync({
    "conversations.json": strToU8('[{"title":"a"}]'),
    "file-photo.png": new Uint8Array(4096),
    "nested/chat.md": strToU8("# hi"),
  });
  async function* pieces() {
    for (let at = 0; at < archive.length; at += 7) yield archive.slice(at, at + 7);
  }
  const seen: Array<[string, string]> = [];
  for await (const entry of zipEntries(pieces(), (name) => /\.(json|md)$/.test(name))) {
    let text = "";
    for await (const chunk of entry.data) text += new TextDecoder().decode(chunk);
    seen.push([entry.name, text]);
  }
  assert.deepEqual(seen, [
    ["conversations.json", '[{"title":"a"}]'],
    ["nested/chat.md", "# hi"],
  ]);
});
