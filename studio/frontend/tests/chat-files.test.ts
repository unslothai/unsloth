// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  type ChatFile,
  arrangeChatFiles,
  collectChatFiles,
  groupChatFiles,
  scheduleChatFiles,
  settledMessageCount,
} from "../src/features/chat/lib/chat-files.ts";

const sandboxResult = (
  sessionId: string,
  files: string[],
  images: string[] = [],
) => ({
  text: "done",
  sessionId,
  images,
  files: files.map((name) => ({ name, size: 10 })),
});

const python = (id: string, result: unknown) => ({
  id,
  role: "assistant",
  content: [{ type: "tool-call", toolName: "python", args: {}, result }],
});

const user = (id: string, text: string) => ({
  id,
  role: "user",
  content: [{ type: "text", text }],
});

const folder = (sessionId: string, ...names: string[]) => ({
  sessionId,
  files: names.map((name) => ({ name, size: null })),
});

test("the latest prompt referencing a sandbox file owns it; names and batch order stay stable", () => {
  const messages = [
    user("u1", "continue"),
    python(
      "a1",
      sandboxResult("t", ["one/chart.png", "two/chart.png", "old.txt"]),
    ),
    user("u2", "continue"),
    python("a2", sandboxResult("t", ["table.csv", "one/chart.png"])),
    python("a3", sandboxResult("t", ["notes.txt", "table.csv"])),
  ];
  const files = collectChatFiles(messages, [
    folder("t", "one/chart.png", "upload.png"),
  ]);
  const names = (newestFirst: boolean) =>
    groupChatFiles(files, "", newestFirst).map((group) => [
      group.promptId,
      group.files.map((f) => f.name),
    ]);
  const latest = ["u2", ["table.csv", "chart.png", "notes.txt"]];
  const previous = ["u1", ["chart-2.png", "old.txt"]];
  const other = [null, ["upload.png"]];
  assert.deepEqual(names(true), [latest, previous, other]);
  assert.deepEqual(names(false), [previous, latest, other]);
  assert.equal(
    files.find((file) => file.name === "chart.png")?.messageId,
    "a2",
  );
  assert.equal(
    files.find((file) => file.name === "table.csv")?.messageId,
    "a3",
  );
});

test("the current folder sizes reach both referenced and unlinked files without changing prompt ownership", () => {
  const messages = [
    user("u", "plot"),
    python("a", sandboxResult("t", ["small.png", "grew.png"])),
  ];
  const files = collectChatFiles(messages, [
    {
      sessionId: "t",
      files: [
        { name: "grew.png", size: 9000 },
        { name: "upload.png", size: 0 },
      ],
    },
  ]);
  assert.deepEqual(
    files.map((file) => [file.name, file.sizeBytes, file.messageId]),
    [
      ["small.png", undefined, "a"],
      ["grew.png", 9000, "a"],
      ["upload.png", 0, null],
    ],
  );
});

test("search matches full prompts, filenames or paths; a dot extension filters only files", () => {
  const prompt = `${"Extract these files ".repeat(8)}\nfrom the .pdf appendix`;
  const files = collectChatFiles([
    user("u", prompt),
    python(
      "a",
      sandboxResult("t", ["figures/plot.PNG", "raw.pdf.csv", "table.PDF"]),
    ),
  ]);
  const names = (query: string) =>
    groupChatFiles(files, query, true).flatMap((group) =>
      group.files.map((file) => file.name),
    );
  assert.deepEqual(names(" APPENDIX "), [
    "plot.PNG",
    "raw.pdf.csv",
    "table.PDF",
  ]);
  assert.deepEqual(names("figures/"), ["plot.PNG"]);
  assert.deepEqual(names("raw.pdf"), ["raw.pdf.csv"]);
  assert.deepEqual(names(".pDf"), ["table.PDF"]);
  assert.deepEqual(names(".xls"), []);
});

test("attachment-only prompts stay distinct from unlinked files when a branch is replaced", () => {
  const folders = [folder("t", "old.png", "new.png", "shared.png")];
  const userOnly = {
    id: "attachment",
    role: "user",
    content: [{ type: "image", image: "opaque" }],
  };
  const active = [userOnly, python("retry", sandboxResult("t", ["new.png"]))];
  assert.deepEqual(
    groupChatFiles(collectChatFiles(active, folders), "", true).map((group) => [
      group.promptId,
      group.promptText,
      group.files.map((file) => file.name),
    ]),
    [
      ["attachment", "", ["new.png"]],
      [null, "", ["old.png", "shared.png"]],
    ],
  );
});

test("a reply's files are listed before its code snippets", () => {
  const files = collectChatFiles([
    user("u1", "clean the data and plot it"),
    {
      id: "a1",
      role: "assistant",
      content: [
        { type: "text", text: "```python\nload()\n```" },
        {
          type: "tool-call",
          toolName: "python",
          args: {},
          result: sandboxResult("t", ["clean.csv"], ["plot.png"]),
        },
        { type: "text", text: "```python\nplot()\n```" },
      ],
    },
  ]);
  assert.deepEqual(
    groupChatFiles(files, "", true)[0].files.map((file) => file.name),
    ["clean.csv", "plot.png", "snippet.py", "snippet-2.py"],
  );
});

test("search folds accents and case, matches every word, and drops groups without a match", () => {
  const files = collectChatFiles([
    user("u1", "Make a bar chart of Quarterly Sales by región"),
    python("a1", sandboxResult("t", ["charts/sales.png", "notes.txt"])),
    user("u2", "Write my CV"),
    python("a2", sandboxResult("t", ["Résumé.docx"])),
  ]);
  const groups = (query: string) =>
    groupChatFiles(files, query, true).map((group) => [
      group.promptId,
      group.files.map((file) => file.name),
    ]);
  const wholeFirstGroup = [["u1", ["sales.png", "notes.txt"]]];
  assert.deepEqual(groups("resume"), [["u2", ["Résumé.docx"]]]);
  assert.deepEqual(groups("quarterly  SALES"), wholeFirstGroup);
  assert.deepEqual(groups("region"), wholeFirstGroup);
  assert.deepEqual(groups("charts sales"), [["u1", ["sales.png"]]]);
  assert.deepEqual(groups("charts notes"), []);
});

test("an extension search matches a renamed duplicate by its visible name or original path", () => {
  const files = collectChatFiles([
    python(
      "a1",
      sandboxResult("t", [
        "run1/archive.tar.gz",
        "run2/archive.tar.gz",
        "backend/.env",
        "frontend/.env",
      ]),
    ),
  ]);
  const names = (query: string) =>
    groupChatFiles(files, query, true).flatMap((group) =>
      group.files.map((file) => file.name),
    );
  assert.deepEqual(names(".tar.gz"), ["archive.tar.gz", "archive.tar-2.gz"]);
  assert.deepEqual(names(".env"), [".env", ".env-2"]);
  assert.deepEqual(names(".env-2"), [".env-2"]);
});

test("a file a later prompt rewrites keeps its id, so an open preview stays on it", () => {
  const first = [
    user("u1", "plot"),
    python("a1", sandboxResult("t", ["chart.png"])),
  ];
  const before = collectChatFiles(first);
  const after = collectChatFiles([
    ...first,
    user("u2", "make the title bigger"),
    {
      id: "a2",
      role: "assistant",
      content: [
        { type: "text", text: "Updated title" },
        {
          type: "tool-call",
          toolName: "python",
          toolCallId: "rewrite",
          result: sandboxResult("t", ["chart.png"]),
        },
      ],
    },
  ]);
  assert.equal(after.length, 1);
  assert.equal(after[0].id, before[0].id);
  assert.equal(after[0].prompt?.id, "u2");
  assert.deepEqual(after[0].location, { partIndex: 1, toolCallId: "rewrite" });
});

test("a file rewritten in the same reply keeps its menu entry and jumps to the last tool call", () => {
  const firstCall = {
    type: "tool-call",
    toolName: "python",
    toolCallId: "create",
    result: sandboxResult("t", ["chart.png", "data.csv"]),
  };
  const reply = { id: "a1", role: "assistant", content: [firstCall] };
  const before = collectChatFiles([reply]);
  const rewrite = {
    ...firstCall,
    toolCallId: "rewrite",
    result: sandboxResult("t", ["chart.png"], ["chart.png"]),
  };
  const after = collectChatFiles([{ ...reply, content: [firstCall, rewrite] }]);

  assert.deepEqual(
    after.map(({ id, name }) => ({ id, name })),
    before.map(({ id, name }) => ({ id, name })),
  );
  assert.deepEqual(after[0].location, { partIndex: 1, toolCallId: "rewrite" });
  assert.deepEqual(after[1].location, { partIndex: 0, toolCallId: "create" });
});

test("an edit_file receipt moves the existing file to its latest successful edit", () => {
  const first = python("a1", sandboxResult("s", ["site/index.html", "other/index.html"]));
  const edit = {
    type: "tool-call",
    toolName: "edit_file",
    toolCallId: "update",
    args: { path: "./site/index.html" },
    result: "Edited index.html (2 replacements)\n@@ -1 +1 @@\n-old\n+new",
  };
  const files = collectChatFiles([
    user("u1", "create both pages"),
    first,
    user("u2", "update the first"),
    {
      id: "a2", role: "assistant",
      content: [edit, { ...edit, toolCallId: "failed", result: "Error: no match" }],
    },
  ], [folder("s", "site/index.html", "other/index.html")]);
  assert.deepEqual(files.map((f) => [f.name, f.prompt?.id, f.location]), [
    ["index-2.html", "u1", { partIndex: 0, toolCallId: undefined }],
    ["index.html", "u2", { partIndex: 0, toolCallId: "update", edited: true }],
  ]);
  assert.equal(files[1].id, collectChatFiles([first])[0].id);
});

test("a recorded edit session distinguishes matching folder paths; an ambiguous old receipt cannot", () => {
  const text = "Edited notes.md (1 replacement)";
  const edit = { type: "tool-call", toolName: "edit_file", toolCallId: "change", args: { path: "notes.md" } };
  const folders = [folder("chat", "notes.md"), folder("project", "notes.md")];
  const filesAfter = (result: unknown, path = "notes.md") => collectChatFiles([
    user("u", "update my notes"),
    { id: "a", role: "assistant", content: [{ ...edit, args: { path }, result }] },
  ], folders).map((file) => [file.sandbox?.sessionId, file.prompt?.id]);
  const unlinked = [["chat", undefined], ["project", undefined]];
  assert.deepEqual(filesAfter(text), unlinked);
  const scoped = { ...sandboxResult("project", []), text };
  assert.deepEqual(filesAfter(scoped), [["project", "u"], ["chat", undefined]]);
  assert.deepEqual(filesAfter(scoped, "../notes.md"), unlinked);
  assert.deepEqual(filesAfter(scoped, "/elsewhere/notes.md"), unlinked);
  assert.deepEqual(filesAfter(scoped, "other/notes.md"), unlinked);
  assert.deepEqual(filesAfter({ ...scoped, text: "Error: no match\n" + text }), unlinked);
});

test("a canonical edit receipt can locate its file before the folder listing and keeps the folder's names", () => {
  const folders = [folder("s", "a/readme.md", "b/readme.md")];
  const before = collectChatFiles([], folders);
  const edit = {
    type: "tool-call", toolName: "edit_file", toolCallId: "change",
    args: { path: "/mnt/data/link.md" },
    result: { ...sandboxResult("s", []), text: "Edited ./b/readme.md (1 replacement)" },
  };
  const messages = [user("u", "update the second note"), { id: "a", role: "assistant", content: [edit] }];
  const [early] = collectChatFiles(messages);
  assert.deepEqual(early.sandbox, { name: "b/readme.md", sessionId: "s" });
  const files = collectChatFiles(messages, folders);
  const identities = (items: typeof files) => items.map(({ id, name }) => [id, name]).sort();
  assert.deepEqual(identities(files), identities(before));
  assert.deepEqual(files.find((file) => file.name === "readme-2.md")?.location, {
    partIndex: 0, toolCallId: "change", edited: true,
  });
});

test("an old edit receipt uses the sandbox recorded by a sibling call in a moved chat", () => {
  const edit = { type: "tool-call", toolName: "edit_file", toolCallId: "edit", args: { path: "index.html" }, result: "Edited index.html (1 replacement)" };
  const files = (folders: ReturnType<typeof folder>[]) => collectChatFiles([
    user("u1", "old chat"), python("a1", sandboxResult("chat", ["index.html"])),
    user("u2", "edit in my project"), { id: "a2", role: "assistant", content: [
      ...python("a2", sandboxResult("project", [])).content, edit,
    ] },
  ], folders).map((file) => [file.sandbox?.sessionId, file.prompt?.id]);
  assert.deepEqual(files([]), [["chat", "u1"]]);
  assert.deepEqual(files([folder("project", "index.html")]), [["chat", "u1"], ["project", "u2"]]);
});

test("two fences in the same language in one reply are both listed", () => {
  const files = collectChatFiles([
    {
      id: "a1",
      role: "assistant",
      content: [
        { type: "reasoning", text: "Thinking" },
        { type: "text", text: "```py\na()\n```\n\n```py\na()\n```" },
      ],
    },
  ]);
  assert.deepEqual(
    files.map((file) => file.name),
    ["snippet.py", "snippet-2.py"],
  );
  assert.deepEqual(files.map((file) => file.location), [
    { partIndex: 1, blockIndex: 0, blockCount: 2 },
    { partIndex: 1, blockIndex: 1, blockCount: 2 },
  ]);
});

test("lists tool files, render_html pages, generated images and fenced code", () => {
  const messages = [
    {
      id: "u1",
      role: "user",
      content: [{ type: "text", text: "```py\nignored()\n```" }],
    },
    python("a1", sandboxResult("t1", ["out/report.pdf"], ["plot.png"])),
    {
      id: "a2",
      role: "assistant",
      content: [
        { type: "text", text: "Here:\n```python\nprint(1)\n```\n" },
        {
          type: "tool-call",
          toolName: "render_html",
          args: { code: "<p>x</p>", title: "Demo" },
          result: "ok",
        },
        {
          type: "tool-call",
          toolName: "image_generation",
          args: {},
          result: { image_b64: "AAAA", image_mime: "image/webp" },
        },
      ],
    },
  ];
  const files = collectChatFiles(messages);
  assert.deepEqual(
    files.map((f) => [f.name, f.kind, f.messageId]),
    [
      ["report.pdf", "file", "a1"],
      ["plot.png", "image", "a1"],
      ["snippet.py", "code", "a2"],
      [files[3].name, "html", "a2"],
      ["generated-image.webp", "image", "a2"],
    ],
  );
  assert.equal(files[0].sandbox?.name, "out/report.pdf");
  assert.equal(files[4].dataUrl, "data:image/webp;base64,AAAA");
});

test("a gated render_html page is listed only once it ran", () => {
  const page = (extra: Record<string, unknown>) => ({
    id: "a1",
    role: "assistant",
    content: [
      { type: "tool-call", toolName: "render_html", args: { code: "<p>x</p>" }, ...extra },
    ],
  });
  for (const extra of [
    { toolApprovalId: "ap-1", result: "The user declined to run this tool call.", provenance: { approval_outcome: "denied" } },
    { toolApprovalId: "ap-1" },
  ]) {
    assert.deepEqual(collectChatFiles([page(extra)]), []);
  }
  for (const result of ["Rendered HTML canvas: x.", "(output omitted: 182 chars, no context room left)"]) {
    const ran = collectChatFiles([page({ toolApprovalId: "ap-1", result })]);
    assert.deepEqual(ran.map((f) => f.kind), ["html"], result);
  }
});

test("the same sandbox file named twice is listed once; equal names get a suffix", () => {
  const files = collectChatFiles([
    python("a1", sandboxResult("t1", ["data.csv"])),
    python("a2", sandboxResult("t1", ["data.csv", "sub/data.csv"])),
  ]);
  assert.deepEqual(
    files.map((f) => f.name),
    ["data.csv", "data-2.csv"],
  );
});

test("folder files no message names are appended without a message", () => {
  const files = collectChatFiles(
    [python("a1", sandboxResult("t1", ["a.txt"]))],
    [folder("t1", "a.txt", "uploaded.xlsx"), folder("project-p", "shared.md")],
  );
  assert.deepEqual(
    files.map((f) => [f.name, f.messageId]),
    [
      ["a.txt", "a1"],
      ["uploaded.xlsx", null],
      ["shared.md", null],
    ],
  );
  assert.deepEqual(files[1].sandbox, {
    sessionId: "t1",
    name: "uploaded.xlsx",
  });
});

test("a hostile image mime cannot inject path characters into the file name", () => {
  const files = collectChatFiles([
    {
      id: "a1",
      role: "assistant",
      content: [
        {
          type: "tool-call",
          toolName: "image_generation",
          result: { image_b64: "AA", image_mime: "image/../x;y" },
        },
      ],
    },
  ]);
  assert.match(files[0].name, /^generated-image\.[a-z0-9]+$/);
});

test("a deleted folder file stays listed: the listing may be cut short, so absence proves nothing", () => {
  const files = collectChatFiles(
    [python("a1", sandboxResult("t1", ["kept.txt"]))],
    [folder("t1")],
  );
  assert.deepEqual(
    files.map((f) => f.name),
    ["kept.txt"],
  );
});

test("an indented fence downloads without the opener's indentation", () => {
  const files = collectChatFiles([
    {
      id: "a1",
      role: "assistant",
      content: [
        {
          type: "text",
          text: "1. Run:\n   ```python\n   def answer():\n       return 42\n   ```\n",
        },
      ],
    },
  ]);
  assert.equal(files[0].text, "def answer():\n    return 42");
});

test("a fence opened right after a list marker closes on its own fence", () => {
  const text = "- ```python\n  print(1)\n  ```\n\n```js\nconsole.log(2)\n```\n";
  const files = collectChatFiles([
    { id: "a1", role: "assistant", content: [{ type: "text", text }] },
  ]);
  assert.deepEqual(
    files.map((f) => [f.name, f.text]),
    [
      ["snippet.py", "print(1)"],
      ["snippet.js", "console.log(2)"],
    ],
  );
});

const fenceText = (text: string) =>
  collectChatFiles([
    { id: "a1", role: "assistant", content: [{ type: "text", text }] },
  ]);

test("a thematic break of repeated list markers scans in linear time", () => {
  const start = performance.now();
  fenceText(`${"-  ".repeat(5000)}\n`);
  assert.ok(performance.now() - start < 200);
});

test("a four-space-indented fence line is code, not a top-level closer", () => {
  const files = fenceText(
    '```python\ndef f():\n    """\n    ```\n    """\n```\n',
  );
  assert.equal(files[0].text, 'def f():\n    """\n    ```\n    """');
});

test("CRLF replies keep their code blocks", () => {
  const files = fenceText("```python\r\nprint(1)\r\n```\r\n");
  assert.equal(files[0].text, "print(1)");
});

test("a fence in a list item's continuation paragraph is found with its indentation removed", () => {
  const files = fenceText(
    "1. Step one\n\n   Then:\n\n   ```python\n   x = 1\n   ```\n",
  );
  assert.deepEqual(
    files.map((f) => [f.name, f.text]),
    [["snippet.py", "x = 1"]],
  );
});

const svgBlock = (title: string, info = "svg live") =>
  `\`\`\`${info}\n<svg viewBox="0 0 9 9">${title && `<title>${title}</title>`}<rect width="9" height="9"/></svg>\n\`\`\``;
const PAGE_BLOCK = "```html live\n<title>Small quiz</title><button>Go</button>\n```";
const ENGLISH = { drawing: "Drawing", page: "Page" };

function liveReply(text: string, metadata: object = { liveReplies: "pages" }) {
  return { id: "a1", role: "assistant", content: [{ type: "text", text }], metadata: { custom: metadata } };
}

test("in a live reply, live blocks are listed by their titles", () => {
  const text = [svgBlock("水循环"), svgBlock("水循环", "svg-live"), svgBlock(""), PAGE_BLOCK, "```py\nx\n```"].join("\n\n");
  const files = collectChatFiles([liveReply(text)], [], { names: ENGLISH, pages: true });
  assert.deepEqual(
    files.map((f) => [f.name, f.kind, f.live?.kind, f.live?.cutOff]),
    [
      ["水循环.svg", "image", "drawing", false],
      ["水循环-2.svg", "image", "drawing", false],
      ["drawing.svg", "image", "drawing", false],
      ["small-quiz.html", "html", "page", false],
      ["snippet.py", "code", undefined, undefined],
    ],
  );
  assert.equal(files[3].text, "<title>Small quiz</title><button>Go</button>");
});

test("standard assistant image parts (imported chats) are listed", () => {
  const files = collectChatFiles([
    {
      id: "a1",
      role: "assistant",
      content: [{ type: "image", image: "data:image/jpeg;base64,AA" }],
    },
  ]);
  assert.deepEqual(
    files.map((f) => [f.name, f.kind, f.dataUrl]),
    [["generated-image.jpg", "image", "data:image/jpeg;base64,AA"]],
  );
});

test("a suffixed name never repeats a name already listed", () => {
  const files = collectChatFiles([
    python(
      "a1",
      sandboxResult("t1", ["data.csv", "sub/data.csv", "data-2.csv"]),
    ),
  ]);
  assert.deepEqual(
    files.map((f) => f.name),
    ["data.csv", "data-2.csv", "data-2-2.csv"],
  );
});

test("remote assistant image URLs are left out", () => {
  const files = collectChatFiles([
    {
      id: "a1",
      role: "assistant",
      content: [{ type: "image", image: "https://example.com/cat.png" }],
    },
  ]);
  assert.equal(files.length, 0);
});

test("scheduleChatFiles yields between messages and matches collectChatFiles", () => {
  const messages = Array.from({ length: 5 }, (_, i) =>
    python(`a${i}`, sandboxResult("t1", [`f${i}.txt`])),
  );
  const folders = [folder("t1", "f0.txt", "extra.txt")];
  const queue: (() => void)[] = [];
  let result: unknown = null;
  scheduleChatFiles(messages, folders, (files) => (result = files), {
    sliceMs: 0,
    schedule: (run) => queue.push(run),
  });
  let slices = 0;
  while (queue.length) {
    assert.equal(result, null);
    queue.shift()?.();
    slices += 1;
  }
  assert.equal(slices, messages.length);
  assert.deepEqual(result, collectChatFiles(messages, folders));
});

test("a cancelled scheduleChatFiles never reports", () => {
  const queue: (() => void)[] = [];
  let reported = false;
  const cancel = scheduleChatFiles(
    [python("a1", sandboxResult("t1", ["a.txt"]))],
    [],
    () => (reported = true),
    { schedule: (run) => queue.push(run) },
  );
  cancel();
  while (queue.length) queue.shift()?.();
  assert.equal(reported, false);
});

test("repeated names get the same suffixes as a fresh search from 2", () => {
  const oldUnique = (name: string, used: Set<string>) => {
    const dot = name.lastIndexOf(".");
    let candidate = name;
    for (let n = 2; used.has(candidate); n += 1) {
      candidate =
        dot > 0
          ? `${name.slice(0, dot)}-${n}${name.slice(dot)}`
          : `${name}-${n}`;
    }
    used.add(candidate);
    return candidate;
  };
  let seed = 7;
  const rand = (n: number) => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed % n;
  };
  const pool = [
    "snippet.py",
    "snippet-2.py",
    "snippet-3.py",
    "notes",
    "notes-2",
  ];
  const messages = Array.from({ length: 60 }, (_, i) =>
    python(`a${i}`, sandboxResult(`t${i}`, [pool[rand(pool.length)]])),
  );
  const used = new Set<string>();
  const expected = messages.map((m) =>
    oldUnique(
      (m.content[0].result as { files: { name: string }[] }).files[0].name,
      used,
    ),
  );
  assert.deepEqual(
    collectChatFiles(messages).map((f) => f.name),
    expected,
  );
});

test("a streaming chat counts every turn but the one being written, whatever its length", () => {
  const turn = (id: string, text: string) => ({
    id,
    role: "assistant",
    content: [{ type: "text", text }],
  });
  const earlier = [turn("a1", "```python\nx = 1\n```"), turn("a2", "plain")];
  assert.equal(settledMessageCount({ isRunning: false, messages: earlier }), 2);
  assert.equal(settledMessageCount({ isRunning: true, messages: [] }), 0);
  const counts = ["", "```py", "```python\ny = 2\n```"].map((text) => {
    const messages = [...earlier, turn("a3", text)];
    const count = settledMessageCount({ isRunning: true, messages });
    assert.deepEqual(
      collectChatFiles(messages.slice(0, count)).map((f) => f.id),
      ["a1:0:0"],
    );
    return count;
  });
  assert.deepEqual(counts, [2, 2, 2]);
});

test("each edit_file receipt adds its diff to the file, oldest first", () => {
  const receipt = (body: string) => ({
    text: `Edited notes.md (1 replacement)\n${body}`,
    sessionId: "s",
    images: [],
  });
  const edit = (id: string, body: string) => ({
    id,
    role: "assistant",
    content: [
      { type: "tool-call", toolName: "edit_file", toolCallId: id, args: { path: "./notes.md" }, result: receipt(body) },
    ],
  });
  const files = collectChatFiles(
    [
      user("u1", "write notes"),
      python("a1", sandboxResult("s", ["notes.md"])),
      user("u2", "fix them"),
      edit("a2", "@@ -1 +1 @@\n-a\n+b"),
      edit("a3", "@@ -2 +2 @@\n-c\n+d\n\nnotes.md has a syntax error now\n    d"),
      edit("a4", "\nnotes.md has a syntax error now"),
    ],
    [folder("s", "notes.md")],
  );
  assert.equal(files.length, 1);
  assert.deepEqual(files[0].edits, ["@@ -1 +1 @@\n-a\n+b", "@@ -2 +2 @@\n-c\n+d"]);
  const bare = collectChatFiles(
    [{ ...edit("a4", ""), content: [{ type: "tool-call", toolName: "edit_file", toolCallId: "x", args: { path: "./notes.md" }, result: { text: "Edited notes.md (1 replacement)", sessionId: "s", images: [] } }] }],
    [folder("s", "notes.md")],
  );
  assert.equal(bare[0].edits, undefined);
});

test("name and size orders flatten the prompt groups; the filter runs first", () => {
  const file = (id: string, name: string, sizeBytes?: number, prompt = "p1"): ChatFile => ({
    id,
    name,
    kind: "file",
    messageId: "m",
    prompt: { id: prompt, text: prompt },
    sizeBytes,
  });
  const files = [file("1", "b10.txt", 5), file("2", "b2.txt", 50, "p2"), file("3", "a.png", 20)];
  const names = (sort: "name" | "size") =>
    arrangeChatFiles(files, "", sort).flatMap((group) => {
      assert.equal(group.flat, true);
      return group.files.map((f) => f.name);
    });
  assert.deepEqual(names("name"), ["a.png", "b2.txt", "b10.txt"]);
  assert.deepEqual(names("size"), ["b2.txt", "a.png", "b10.txt"]);
  assert.equal(arrangeChatFiles(files, "", "newest").length, 2);
  const onlyText = arrangeChatFiles(files, "", "name", (f) => f.name.endsWith(".txt"));
  assert.deepEqual(onlyText[0].files.map((f) => f.id), ["2", "1"]);
  assert.deepEqual(arrangeChatFiles(files, "zzz", "size"), []);
  const snippet = (id: string, text: string): ChatFile => ({ ...file(id, `${id}.txt`), text });
  const bySize = arrangeChatFiles([snippet("ascii", "abc"), snippet("cjk", "你好")], "", "size");
  assert.deepEqual(bySize[0].files.map((f) => f.id), ["cjk", "ascii"]);
});
