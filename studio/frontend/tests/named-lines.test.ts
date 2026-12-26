// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { addNamedLines } from "../src/features/chat/named-lines.ts";
import { attachmentContentText } from "../src/features/chat/utils/pasted-text.ts";
import { readSrc } from "./helpers/kit.ts";

const rows = (prefix: string, count: number) => Array.from({ length: count }, (_, i) => `${prefix}_${i + 1}`).join("\n");
const file = (name: string, text: string, pasted = false) => ({
  type: "document",
  content: [{ type: "text", text: attachmentContentText(name, text, pasted) }],
});
const user = (text: string, ...attachments: ReturnType<typeof file>[]) => ({
  role: "user",
  content: [{ type: "text", text }],
  attachments,
});
const added = (...messages: ReturnType<typeof user>[]) => {
  const sent = [...messages];
  addNamedLines(sent);
  const extra = sent.at(-1)!.attachments.slice(messages.at(-1)!.attachments.length);
  const text = extra.map((attachment) => attachment.content[0].text).join("\n");
  return [...text.matchAll(/<attachment_lines name=(.*?)>\n([\s\S]*?)\n<\/attachment_lines>/g)].map(([, name, lines]) => [name, lines]);
};
const numbers = (count: number) => Array.from({ length: count }, (_, i) => i + 1).join(", ");
const code = file("app.py", rows("row", 182));
const row = (n: number, prefix = "row") => `Line ${n}:\n${prefix}_${n}`;
const span = (a: number, b: number) =>
  `Lines ${a}-${b}:\n${Array.from({ length: b - a + 1 }, (_, i) => `row_${a + i}`).join("\n")}`;
const lines = (...parts: string[]) => [["app.py", parts.join("\n")]];
const util = file("util.py", rows("util", 50));
const inUtil = (n: number) => ["util.py", row(n, "util")];
const expect = (want: string[][], files: ReturnType<typeof file>[], questions: string[]) => {
  for (const question of questions) assert.deepEqual(added(user(question, ...files)), want, question);
};
const reply = (text: string, toolName?: string, result?: unknown) => ({ ...user(""), role: "assistant", content: [{ type: "text", text, toolName, result }] });
const aside = (main: ReturnType<typeof user>[], ...side: ReturnType<typeof user>[]) => {
  addNamedLines(side, main);
  return side.map(({ attachments }) => attachments.at(-1)?.content[0].text.split("\n").slice(0, 3).join(" "));
};

test("a named line reaches the model beside its number, in every language of the page", () => {
  expect(lines(row(90)), [code], [
    ...["What does line 90 do?", "I get an error at line 90, column 5. Why?", "Explain line no. 90", "What does the 90th line do?"],
    ...["Why app.py:90?", "app.py#L90 looks wrong"],
    ...["Was macht Zeile 90?", "Was macht die 90. Zeile?"],
    ...["¿Qué hace la línea 90?", "que hace la linea 90", "Cosa fa la riga 90?", "O que faz a linha 90?"],
    ...["Que fait la ligne n° 90 ?", "Que fait la 90e ligne ?"],
    ...["Wat doet regel 90?", "Vad gör rad 90?"],
    ...["Co robi linia 90?", "Co jest w wierszu 90?", "Co je na řádku 90?"],
    ...["Что в строке № 90?", "Что делает 90-я строка?", "Що в рядку 90?"],
    ...["Satır 90 ne yapıyor?", "90. satır ne yapıyor?"],
    ...["Dòng thứ 90 làm gì?", "Apa fungsi baris ke-90?"],
    ...["ماذا يوجد في السطر رقم ٩٠؟", "خط ۹۰ چه کار می‌کند؟", "מה יש בשורה 90?"],
    ...["लाइन ९० क्या करती है?", "90वीं पंक्ति क्या करती है?"],
    ...["บรรทัดที่ 90 ทำอะไร", "９０行目を説明して", "第90行是什么意思?", "請解釋第 90 行"],
    ...["90번째 줄은 뭐 하는 거야?", "90번 줄 설명해줘", "90행은 무엇을 하나요?"],
  ]);
});

test("two lines stay two and a range stays a range", () => {
  expect(lines(row(12), row(40)), [code], [
    ...["Compare lines 12 and 40", "Compare line 12 and line 40", "Vergleiche Zeilen 12 und 40", "Compara las líneas 12 y 40"],
    ...["Porovnej řádky 12 a 40", "12. ve 40. satır", "قارن بين الأسطر 12 و 40", "השווה שורות 12 ו-40"],
    ...["12行目と40行目を比べて", "比较第12行和第40行", "比较第12、40行", "12번째 줄과 40번째 줄"],
  ]);
  expect(lines(span(12, 40)), [code], [
    ...["Explain lines 12-40", "Explain lines 40 to 12", "Explain line 12 to line 40", "Leg regel 12 tot 40e regel uit", "app.py:12-40", "app.py#L12-L40"],
    ...["Leg regels 12 tot en met 40 uit", "Förklara rader 12 till och med 40", "Förklara rader 12 t.o.m. 40"],
    ...["Explica las líneas 12 a 40", "Explica de la línea 12 a la 40", "Vysvětli řádky 12 až 40", "строки с 12 по 40"],
    ...["12行目から40行目を説明して", "12〜40行目", "解释第12到40行", "解释第12行到第40行", "12~40번째 줄 설명해줘"],
  ]);
  expect(lines(row(3), row(12), row(40)), [code], ["lines 3, 12, and 40"]);
  expect(lines(span(3, 5), row(12)), [code], ["lines 3 to 5 and 12"]);
});

test("a follow-up reads the file sent before", () => {
  const first = user("What is this?", code);
  const notes = file("notes.txt", rows("note", 20));
  const notebook = file("a.ipynb", rows("cell", 100));
  const paste = file("Paste.txt", rows("paste", 100), true);
  const edited = file("app.py", rows("new", 100));
  const comments = { type: "document", content: [{ type: "text", text: '<document_annotations file="app.py">\n1. x\n</document_annotations>' }] };
  const picture = { type: "image", content: [{ type: "text", text: "a.png" }] };
  assert.deepEqual(added(first, user("And line 12?")), lines(row(12)));
  assert.deepEqual(added(first, user("And this?", notes), user("line 12?")), [["notes.txt", row(12, "note")]]);
  assert.deepEqual(added(first, user("Explain line 12 of this notebook", paste, notebook)), []);
  assert.deepEqual(added(first, user("And this?", notebook), user("And line 12?")), []);
  assert.deepEqual(added(first, user("And this?", notebook), user("line 12 of app.py?")), lines(row(12)));
  assert.deepEqual(added(first, user("Fix line 12", comments, picture)), lines(row(12)));
  assert.deepEqual(added(first, user("Now?", edited), user("line 12?")), [["app.py", row(12, "new")]]);
});

test("a side chat reads the main chat's files as they were when it asked, and keeps its own", () => {
  const at = (minute: number, message: ReturnType<typeof user>) => ({ ...message, createdAt: new Date(2026, 0, 1, 0, minute) });
  const first = at(1, user("What is this?", code));
  const other = file("other.py", rows("other", 50));
  const edited = file("app.py", rows("new", 100));
  const [in12, in13, new13] = ["row_12", "row_13", "new_13"].map((text) => `<attachment_lines name=app.py> Line ${text.slice(4)}: ${text}`);
  const same = at(4, user("And line 13 of the same file?"));
  assert.deepEqual(aside([first], user("And line 12?")), [in12]);
  assert.deepEqual(aside([first, at(3, user("Now?", edited))], at(2, user("And line 12?")), same), [in12, new13]);
  assert.deepEqual(aside([first, at(3, user("Now?", edited, other))], at(2, user("line 12 of app.py?")), same), [in12, new13]);
  assert.deepEqual(aside([first, at(3, user("And this?", other))], at(2, user("line 12?")), same), [in12, in13]);
  assert.match(aside([first, at(3, user("Now?", other))], at(2, user("What is this?", util)), same)[1]!, /name=util\.py> Line 13: util_13$/);
  assert.deepEqual(aside([first, user("And this", util), user("line 12 of app.py?")], user("And line 13 of the same file?")), [in13]);
  assert.deepEqual(aside([first, user("line 12 of other.py?")], user("And line 13 of the same file?")), [undefined]);
});

test("project files of one name in two folders stay two files", () => {
  const at = (path: string, prefix: string) => ({ ...file("config.py", rows(prefix, 50)), projectPlace: { sessionId: "s", file: path } });
  const sent = [user("What is this?", at("src/config.py", "src")), user("And this?", at("tests/config.py", "tests"))];
  const [inSrc, inTests] = [["src/config.py", row(3, "src")], ["tests/config.py", row(3, "tests")]];
  for (const name of ["src/config.py", "./src/config.py", "src\\config.py", "/home/me/app/src/config.py"]) {
    assert.deepEqual(added(...sent, user(`What does line 3 of ${name} do?`)), [inSrc], name);
    assert.deepEqual(added(...sent, user(`Why ${name}:3?`)), [inSrc], name);
  }
  assert.deepEqual(added(...sent, user("line 3 of config.py?")), [inSrc, inTests]);
  assert.deepEqual(added(...sent, user("line 3?")), [inTests]);
  assert.deepEqual(added(...sent, user("line 3 of docs/config.py?")), []);
  assert.deepEqual(added(...sent, user("Now?", at("src/config.py", "new")), user("line 3 of src/config.py?")), [["src/config.py", row(3, "new")]]);
  assert.deepEqual(added(...sent, reply("", "edit_file", "Edited ./src/config.py (1 replacement)"), user("line 3 of config.py?")), [inTests]);
});

test("a file the model has edited since adds none of its old lines", () => {
  const sent = [user("Read these", util, code), user("Fix line 12 of app.py")];
  const browser = (text: string) => reply("", "browser_edit_file", `<untrusted_web_content>\nFile: app.py\n${text}\n</untrusted_web_content>\n`);
  for (const edit of [
    reply("", "edit_file", "Edited ./src/app.py (1 replacement)\n@@ -12 +12 @@\n-row_12\n+x"),
    reply("", "edit_file", { text: "Created app.py (100 lines)", files: [] }),
    browser("Edited from line 12. The panel shows it.\n12\tx"),
  ]) {
    assert.deepEqual(added(...sent, edit, user("What does line 12 do now?")), []);
    assert.deepEqual(added(...sent, edit, user("What does line 12 of app.py do now?")), []);
    assert.deepEqual(added(...sent, edit, user("line 12 of util.py?")), [inUtil(12)]);
    assert.deepEqual(added(...sent, edit, user("Now?", file("app.py", rows("new", 100))), user("line 12?")), [["app.py", row(12, "new")]]);
  }
  for (const other of [
    reply("", "edit_file", "Error: old_string not found in 'app.py'."),
    reply("", "edit_file", "Edited ./other.py (1 replacement)"),
    browser("The file already reads that way; nothing changed."),
    reply("", "python", "Edited app.py (1 replacement)"),
    reply("", "edit_file"),
  ]) {
    assert.deepEqual(added(...sent, other, user("line 12?")), lines(row(12)));
  }
});

test("a follow-up is about the file named last", () => {
  const sent = [user("Read these", code), user("And this", util)];
  const shot = { type: "image", content: [{ type: "text", text: "" }] };
  assert.deepEqual(added(...sent, user("line 90 of app.py?"), user("And line 91 of the same file?")), lines(row(91)));
  assert.deepEqual(added(...sent, user("What is app.py for?", shot), user("Line 12?")), lines(row(12)));
  assert.deepEqual(added(...sent, user("line 12 of other.py?"), user("And line 13 of the same file?")), []);
  assert.deepEqual(added(...sent, user("line 12 of other.py?"), user("And line 13 of app.py?"), user("Line 14?")), lines(row(14)));
  assert.deepEqual(added(...sent, user("line 90 of app.py?"), user("And here?", util), user("Line 12?")), [inUtil(12)]);
  assert.deepEqual(added(user("Read this", code), user("Does app.py use this?", util), user("Line 12?")), [inUtil(12), ...lines(row(12))]);
});

test("a line that may be of a snippet or a code block since the file is left alone", () => {
  const first = user("What is this?", code);
  const snippet = `\`\`\`python\n${rows("mine", 12)}\n\`\`\``;
  const [line4, line12] = [user("What does line 4 do?"), user("What does line 12 do?")];
  for (const chat of [
    [first, user(`Now this:\n${snippet}\nWhat does line 4 do?`)],
    [first, user(snippet), line4],
    [first, reply(`Here it is:\n${snippet}`), line12],
    [first, reply(snippet.replaceAll("```", "~~~")), line12],
    [first, reply(`~~~\n${rows("mine", 12)}`), line12],
  ]) {
    assert.deepEqual(added(...chat), []);
  }
  assert.deepEqual(added(first, reply(snippet), user("What does line 13 do?")), lines(row(13)));
  assert.deepEqual(added(first, reply(snippet), user("What does line 5 of app.py do?")), lines(row(5)));
  assert.deepEqual(added(first, reply(snippet), user("And this one? Line 5", code)), lines(row(5)));
  assert.deepEqual(aside([first, reply(snippet)], line4), [undefined]);
});

test("with several files, the line comes from the file the question names, else from each that has it", () => {
  const both = [code, util];
  expect([inUtil(40)], both, ["What is line 40 of util.py?", "In util.py, what does line 40 do?"]);
  expect([...lines(row(40)), inUtil(40)], both, ["What is line 40?", "Compare line 40 of app.py and util.py", "Do app.py and util.py differ at line 40?"]);
  expect(lines(row(90)), both, ["What is line 90?"]);
  expect([...lines(row(3)), inUtil(4)], both, [
    ...["Compare line 3 of app.py\nwith line 4 of util.py", "Compare line 3 of app.py with line 4 of util.py", "line 3 in app.py, line 4 in util.py"],
    ...["In app.py line 3 and in util.py line 4", "app.py line 3 against line 4 of util.py", "Compare line 3 of app.py against util.py line 4"],
    ...["Compare line 3 of app.py and util.py line 4", "Compare app.py:3 with util.py line 4", "Unlike util.py, line 3 of app.py. And util.py line 4"],
    ...["Vergleiche Zeile 3 von app.py mit Zeile 4 von util.py", "app.pyの3行目とutil.pyの4行目を比べて", "比较app.py的第3行和util.py的第4行", "app.py의 3번째 줄과 util.py의 4번째 줄"],
  ]);
  expect([...lines(row(3), row(5)), inUtil(4)], both, ["In app.py lines 3 and 5, in util.py line 4"]);
  expect([["util.py", `${row(3, "util")}\n${row(4, "util")}`], ...lines(row(4))], both, ["Explain app.py, then line 3 of util.py and line 4."]);
  expect([inUtil(4), ...lines(row(3))], both, ["Compare line 3 of app.py with util.py:4"]);
  expect([...lines(row(3)), inUtil(5)], both, ["line 3 of app.py, line 4 of other.py, line 5 of util.py"]);
  const mine = file("my app.py", rows("mine", 50));
  expect([["my app.py", row(3, "mine")], inUtil(4)], [...both, mine], ["line 3 of my app.py vs line 4 of util.py"]);
  expect([["my app.py", row(3, "mine")]], [code, mine], ["my app.py:3", "What is line 3 of my app.py?", "my app.py#L3?\nwhy"]);
  expect([...lines(row(3)), ["App.py", row(3, "upper")]], [code, file("App.py", rows("upper", 50))], ["App.py:3"]);
  const pasted = file("Traceback.txt", rows("trace", 200), true);
  expect(lines(row(90)), [code, pasted], ["What is line 90?"]);
  expect([["Traceback.txt", row(90, "trace")]], [pasted], ["What is line 90?"]);
});

test("a question or an error message about another file adds none of its lines", () => {
  const frames = ['"/usr/lib/python3.12/runpy.py", line 12, in run', '"<frozen importlib._bootstrap>", line 24', '"/usr/bin/tool", line 8', '"/home/me/app.py", line 90'];
  expect(lines(row(90)), [code], [`Why does this fail?\n${frames.map((frame) => `  File ${frame}`).join("\n")}\nValueError: bad`]);
  expect([], [code], [
    ...["deploy.sh: line 12: syntax error", "PHP Fatal error: x in /var/www/index.php on line 12", "SyntaxError: invalid syntax (other.py, line 12)"],
    ...["died at build.pl line 12.", "other.py:12: error", "app.py.bak: line 12: bad", ".env: line 12: syntax error", 'File "/srv/myapp.py", line 12, in run'],
    ...['File "/srv/app.py.orig", line 12, in run', 'File "/srv/別app.py", line 12, in main', 'app.py fails: File "/usr/lib/other.py", line 12, in run'],
    ...["What does line 12 of other.py do?", "Why does line 12 of the file other.py fail?", "What is line 12 in file `other.py`?", "Was macht Zeile 12 in der Datei other.py?"],
    ...["In the file other.py, what does line 12 do?", "In my other.py file, what does line 12 do?", "In analysis.ipynb, line 12 fails"],
    ...["I attached app.py, but why does line 12 of the file other.py fail?", "app.py is fine, yet other.py: line 12: bad", "app.pyではなくother.pyの12行目"],
    ...["What does line 12 of app.py.bak do?", "What does line 12 of report.pdf say?", "Unlike app.py, what does line 12 of report.docx say?", "line 12 of notes.epub"],
    ...["What does line 12 of .env do?", "What does line 12 of config/settings.unknown do?"],
    ...["What does line 12 of C:\\src\\other.py do?", 'What does line 12 of "C:\\src\\other.py" do?', "What does line 12 of the file C:\\src\\other.py do?"],
    ...["Explain line 12 to 40th line of other.py", "line 12th line of other.py", `Explain lines ${numbers(150)} of other.py`],
  ]);
  expect(lines(row(12)), [code], [
    ...["app.py:12:5: error: bad", 'File "/srv/app.py", line 12, called from other.py', "In app.py, why does line 12 import other.py?"],
    ...["Compare line 12 of app.py with line 30 of other.py", "In app.py line 12 and in other.py line 30", "Unlike other.py, line 12 of app.py fails"],
    ...["app.py的第12行", "解释第12行在app.py中的作用"],
  ]);
});

test("a line past the end says where the file ends, and an empty line says so", () => {
  expect(lines("There is no line 500. The last line is 182."), [code], ["What does line 500 do?"]);
  expect(lines(span(180, 182)), [code], ["Explain lines 180-200"]);
  const windows = file("a.txt", "one\r\n\r\nthree\r\n");
  expect([["a.txt", "Line 1:\none\nLine 2:\n(empty)"]], [windows], ["lines 1 and 2?"]);
  expect([["a.txt", "There is no line 4. The last line is 3."]], [windows], ["line 4?"]);
});

test("a very long line or range is cut instead of doubling the file", () => {
  const minified = file("app.min.js", "x".repeat(500_000));
  assert.ok(added(user("What does line 1 do?", minified))[0][1].length < 8100);
  const [[, body]] = added(user("Explain lines 1-5000", file("big.py", rows("row", 5000))));
  assert.ok(body.length < 8100);
  assert.equal(body.split("\n")[0], `Lines 1-${body.split("\n").length - 1}:`);
});

test("a question that names no line is sent as it was", () => {
  for (const message of [
    ...[
      ...["What is this file?", "Write 2 lines, 40 characters each", "Summarize it in 10 lines", "Fasse das in 5 Zeilen zusammen"],
      ...["10行で要約して", "写90行代码", "40줄로 요약해줘", "이 코드 실행 3번 해줘", "부산 여행 3박 4일 일정 짜줘", "2025 행사 계획 써줘"],
      ...["Does it use L2 loss? Will it run on an L40S?", "Is the deadline 2024? Radeon 7900, pipeline 3, multi-line 5", "Plot a line 3D chart", "It is version 3.12"],
      ...["Explain the 1,090th line", "Was macht die 1.090. Zeile?", "1,090行目を説明して"],
    ].map((question) => user(question, code)),
    ...["a.ipynb", "a.epub", "Large.PDF"].map((name) => user("What does line 90 do?", file(name, rows("page", 100)))),
    user("What does line 90 do?"),
  ]) {
    assert.deepEqual(added(message), [], message.content[0].text);
  }
});

test("long pastes are read in linear time", () => {
  const big = file("app.py", rows("row", 2000));
  const long = numbers(12_000).slice(0, 50_000);
  const frames = (name: string) => Array.from({ length: 2000 }, (_, i) => `  File "${name}", line ${i + 1}, in f${i}`).join("\n");
  const took = (...asked: string[]) => {
    const messages = [user("What is this?", big), ...asked.map((text) => user(text))];
    const start = process.cpuUsage();
    addNamedLines(messages);
    return process.cpuUsage(start).user / 1000;
  };
  took("What does line 90 do?");
  for (const text of [
    `line ${"1, ".repeat(1000)}x`,
    `line${" ".repeat(1000)}x 1`,
    `line 5${" ".repeat(1000)}x`,
    long,
    `lines ${long}`,
    `lines ${long}x`,
    `lines ${long.replaceAll(" ", "")}`,
    frames("app.py"),
    frames("other.py"),
    "linea 1a ".repeat(5000),
    "1行、".repeat(12_000),
    "1行目、".repeat(12_000),
    "1st line, ".repeat(5000),
    "पंक्ति".repeat(8000),
  ]) {
    const ms = took(text);
    assert.ok(ms < 1000, `${text.slice(0, 20)}: ${ms} ms`);
  }
  const chat = Array.from({ length: 300 }, (_, i) => `Step ${i} took ${i * 3} s and 2 or 3 tries. `.repeat(30).slice(0, 1000));
  const ms = took(...chat);
  assert.ok(ms < 1000, `300 messages: ${ms} ms`);
});

test("the reply and the token count both send the named lines, and a side chat reads the main chat's files", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /pruneOutboundHistory\(messages, true\);\s*addNamedLines\(survivingMessages\);/);
  assert.match(adapter, /pruneOutboundHistory\(messages, replayReasoning\);\s*addNamedLines\(survivingMessages, mainMessages\);/);
});
