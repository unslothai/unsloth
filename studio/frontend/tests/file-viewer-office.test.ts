// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { DOMParser } from "@xmldom/xmldom";
import { strToU8, unzipSync, zipSync } from "fflate";

import { cellsText, formatNumber, readDelimited, readPptx, readXlsx, withDelimiter } from "../src/components/file-viewer/office.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

{
  const proto = Object.getPrototypeOf(new DOMParser().parseFromString("<a/>", "application/xml").documentElement);
  const element = (node: Node | null): Element | null => {
    while (node && node.nodeType !== 1) node = node.nextSibling;
    return node as Element | null;
  };
  Object.defineProperties(proto, {
    firstElementChild: { get: function (this: Element) { return element(this.firstChild); } },
    nextElementSibling: { get: function (this: Element) { return element(this.nextSibling); } },
    parentElement: { get: function (this: Element) { return this.parentNode?.nodeType === 1 ? this.parentNode : null; } },
    children: {
      get: function (this: Element) {
        const out: Element[] = [];
        for (let node = this.firstElementChild; node; node = node.nextElementSibling) out.push(node);
        return out;
      },
    },
  });
  (globalThis as { DOMParser?: unknown }).DOMParser = DOMParser;
}

const MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const PKG = "http://schemas.openxmlformats.org/package/2006/relationships";
const rels = (items: string) => strToU8(`<Relationships xmlns="${PKG}">${items}</Relationships>`);

function workbook(sheet: string, extra: Record<string, Uint8Array> = {}): Uint8Array {
  return zipSync({
    "xl/workbook.xml": strToU8(
      `<workbook xmlns="${MAIN}" xmlns:r="${REL}"><sheets><sheet name="One" sheetId="1" r:id="rId1"/></sheets></workbook>`,
    ),
    "xl/_rels/workbook.xml.rels": rels(`<Relationship Id="rId1" Type="${REL}/worksheet" Target="worksheets/sheet1.xml"/>`),
    "xl/worksheets/sheet1.xml": strToU8(sheet),
    ...extra,
  });
}

const PACKED_SIZE = 20;
const UNPACKED_SIZE = 24;

function declareSize(zip: Uint8Array, name: string, size: (size: number) => number, field = UNPACKED_SIZE): Uint8Array {
  const view = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
  for (let i = 0; i < zip.length - 46; i++) {
    if (view.getUint32(i, true) !== 0x02014b50) continue;
    if (new TextDecoder().decode(zip.subarray(i + 46, i + 46 + view.getUint16(i + 28, true))) === name) {
      view.setUint32(i + field, size(view.getUint32(i + field, true)), true);
      return zip;
    }
  }
  throw new Error(`no entry ${name}`);
}

const declareHuge = (zip: Uint8Array, name: string) => declareSize(zip, name, () => 0xfffffff0);

test("number formats", () => {
  const cases: [number, string, string][] = [
    [1234567.891, "#,##0.00", "1,234,567.89"],
    [-5, "#,##0.00;(#,##0.00)", "(5.00)"],
    [1.5, "# ?/?", "1 1/2"],
    [-1.5, "# ?/?;(# ?/?)", "(1 1/2)"],
    [45000, "yyyy-mm-dd", "2023-03-15"],
    [12.5, '0.00 "kg; net"', "12.50 kg; net"],
    [1, '"A_B"0', "A_B1"],
    [1234, '0.00E+00 "kg"', "1.23E+03 kg"],
    [-1234, "0.00E+00;(0.00E+00)", "(1.23E+03)"],
    [0.0123, "0.00E+00%", "1.23E+00%"],
    [1.5 / 86400, "[h]:mm:ss.00", "0:00:01.50"],
    [1 / 24, '[h]:mm "hours"', "1:00 hours"],
    [1 / 24, "[h]:m:s", "1:0:0"],
    [0.125, "# ?/?%", "12 1/2%"],
    [125000, "# ?/?,", "125"],
    [1.5, '0 "0/0"', "2 0/0"],
    [0.01, "0%%", "100%%"],
    [12345, "##0.0E+0", "12.3E+3"],
    [0.00123, "##0.0E+0", "1.2E-3"],
    [12.345, ".00", "12.35"],
    [0.5, ".00", ".50"],
    [3.5, '"$".00', "$3.50"],
  ];
  for (const [value, format, expected] of cases) assert.equal(formatNumber(value, format), expected, format);
});

test("number formats round a written half up, as Excel does", () => {
  const cases: [number, string, string][] = [
    [1.005, "0.00", "1.01"],
    [2.675, "#,##0.00", "2.68"],
    [-2.675, "#,##0.00;(#,##0.00)", "(2.68)"],
    [1.45, "0.0", "1.5"],
    [0.615, '"$"0.00', "$0.62"],
    [1234.5675, "#,##0.000", "1,234.568"],
    [2.674, "0.00", "2.67"],
    [9.995, "0.00", "10.00"],
    [1.005, "0.00E+00", "1.01E+00"],
    [9.995, "0.00E+00", "1.00E+01"],
    [70865000000, "##0.00E+00", "70.87E+09"],
    [0.00012, "##0.0E+0", "120.0E-6"],
    [1000000000000001, "0", "1000000000000001"],
    [1000000000000001, "#,##0.00", "1,000,000,000,000,001.00"],
  ];
  for (const [value, format, expected] of cases) assert.equal(formatNumber(value, format), expected, `${value} ${format}`);
});

test("xlsx: amounts use the thousands and decimal signs of the reader's region, on screen and for the model", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const formats: [number, string][] = [
    [27300, "#,##0\\ &quot;€&quot;"],
    [1455, "#,##0"],
    [-1234567.891, "#,##0.00;(#,##0.00)"],
    [1.989, "General"],
    [0.125, "0.0%"],
    [1234, "0.00E+00"],
    [1.5 / 86400, "[h]:mm:ss.0"],
    [1.5 / 86400, "mm:ss.0"],
    [1.5, "# ?/?"],
    [1, "&quot;v1.0,2 &quot;0"],
    [45000, "dd.mm.yyyy"],
  ];
  const sheet = `<worksheet xmlns="${MAIN}"><sheetData><row r="1">${formats.map(([value], i) => `<c s="${i}"><v>${value}</v></c>`).join("")}</row></sheetData></worksheet>`;
  const styles =
    `<styleSheet xmlns="${MAIN}"><numFmts>${formats.map(([, code], i) => `<numFmt numFmtId="${164 + i}" formatCode="${code}"/>`).join("")}</numFmts>` +
    `<cellXfs>${formats.map((_, i) => `<xf numFmtId="${164 + i}"/>`).join("")}</cellXfs></styleSheet>`;
  const book = workbook(sheet, { "xl/styles.xml": strToU8(styles) });
  const { NumberFormat } = Intl;
  const shown = async (region: string) => {
    Intl.NumberFormat = function (locale?: string, options?: Intl.NumberFormatOptions) {
      return new NumberFormat(locale ?? region, options);
    } as typeof Intl.NumberFormat;
    try {
      const cells = (await readXlsx(book))[0]!.rows[0]!.map((cell) => cell!.text);
      const sent = await extractOfficeAttachmentText(new File([new Uint8Array(book)], "a.xlsx"), "XLSX");
      assert.equal(sent, `Sheet: One\n${cells.join("\t")}`, region);
      return cells;
    } finally {
      Intl.NumberFormat = NumberFormat;
    }
  };
  const rest = ["1 1/2", "v1.0,2 1", "15.03.2023"];
  const american = ["27,300 €", "1,455", "(1,234,567.89)", "1.989", "12.5%", "1.23E+03", "0:00:01.5", "00:01.5", ...rest];
  const german = ["27.300 €", "1.455", "(1.234.567,89)", "1,989", "12,5%", "1,23E+03", "0:00:01,5", "00:01,5", ...rest];
  for (const region of ["en-US", "en-GB", "es-MX", "ja-JP", "en-IN", "fa-IR", "ar-EG"]) assert.deepEqual(await shown(region), american, region);
  for (const region of ["de-DE", "es-ES", "it-IT", "pt-BR", "tr-TR"]) assert.deepEqual(await shown(region), german, region);
  assert.deepEqual((await shown("fr-FR")).slice(0, 4), ["27\u202f300 €", "1\u202f455", "(1\u202f234\u202f567,89)", "1,989"]);
  // Newer language data writes the Swiss thousands sign as ' instead of ’.
  const swiss = new NumberFormat("de-CH").format(1234567)[1];
  assert.deepEqual((await shown("de-CH")).slice(0, 4), [`27${swiss}300 €`, `1${swiss}455`, `(1${swiss}234${swiss}567.89)`, "1.989"]);
  const storage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: { getItem: () => '["de-DE"]' } });
  try {
    assert.deepEqual(await shown("en-US"), german);
  } finally {
    if (storage) Object.defineProperty(globalThis, "localStorage", storage);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
  }
});

test("xlsx: reads only the parts and rows it keeps", async () => {
  let rows = "";
  for (let r = 1; r <= 5200; r++) {
    rows += `<x:row r="${r}"><x:c r="A${r}"><x:v>${r}</x:v></x:c><x:c r="B${r}" t="inlineStr"><x:is><x:t>${"x".repeat(200)}</x:t></x:is></x:c></x:row>`;
  }
  const zip = workbook(`<x:worksheet xmlns:x="${MAIN}"><x:sheetData>${rows}</x:sheetData></x:worksheet>`, {
    "customXml/item1.xml": strToU8("<x/>"),
  });
  const [sheet] = await readXlsx(declareHuge(zip, "customXml/item1.xml"));
  assert.equal(sheet?.rows.length, 5000);
  assert.equal(sheet?.truncated, true);
});

function rowsOf(count: number, text: (r: number) => string, tail = "</sheetData>"): string {
  const rows = Array.from({ length: count }, (_, r) => `<row r="${r + 1}"><c t="inlineStr"><is><t>${text(r)}</t></is></c></row>`);
  return `<worksheet xmlns="${MAIN}"><sheetData>${rows.join("")}${tail}</worksheet>`;
}

test("xlsx: a long sheet is unpacked no further than its last kept row", async () => {
  const sheet = rowsOf(40_000, (r) => `${r} ${"lorem ipsum ".repeat(10)}`);
  const read = async (damaged: boolean) => {
    const zip = workbook(sheet);
    // Only a reader that goes on past the kept rows runs into the damage.
    if (damaged) zip.fill(0xff, zip.length >> 1, (zip.length >> 1) + 64);
    return (await readXlsx(zip))[0]!;
  };
  const whole = await read(false);
  assert.equal(whole.rows.length, 5000);
  assert.equal(whole.truncated, true);
  assert.deepEqual(await read(true), whole);
});

test("xlsx: the rows and the cut note of a long sheet do not depend on where unpacking stops", async () => {
  const text = (r: number) => `${r} ${"x".repeat(300)}`;
  const cases: [string, number, boolean][] = [
    [rowsOf(5000, text), 5000, false],
    [rowsOf(5001, text), 5000, true],
    [rowsOf(4000, text), 4000, false],
    [rowsOf(5000, text, `<!--${"</row>".repeat(300_000)}--></sheetData>`), 5000, false],
    [rowsOf(4000, text, `<!--${"</sheetData>".repeat(200_000)}--><row r="4001"><c><v>1</v></c></row></sheetData>`), 4001, false],
    [rowsOf(5000, text, `</sheetData><x>${"<row></row>".repeat(200_000)}</x>`), 5000, false],
  ];
  for (const [index, [sheet, rows, truncated]] of cases.entries()) {
    const [read] = await readXlsx(workbook(sheet));
    assert.deepEqual([read?.rows.length, read?.truncated], [rows, truncated], `case ${index}`);
    assert.equal(read?.rows[3999]?.[0]?.text, text(3999));
  }
});

test("xlsx: a workbook over the unpacked limit stays refused, though little of it would be unpacked", async () => {
  const count = 5;
  const list = (item: (n: number) => string) => Array.from({ length: count }, (_, n) => item(n)).join("");
  const sheet = strToU8(rowsOf(5001, () => "x", `<!--${" ".repeat(50 * 1024 * 1024)}--></sheetData>`));
  const zip = zipSync({
    "xl/workbook.xml": strToU8(
      `<workbook xmlns="${MAIN}" xmlns:r="${REL}"><sheets>${list((n) => `<sheet name="S${n}" r:id="r${n}"/>`)}</sheets></workbook>`,
    ),
    "xl/_rels/workbook.xml.rels": rels(list((n) => `<Relationship Id="r${n}" Type="${REL}/worksheet" Target="s${n}.xml"/>`)),
    ...Object.fromEntries(Array.from({ length: count }, (_, n) => [`xl/s${n}.xml`, sheet])),
  }, { level: 1 });
  await assert.rejects(async () => readXlsx(zip), /too large to preview/);
});

test("xlsx: a sheet that lost its last rows is never shown as complete", async () => {
  const part = "xl/worksheets/sheet1.xml";
  const half = (size: number) => size >> 1;
  for (const [count, pad] of [[300, 1], [4000, 400]] as const) {
    const sheet = rowsOf(count, (r) => `${r} ${"x".repeat(pad)}`);
    const stored = () => zipSync(unzipSync(workbook(sheet)), { level: 0 });
    const cases: [string, Uint8Array, boolean][] = [
      ["whole", workbook(sheet), false],
      ["whole, stored", stored(), false],
      ["whole, spaced close", workbook(sheet.replace("</sheetData>", "</sheetData >")), false],
      ["declared too small", declareSize(workbook(sheet), part, half), true],
      ["declared empty", declareSize(workbook(sheet), part, () => 0), true],
      ["stored, packed size too small", declareSize(stored(), part, half, PACKED_SIZE), true],
      ["XML ends early", workbook(sheet.slice(0, sheet.length >> 1)), true],
    ];
    for (const [name, zip, truncated] of cases) {
      const [read] = await readXlsx(zip);
      assert.equal(read?.truncated, truncated, `${name}, ${count} rows`);
      assert.equal(read!.rows.length < count, truncated, `${name}, ${count} rows`);
    }
  }
  for (const sheet of [`<worksheet xmlns="${MAIN}"><sheetData/></worksheet>`, `<chartsheet xmlns="${MAIN}"/>`]) {
    assert.equal((await readXlsx(workbook(sheet)))[0]?.truncated, false);
  }
});

test("xlsx: a stored sheet counts at its real size, whatever it declares", async () => {
  const list = (item: (n: number) => string) => Array.from({ length: 5 }, (_, n) => item(n)).join("");
  const zip = zipSync({
    "xl/workbook.xml": strToU8(
      `<workbook xmlns="${MAIN}" xmlns:r="${REL}"><sheets>${list((n) => `<sheet name="S${n}" r:id="r${n}"/>`)}</sheets></workbook>`,
    ),
    "xl/_rels/workbook.xml.rels": rels(list((n) => `<Relationship Id="r${n}" Type="${REL}/worksheet" Target="s.xml"/>`)),
    "xl/s.xml": strToU8(rowsOf(1, () => "x", `<!--${" ".repeat(50 * 1024 * 1024)}--></sheetData>`)),
  }, { level: 0 });
  await assert.rejects(async () => readXlsx(declareSize(zip, "xl/s.xml", () => 1)), /too large to preview/);
});

// Each look at the clock is 10 ms later, so a read pauses after every few rows on any machine.
async function withSlowClock<T>(run: () => Promise<T>): Promise<T> {
  const { now } = performance;
  let time = 0;
  performance.now = () => (time += 10);
  try {
    return await run();
  } finally {
    performance.now = now;
  }
}

test("xlsx: reading a sheet leaves the page free in between, and two files can be read at once", async () => {
  const [one, two] = ["one", "two"].map((name) => workbook(rowsOf(300, (r) => `${name} ${r}`)));
  const alone = [await readXlsx(one!), await readXlsx(two!)];
  await withSlowClock(async () => {
    let turns = 0;
    let reading = true;
    const count = () => {
      turns++;
      if (reading) setImmediate(count);
    };
    setImmediate(count);
    const both = await Promise.all([readXlsx(one!), readXlsx(two!)]);
    reading = false;
    assert.ok(turns > 10, `${turns} turns`);
    assert.deepEqual(both, alone);
  });
});

test("xlsx: closing a file stops its read", async () => {
  await withSlowClock(async () => {
    const closed = new AbortController();
    const read = readXlsx(workbook(rowsOf(300, String)), undefined, { signal: closed.signal });
    closed.abort();
    await assert.rejects(async () => read, { name: "AbortError" });
  });
});

const deckOf = (slides: number, shapes: number) => {
  const ns =
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"';
  const numbers = Array.from({ length: slides }, (_, i) => i + 1);
  const shape = (i: number) => `<p:sp><p:txBody><a:p><a:r><a:t>shape ${i}</a:t></a:r></a:p></p:txBody></p:sp>`;
  const tree = Array.from({ length: shapes }, (_, i) => shape(i)).join("");
  return zipSync({
    "ppt/presentation.xml": strToU8(
      `<p:presentation ${ns} xmlns:r="${REL}"><p:sldIdLst>${numbers.map((n) => `<p:sldId id="${255 + n}" r:id="rId${n}"/>`).join("")}</p:sldIdLst></p:presentation>`,
    ),
    "ppt/_rels/presentation.xml.rels": rels(
      numbers.map((n) => `<Relationship Id="rId${n}" Type="${REL}/slide" Target="slides/slide${n}.xml"/>`).join(""),
    ),
    ...Object.fromEntries(
      numbers.map((n) => [`ppt/slides/slide${n}.xml`, strToU8(`<p:sld ${ns}><p:cSld><p:spTree>${tree}</p:spTree></p:cSld></p:sld>`)]),
    ),
  });
};

test("pptx: reading a long deck or a crowded slide lets the page run in between", async () => {
  for (const [slides, shapes] of [[40, 1], [1, 40]] as const) {
    const deck = deckOf(slides, shapes);
    await withSlowClock(async () => {
      let turns = 0;
      let done = false;
      const read = readPptx(deck).finally(() => (done = true));
      while (!done) {
        await new Promise((next) => setImmediate(next));
        turns++;
      }
      assert.ok(turns > 10, `${turns} turns for ${slides} slides of ${shapes} shapes`);
      assert.equal((await read).slides.length, slides);
      assert.equal((await read).slides[0]!.boxes.length, shapes);
    });
  }
});

test("pptx: closing a file stops its read", async () => {
  // Loaded first: the read would go on, and could end, while the test waits for this.
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  await withSlowClock(async () => {
    const closed = new AbortController();
    const deck = deckOf(40, 1);
    const read = readPptx(deck, { signal: closed.signal });
    const text = extractOfficeAttachmentText(new File([deck as Uint8Array<ArrayBuffer>], "deck.pptx"), "PPTX", closed.signal);
    closed.abort();
    await assert.rejects(async () => read, { name: "AbortError" });
    await assert.rejects(async () => text, { name: "AbortError" });
  });
});

test("xlsx: sheet XML read as text", async () => {
  const [sheet] = await readXlsx(
    workbook(`<worksheet xmlns="${MAIN}"><cols><col min='2' max='2' hidden='1'/></cols><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><r><t>a &amp; &#x42;</t></r><r><t><![CDATA[<c></row>]]></t></r><rPh><t>ruby</t></rPh></is></c><c r="B1"><v>9</v></c></row>
<row r="2"><c r="A2"><f t="shared" ref="A2:A3" si="0">SUM(b2,C:C,2:2)*2+$C$1+'A1'!A1+T[[#This Row],[Q1]]</f><v>7</v></c></row>
<row r="3"><c r="A3"><f t="shared" si="0"/></c></row>
</sheetData></worksheet>`),
  );
  assert.deepEqual(
    sheet?.rows.map((row) => row.map((cell) => cell?.text)),
    [["a & B<c></row>"], ["7"], ["=SUM(B3,C:C,3:3)*2+$C$1+'A1'!A2+T[[#This Row],[Q1]]"]],
  );
});

test("xlsx: decodes escaped text in shared, inline and cached formula strings", async () => {
  for (const [encoded, expected] of [
    ["First_x000D_\nSecond_x0009_End", "First\r\nSecond\tEnd"],
    ["_xD83D__xDE00_", "\u{1f600}"],
    ["_x005F_x000D_", "_x000D_"],
    ["_x005F_x005F_x000D_", "_x005F_x000D_"],
    ["&amp;_x0041_ _xZZZZ_", "&A _xZZZZ_"],
    ["_X0041_ _X000D_ _x004a_", "_X0041_ _X000D_ J"],
  ]) {
    const [sheet] = await readXlsx(workbook(
      `<worksheet xmlns="${MAIN}"><sheetData><row r="1">
        <c r="A1" t="s"><v>0</v></c>
        <c r="B1" t="inlineStr"><is><t>${encoded}</t></is></c>
        <c r="C1" t="str"><f>A1</f><v>${encoded}</v></c>
      </row></sheetData></worksheet>`,
      { "xl/sharedStrings.xml": strToU8(`<sst xmlns="${MAIN}"><si><t>${encoded}</t></si></sst>`) },
    ));
    assert.deepEqual(sheet?.rows[0]?.map((cell) => cell?.text), [expected, expected, expected], encoded);
  }
});

test("xlsx: decodes rich text runs independently", async () => {
  const rich = "<r><t>_x00</t></r><r><t>0D_</t></r><r><t>_x000A_end</t></r>";
  const [sheet] = await readXlsx(workbook(
    `<worksheet xmlns="${MAIN}"><sheetData><row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="B1" t="inlineStr"><is>${rich}</is></c>
    </row></sheetData></worksheet>`,
    { "xl/sharedStrings.xml": strToU8(`<sst xmlns="${MAIN}"><si>${rich}</si></sst>`) },
  ));
  assert.deepEqual(sheet?.rows[0]?.map((cell) => cell?.text), ["_x000D_\nend", "_x000D_\nend"]);
});

test("xlsx: lowercase cell references land in their columns", async () => {
  const [sheet] = await readXlsx(
    workbook(`<worksheet xmlns="${MAIN}"><sheetData><row r="1"><c r="a1"><v>1</v></c><c r="c1"><v>3</v></c></row></sheetData></worksheet>`),
  );
  assert.deepEqual(sheet?.rows.map((row) => Array.from(row, (cell) => cell?.text)), [["1", undefined, "3"]]);
});

test("xlsx: a column is wide enough for its longest number", async () => {
  const cell = (ref: string, value: number, style = 0) => `<c r="${ref}" s="${style}"><v>${value}</v></c>`;
  const formats = ["m/d/yyyy", "yyyy&quot;年&quot;m&quot;月&quot;d&quot;日&quot;", "0%", `0 &quot;${"x".repeat(200)}&quot;`];
  const [sheet] = await readXlsx(
    workbook(
      `<worksheet xmlns="${MAIN}"><cols><col min="1" max="6" width="9.7109375"/><col min="7" max="7" width="30"/></cols><sheetData>
        <row r="1">${cell("A1", 1)}${cell("B1", 39689, 1)}${cell("C1", 39689, 2)}${cell("D1", 0.5, 3)}${cell("E1", 7, 4)}<c r="F1" t="inlineStr"><is><t>a text longer than its column</t></is></c>${cell("G1", 5)}${cell("H1", 1234567890.12)}${cell("I1", 5)}</row>
        <row r="2">${cell("A2", 400197860)}</row></sheetData></worksheet>`,
      {
        "xl/styles.xml": strToU8(
          `<styleSheet xmlns="${MAIN}"><numFmts>${formats.map((code, i) => `<numFmt numFmtId="${164 + i}" formatCode="${code}"/>`).join("")}</numFmts>` +
            `<cellXfs><xf numFmtId="0"/>${formats.map((_, i) => `<xf numFmtId="${164 + i}"/>`).join("")}</cellXfs></styleSheet>`,
        ),
      },
    ),
  );
  const [whole, date, cjkDate, percent, literal, text, wide, unset, short] = sheet!.widths as number[];
  assert.deepEqual(sheet!.rows[0]!.slice(1, 4).map((c) => c?.text), ["8/29/2008", "2008年8月29日", "50%"]);
  assert.ok(whole! >= 9 * 8 + 17, `${whole}`);
  assert.ok(date! >= 9 * 8 + 17, `${date}`);
  assert.ok(cjkDate! >= 7 * 8 + 3 * 12 + 17, `${cjkDate}`);
  assert.ok(unset! >= 13 * 8 + 17, `${unset}`);
  assert.ok(literal! < 400, `${literal}`);
  assert.deepEqual([percent, text, wide, short ?? 100], [73, 73, 215, 100]);
});

test("pptx: tables capped, SmartArt read, pictures as Blobs", async () => {
  const P = "http://schemas.openxmlformats.org/presentationml/2006/main";
  const A = "http://schemas.openxmlformats.org/drawingml/2006/main";
  const DGM = "http://schemas.openxmlformats.org/drawingml/2006/diagram";
  const tc = "<a:tc><a:txBody><a:p><a:r><a:t>v</a:t></a:r></a:p></a:txBody></a:tc>";
  const text = (t: string) => `<dgm:t><a:p><a:r><a:t>${t}</a:t></a:r></a:p></dgm:t>`;
  const zip = zipSync({
    "ppt/presentation.xml": strToU8(
      `<p:presentation xmlns:p="${P}" xmlns:r="${REL}"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>`,
    ),
    "ppt/_rels/presentation.xml.rels": rels(`<Relationship Id="rId1" Type="${REL}/slide" Target="slides/slide1.xml"/>`),
    "ppt/slides/slide1.xml": strToU8(
      `<p:sld xmlns:p="${P}" xmlns:a="${A}" xmlns:r="${REL}" xmlns:dgm="${DGM}"><p:cSld><p:spTree>` +
        `<p:graphicFrame><a:graphic><a:graphicData><a:tbl>${`<a:tr>${tc.repeat(10)}</a:tr>`.repeat(1000)}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>` +
        `<p:graphicFrame><a:graphic><a:graphicData><dgm:relIds r:dm="rId2"/></a:graphicData></a:graphic></p:graphicFrame>` +
        `<p:pic><p:blipFill><a:blip r:embed="rId3"/><a:srcRect l="25000" b="-10000"/></p:blipFill></p:pic>` +
        `</p:spTree></p:cSld></p:sld>`,
    ),
    "ppt/slides/_rels/slide1.xml.rels": rels(
      `<Relationship Id="rId2" Type="${REL}/diagramData" Target="../diagrams/data1.xml"/><Relationship Id="rId3" Type="${REL}/image" Target="../media/image1.png"/>`,
    ),
    "ppt/diagrams/data1.xml": strToU8(
      `<dgm:dataModel xmlns:dgm="${DGM}" xmlns:a="${A}"><dgm:ptLst><dgm:pt type="doc">${text("Doc")}</dgm:pt><dgm:pt>${text("Plan")}</dgm:pt></dgm:ptLst></dgm:dataModel>`,
    ),
    "ppt/media/image1.png": new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1]),
    "ppt/media/clip.mp4": new Uint8Array(8),
  });
  const [table, diagram, image] = (await readPptx(declareHuge(zip, "ppt/media/clip.mp4"))).slides[0]!.boxes;
  assert.equal(image?.image?.type, "image/png");
  assert.deepEqual(image?.crop, { l: 0.25, t: 0, r: 0, b: -0.1 });
  assert.equal(table?.table?.length, 501);
  assert.deepEqual(table?.table?.at(-1), ["…"]);
  assert.deepEqual(diagram?.paragraphs?.map((p) => p.text), ["Plan"]);
});

for (const cache of ["<v></v>", "<v/>", "<s:v xmlns:s=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" />"]) {
  test(`xlsx: preserves a cached empty string formula result (${cache})`, async () => {
    const [sheet] = await readXlsx(workbook(
      `<worksheet xmlns="${MAIN}"><sheetData><row r="1">
        <c r="A1" t="str"><f>IF(1=1,&quot;&quot;,42)</f>${cache}</c>
        <c r="B1" t="str"><f>IF(1=1,&quot;ready&quot;,42)</f><v>ready</v></c>
        <c r="C1"><f>1-1</f><v>0</v></c>
      </row></sheetData></worksheet>`,
    ));
    assert.equal(sheet?.rows[0]?.[0]?.text ?? "", "");
    assert.equal(sheet?.rows[0]?.[1]?.text, "ready");
    assert.equal(sheet?.rows[0]?.[2]?.text, "0");
  });
}

test("xlsx: preserves formula fallback for uncalculated cells and shared followers", async () => {
  const [sheet] = await readXlsx(workbook(
    `<worksheet xmlns="${MAIN}"><sheetData><row r="1">
      <c r="A1"><f>SUM(1,2)</f><v></v></c>
      <c r="B1" t="n"><f>SUM(1,2)</f><v/></c>
      <c r="C1"><f>SUM(1,2)</f></c>
      <c r="D1" t="str"><f>IF(1=1,&quot;&quot;,42)</f></c>
      <c r="E1" t="str"><f t="shared" si="0" ref="E1:G1">IF(A1=0,&quot;&quot;,A1)</f><v/></c>
      <c r="F1" t="str"><f t="shared" si="0"/><v/></c>
      <c r="G1"><f t="shared" si="0"/><v/></c>
    </row></sheetData></worksheet>`,
  ));
  const row = sheet?.rows[0];
  for (const col of [0, 1, 2]) assert.equal(row?.[col]?.text, "=SUM(1,2)");
  assert.equal(row?.[3]?.text, '=IF(1=1,"",42)');
  assert.equal(row?.[4]?.text ?? "", "");
  assert.equal(row?.[5]?.text ?? "", "");
  assert.equal(row?.[6]?.text, '=IF(C1=0,"",C1)');
});


test("xlsx: out-of-range date values do not prevent reading the workbook", async () => {
  for (const date1904 of [false, true]) {
    for (const value of [1700000000, -1700000000]) {
      assert.equal(formatNumber(value, "mmm-yy", date1904), String(value));
      assert.equal(formatNumber(value, "mmmmm", date1904), String(value));
    }
  }
  assert.equal(formatNumber(45000, "mmm-yy"), "Mar-23");
  const [sheet] = await readXlsx(workbook(
    `<worksheet xmlns="${MAIN}"><sheetData><row r="1">
      <c r="A1" s="1"><v>1700000000</v></c>
      <c r="B1" s="1"><v>45000</v></c>
      <c r="C1"><v>42</v></c>
    </row></sheetData></worksheet>`,
    {
      "xl/styles.xml": strToU8(`<styleSheet xmlns="${MAIN}">
        <numFmts count="1"><numFmt numFmtId="164" formatCode="mmm-yy"/></numFmts>
        <cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="164"/></cellXfs>
      </styleSheet>`),
    },
  ));
  assert.deepEqual(sheet?.rows[0]?.map((cell) => cell?.text), ["1700000000", "Mar-23", "42"]);
});

test("xlsx: a chat attachment keeps the rows, columns and sheets the viewer hides", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const zip = zipSync({
    "xl/workbook.xml": strToU8(
      `<workbook xmlns="${MAIN}" xmlns:r="${REL}"><sheets><sheet name="Sales" sheetId="1" r:id="rId1"/><sheet name="Notes" sheetId="2" state="hidden" r:id="rId2"/></sheets></workbook>`,
    ),
    "xl/_rels/workbook.xml.rels": rels(
      `<Relationship Id="rId1" Type="${REL}/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="${REL}/worksheet" Target="worksheets/sheet2.xml"/>`,
    ),
    "xl/worksheets/sheet1.xml": strToU8(`<worksheet xmlns="${MAIN}"><cols><col min="3" max="3" hidden="1"/></cols><sheetData>
<row r="1"><c r="A1" t="inlineStr"><is><t>Region</t></is></c><c r="B1" t="inlineStr"><is><t>Q3</t></is></c><c r="C1" t="inlineStr"><is><t>Owner</t></is></c></row>
<row r="2"><c r="A2" t="inlineStr"><is><t>North</t></is></c><c r="B2"><v>100</v></c><c r="C2" t="inlineStr"><is><t>Ann</t></is></c></row>
<row r="3" hidden="1"><c r="A3" t="inlineStr"><is><t>West</t></is></c><c r="B3"><v>300</v></c><c r="C3" t="inlineStr"><is><t>Bo</t></is></c></row>
</sheetData></worksheet>`),
    "xl/worksheets/sheet2.xml": strToU8(
      `<worksheet xmlns="${MAIN}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>adjust</t></is></c></row></sheetData></worksheet>`,
    ),
  });

  const viewer = await readXlsx(zip);
  assert.deepEqual(viewer.map((sheet) => sheet.name), ["Sales"]);
  assert.deepEqual(viewer[0]!.rows.filter(Boolean).map((row) => row.map((cell) => cell?.text)), [
    ["Region", "Q3"],
    ["North", "100"],
  ]);

  const file = new File([zip], "q3.xlsx", { type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" });
  assert.equal(
    await extractOfficeAttachmentText(file, "XLSX"),
    "Sheet: Sales\nRegion\tQ3\tOwner\nNorth\t100\tAnn\nWest\t300\tBo\n\nSheet: Notes\nadjust",
  );
});

test("xlsx: kept hidden sheets come after visible ones so they cannot use up the sheet budget", async () => {
  const zip = zipSync({
    "xl/workbook.xml": strToU8(
      `<workbook xmlns="${MAIN}" xmlns:r="${REL}"><sheets><sheet name="Lookup" sheetId="1" state="veryHidden" r:id="rId1"/><sheet name="Sales" sheetId="2" r:id="rId2"/></sheets></workbook>`,
    ),
    "xl/_rels/workbook.xml.rels": rels(
      `<Relationship Id="rId1" Type="${REL}/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="${REL}/worksheet" Target="worksheets/sheet2.xml"/>`,
    ),
    "xl/worksheets/sheet1.xml": strToU8(
      `<worksheet xmlns="${MAIN}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>code</t></is></c></row></sheetData></worksheet>`,
    ),
    "xl/worksheets/sheet2.xml": strToU8(
      `<worksheet xmlns="${MAIN}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>North</t></is></c></row></sheetData></worksheet>`,
    ),
  });
  const limits = { sheets: 1, rows: 10, columns: 10 };
  assert.deepEqual((await readXlsx(zip, limits, { keepHidden: true })).map((sheet) => sheet.name), ["Sales"]);
  assert.deepEqual((await readXlsx(zip, undefined, { keepHidden: true })).map((sheet) => sheet.name), ["Sales", "Lookup"]);
});

test("pptx: maxSlides stops reading after that many slides", async () => {
  const P = "http://schemas.openxmlformats.org/presentationml/2006/main";
  const A = "http://schemas.openxmlformats.org/drawingml/2006/main";
  const ids = [1, 2, 3].map((n) => `<p:sldId id="${255 + n}" r:id="rId${n}"/>`).join("");
  const links = [1, 2, 3].map((n) => `<Relationship Id="rId${n}" Type="${REL}/slide" Target="slides/slide${n}.xml"/>`).join("");
  const slide = (t: string) =>
    strToU8(`<p:sld xmlns:p="${P}" xmlns:a="${A}"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>${t}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>`);
  const zip = zipSync({
    "ppt/presentation.xml": strToU8(`<p:presentation xmlns:p="${P}" xmlns:r="${REL}"><p:sldIdLst>${ids}</p:sldIdLst></p:presentation>`),
    "ppt/_rels/presentation.xml.rels": rels(links),
    "ppt/slides/slide1.xml": slide("one"),
    "ppt/slides/slide2.xml": slide("two"),
    "ppt/slides/slide3.xml": slide("three"),
  });
  assert.equal((await readPptx(zip)).slides.length, 3);
  const first = await readPptx(zip, { maxSlides: 1 });
  assert.equal(first.slides.length, 1);
  assert.equal(first.truncated, true);
  assert.equal(first.slides[0]!.boxes[0]?.paragraphs?.[0]?.text, "one");
});

test("pptx attachments keep speaker notes without the slide number", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const P = "http://schemas.openxmlformats.org/presentationml/2006/main";
  const A = "http://schemas.openxmlformats.org/drawingml/2006/main";
  const sp = (ph: string, body: string) =>
    `<p:sp><p:nvSpPr><p:nvPr><p:ph type="${ph}"/></p:nvPr></p:nvSpPr><p:txBody>${body}</p:txBody></p:sp>`;
  const zip = zipSync({
    "ppt/presentation.xml": strToU8(
      `<p:presentation xmlns:p="${P}" xmlns:r="${REL}"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>`,
    ),
    "ppt/_rels/presentation.xml.rels": rels(`<Relationship Id="rId1" Type="${REL}/slide" Target="slides/slide1.xml"/>`),
    "ppt/slides/slide1.xml": strToU8(
      `<p:sld xmlns:p="${P}" xmlns:a="${A}"><p:cSld><p:spTree>${sp("title", "<a:p><a:r><a:t>Quarterly plan</a:t></a:r></a:p>")}</p:spTree></p:cSld></p:sld>`,
    ),
    "ppt/slides/_rels/slide1.xml.rels": rels(
      `<Relationship Id="rId2" Type="${REL}/notesSlide" Target="../notesSlides/notesSlide1.xml"/>`,
    ),
    "ppt/notesSlides/notesSlide1.xml": strToU8(
      `<p:notes xmlns:p="${P}" xmlns:a="${A}"><p:cSld><p:spTree>` +
        sp("sldImg", "") +
        sp("body", "<a:p><a:r><a:t>Budget is 42 dollars</a:t></a:r></a:p><a:p><a:r><a:t>Ask about Q3</a:t></a:r></a:p>") +
        sp("sldNum", '<a:p><a:fld type="slidenum"><a:t>1</a:t></a:fld></a:p>') +
        `</p:spTree></p:cSld></p:notes>`,
    ),
  });
  const file = new File([zip], "deck.pptx");
  assert.equal(
    await extractOfficeAttachmentText(file, "PPTX"),
    "Slide 1\nQuarterly plan\nNotes:\nBudget is 42 dollars\nAsk about Q3",
  );
  assert.deepEqual(
    (await readPptx(zip)).slides[0]?.boxes.flatMap((box) => box.paragraphs?.map((p) => p.text) ?? []),
    ["Quarterly plan"],
  );
});

test("pptx: a box with an equation keeps its words and the equation", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const deck = (math: string) => {
    const ns =
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" ' +
      'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" ' +
      `xmlns:a14="http://schemas.microsoft.com/office/drawing/2010/main" xmlns:m="${math}"`;
    const run = (t: string) => `<a:r><a:t>${t}</a:t></a:r>`;
    const sp = (body: string) =>
      `<p:sp><p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="6096000" cy="6858000"/></a:xfrm></p:spPr><p:txBody><a:p>${body}</a:p></p:txBody></p:sp>`;
    const table = (cell: string) =>
      `<p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tr><a:tc><a:txBody><a:p>${run("Speed")}</a:p></a:txBody></a:tc><a:tc><a:txBody><a:p>${cell}</a:p></a:txBody></a:tc></a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>`;
    const square =
      '<a14:m><m:oMath><m:sSup><m:e><m:r><m:rPr><m:sty m:val="p"/></m:rPr><a:rPr sz="2400" b="1"/><m:t>v</m:t></m:r></m:e><m:sup><m:r><a:rPr sz="2400"/><m:t>2</m:t></m:r></m:sup></m:sSup></m:oMath></a14:m>';
    const either = (choice: string, fallback: string, requires = "a14") =>
      `<mc:AlternateContent><mc:Choice Requires="${requires}">${choice}</mc:Choice><mc:Fallback>${fallback}</mc:Fallback></mc:AlternateContent>`;
    return zipSync({
      "ppt/presentation.xml": strToU8(
        `<p:presentation ${ns} xmlns:r="${REL}"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>`,
      ),
      "ppt/_rels/presentation.xml.rels": rels(`<Relationship Id="rId1" Type="${REL}/slide" Target="slides/slide1.xml"/>`),
      "ppt/slides/slide1.xml": strToU8(
        `<p:sld ${ns}><p:cSld><p:spTree>` +
          either(sp(run("Energy grows with ") + square + run(" at all speeds")), sp(run(" "))) +
          `<p:grpSp>${either(sp(square), sp(run(" ")))}</p:grpSp>` +
          either(table(square), table(run(" "))) +
          either(sp(run("new only")), sp(run("old readers see this")), "p14") +
          `</p:spTree></p:cSld></p:sld>`,
      ),
      "ppt/slides/_rels/slide1.xml.rels": rels(
        `<Relationship Id="rId2" Type="${REL}/notesSlide" Target="../notesSlides/notesSlide1.xml"/>`,
      ),
      "ppt/notesSlides/notesSlide1.xml": strToU8(
        `<p:notes ${ns}><p:cSld><p:spTree>${either(sp(run("Explain ") + square), sp(run(" ")))}</p:spTree></p:cSld></p:notes>`,
      ),
    });
  };
  for (const math of [
    "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "http://purl.oclc.org/ooxml/officeDocument/math",
  ]) {
    const zip = deck(math);
    assert.equal(
      await extractOfficeAttachmentText(new File([zip as Uint8Array<ArrayBuffer>], "deck.pptx"), "PPTX"),
      "Slide 1\nEnergy grows with v^{2} at all speeds\nv^{2}\nSpeed\tv^{2}\nold readers see this\nNotes:\nExplain v^{2}",
    );
    const [box, alone, table] = (await readPptx(zip)).slides[0]!.boxes;
    assert.deepEqual(box!.frame, { x: 0, y: 0, w: 0.5, h: 1 });
    assert.equal(box!.paragraphs?.[0]?.text, "Energy grows with v^{2} at all speeds");
    assert.deepEqual([alone!.paragraphs?.[0]?.size, alone!.paragraphs?.[0]?.bold], [24, true]);
    assert.deepEqual(table!.table, [["Speed", "v^{2}"]]);
  }
});

test("pptx: superscript exponents stay apart from their base", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const ns =
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"';
  const CHART = "http://schemas.openxmlformats.org/drawingml/2006/chart";
  const run = (text: string, baseline?: string) =>
    `<a:r><a:rPr${baseline ? ` baseline="${baseline}"` : ""}/><a:t>${text}</a:t></a:r>`;
  const p = (...runs: string[]) => `<a:p>${runs.join("")}</a:p>`;
  const box = (...paragraphs: string[]) => `<p:sp><p:txBody>${paragraphs.join("")}</p:txBody></p:sp>`;
  const cell = (...runs: string[]) => `<a:tc><a:txBody>${p(...runs)}</a:txBody></a:tc>`;
  for (const [up, down] of [["30000", "-25000"], ["30%", "-25%"]] as const) {
    const zip = zipSync({
      "ppt/presentation.xml": strToU8(
        `<p:presentation ${ns} xmlns:r="${REL}"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>`,
      ),
      "ppt/_rels/presentation.xml.rels": rels(`<Relationship Id="rId1" Type="${REL}/slide" Target="slides/slide1.xml"/>`),
      "ppt/slides/slide1.xml": strToU8(
        `<p:sld ${ns}><p:cSld><p:spTree>` +
          box(
            p(run("2.5 × 10"), run("6", up), run(" litres over 40 km"), run("2", up), run(".")),
            p(run("Tolerance is 10"), run("-", up), run("3", up), run(" m of CO"), run("2", down)),
            p(run("Due on the 1"), run("st", up), run(" as claime"), run("d"), run("1,2", up)),
            p(run("Room 10"), run(" 6", up), run(" and Line 10", "0"), run("6", up), "<a:br/>", run("4", up), run("He")),
          ) +
          `<p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tr>${cell(run("Sun"))}${cell(run("1.99 × 10"), run("30", up), run(" kg"))}</a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>` +
          `<p:graphicFrame><a:graphic><a:graphicData><c:chart xmlns:c="${CHART}" xmlns:r="${REL}" r:id="rId3"/></a:graphicData></a:graphic></p:graphicFrame>` +
          `</p:spTree></p:cSld></p:sld>`,
      ),
      "ppt/slides/_rels/slide1.xml.rels": rels(
        `<Relationship Id="rId2" Type="${REL}/notesSlide" Target="../notesSlides/notesSlide1.xml"/>` +
          `<Relationship Id="rId3" Type="${REL}/chart" Target="../charts/chart1.xml"/>`,
      ),
      "ppt/charts/chart1.xml": strToU8(
        `<c:chartSpace xmlns:c="${CHART}" ${ns}><c:chart><c:title><c:tx><c:rich>${p(run("Output"))}${p(run("10"), run("6", up), run(" t"))}</c:rich></c:tx></c:title>` +
          `<c:plotArea><c:barChart><c:ser><c:val><c:numLit><c:pt idx="0"><c:v>5</c:v></c:pt></c:numLit></c:val></c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>`,
      ),
      "ppt/notesSlides/notesSlide1.xml": strToU8(
        `<p:notes ${ns}><p:cSld><p:spTree>${box(p(run("Say 10"), run("9", up)))}</p:spTree></p:cSld></p:notes>`,
      ),
    });
    assert.equal(
      await extractOfficeAttachmentText(new File([zip as Uint8Array<ArrayBuffer>], "deck.pptx"), "PPTX"),
      "Slide 1\n2.5 × 10^6 litres over 40 km^2.\nTolerance is 10^-3 m of CO2\nDue on the 1st as claimed1,2\n" +
        "Room 10 6 and Line 10^6\n4He\nSun\t1.99 × 10^30 kg\nOutput\n10^6 t\n\t\n1\t5\nNotes:\nSay 10^9",
    );
  }
});

test("pptx attachments keep hidden slides and the deck's slide numbers", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const P = "http://schemas.openxmlformats.org/presentationml/2006/main";
  const A = "http://schemas.openxmlformats.org/drawingml/2006/main";
  const ids = [1, 2, 3].map((n) => `<p:sldId id="${255 + n}" r:id="rId${n}"/>`).join("");
  const links = [1, 2, 3].map((n) => `<Relationship Id="rId${n}" Type="${REL}/slide" Target="slides/slide${n}.xml"/>`).join("");
  const slide = (t: string, attrs = "") =>
    strToU8(`<p:sld xmlns:p="${P}" xmlns:a="${A}"${attrs}><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>${t}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>`);
  const zip = zipSync({
    "ppt/presentation.xml": strToU8(`<p:presentation xmlns:p="${P}" xmlns:r="${REL}"><p:sldIdLst>${ids}</p:sldIdLst></p:presentation>`),
    "ppt/_rels/presentation.xml.rels": rels(links),
    "ppt/slides/slide1.xml": slide("Q3 revenue 4.2M"),
    "ppt/slides/slide2.xml": slide("Appendix: churn rose to 9 percent", ' show="0"'),
    "ppt/slides/slide3.xml": slide("Next steps"),
  });
  const file = new File([zip], "deck.pptx");
  assert.equal(
    await extractOfficeAttachmentText(file, "PPTX"),
    "Slide 1\nQ3 revenue 4.2M\n\nSlide 2\nAppendix: churn rose to 9 percent\n\nSlide 3\nNext steps",
  );
  assert.deepEqual(
    (await readPptx(zip)).slides.map((s) => s.boxes[0]?.paragraphs?.[0]?.text),
    ["Q3 revenue 4.2M", "Next steps"],
  );
});

test("pptx: lists keep the numbers and letters PowerPoint draws", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const ns =
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"';
  const p = (text: string, bullet = "", level = 0) =>
    `<a:p><a:pPr lvl="${level}">${bullet}</a:pPr>${text && `<a:r><a:t>${text}</a:t></a:r>`}</a:p>`;
  const auto = (type = "arabicPeriod", start = 1) => `<a:buAutoNum type="${type}"${start > 1 ? ` startAt="${start}"` : ""}/>`;
  const box = (...paragraphs: string[]) => `<p:sp><p:txBody>${paragraphs.join("")}</p:txBody></p:sp>`;
  const dash = '<a:buChar char="-"/>';
  const cell = (...paragraphs: string[]) => `<a:tc><a:txBody>${paragraphs.join("")}</a:txBody></a:tc>`;
  const zip = zipSync({
    "ppt/presentation.xml": strToU8(
      `<p:presentation ${ns} xmlns:r="${REL}"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>`,
    ),
    "ppt/_rels/presentation.xml.rels": rels(`<Relationship Id="rId1" Type="${REL}/slide" Target="slides/slide1.xml"/>`),
    "ppt/slides/slide1.xml": strToU8(
      `<p:sld ${ns}><p:cSld><p:spTree>` +
        box(p("Goals"), p("five", auto("arabicPeriod", 5)), p("six", auto("arabicPeriod", 5))) +
        box(p("yes", auto("alphaUcParenR")), p("no", auto("alphaUcParenR"))) +
        box(
          p("one", auto()), p("deeper", dash, 1), p("inner", auto("alphaLcPeriod"), 1), p(""), p("two", auto()),
          p("inner again", auto("alphaLcPeriod"), 1), p("a plain line"), p("one again", auto()),
        ) +
        box(...["i", "ii", "iii", "iv"].map((text) => p(text, auto("romanLcParenBoth"))), p("bare", auto("arabicPlain"))) +
        box(...Array.from({ length: 27 }, (_, i) => p(`letter ${i + 1}`, auto("alphaLcPeriod")))) +
        `<p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tr>${cell(p("first", auto()), p("second", auto()))}${cell(p("other", auto()))}</a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>` +
        `</p:spTree></p:cSld></p:sld>`,
    ),
    "ppt/slides/_rels/slide1.xml.rels": rels(
      `<Relationship Id="rId2" Type="${REL}/notesSlide" Target="../notesSlides/notesSlide1.xml"/>`,
    ),
    "ppt/notesSlides/notesSlide1.xml": strToU8(
      `<p:notes ${ns}><p:cSld><p:spTree>${box(p("say", auto("arabicParenR", 3)), p("then", auto("arabicParenR", 3)))}</p:spTree></p:cSld></p:notes>`,
    ),
  });
  const boxes = (await readPptx(zip)).slides[0]!.boxes;
  const numbers = boxes.slice(0, 4).map((b) => b.paragraphs!.map((q) => q.number));
  assert.deepEqual(numbers, [
    [undefined, "5.", "6."],
    ["A)", "B)"],
    ["1.", undefined, "a.", "2.", "a.", undefined, "1."],
    ["(i)", "(ii)", "(iii)", "(iv)", "1"],
  ]);
  assert.deepEqual(boxes[2]!.paragraphs!.map((q) => q.bullet), [true, true, true, true, true, false, true]);
  assert.deepEqual(boxes[4]!.paragraphs!.slice(24).map((q) => q.number), ["y.", "z.", "aa."]);
  assert.deepEqual(boxes[5]!.table, [["1. first\n2. second", "1. other"]]);
  const text = await extractOfficeAttachmentText(new File([zip as Uint8Array<ArrayBuffer>], "deck.pptx"), "PPTX");
  assert.ok(text.startsWith("Slide 1\nGoals\n5. five\n6. six\nA) yes\nB) no\n1. one\ndeeper\na. inner\n2. two\n"), text);
  assert.ok(text.endsWith("1. first\n2. second\t1. other\nNotes:\n3) say\n4) then"), text);
});

test("pptx: scatter series keep their own X values in the viewer and in chat text", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const P = "http://schemas.openxmlformats.org/presentationml/2006/main";
  const A = "http://schemas.openxmlformats.org/drawingml/2006/main";
  const C = "http://schemas.openxmlformats.org/drawingml/2006/chart";
  const cache = (tag: string, values: (string | number)[], from = 0) =>
    `<c:${tag}><c:numRef><c:numCache>${values.map((v, i) => `<c:pt idx="${from + i}"><c:v>${v}</c:v></c:pt>`).join("")}</c:numCache></c:numRef></c:${tag}>`;
  const ser = (name: string, x: [string, (string | number)[], number?] | null, y: [string, number[], number?]) =>
    `<c:ser><c:tx><c:strRef><c:strCache><c:pt idx="0"><c:v>${name}</c:v></c:pt></c:strCache></c:strRef></c:tx>${x ? cache(...x) : ""}${cache(...y)}</c:ser>`;
  const deck = (plot: string) =>
    zipSync({
      "ppt/presentation.xml": strToU8(
        `<p:presentation xmlns:p="${P}" xmlns:r="${REL}"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>`,
      ),
      "ppt/_rels/presentation.xml.rels": rels(`<Relationship Id="rId1" Type="${REL}/slide" Target="slides/slide1.xml"/>`),
      "ppt/slides/slide1.xml": strToU8(
        `<p:sld xmlns:p="${P}" xmlns:a="${A}" xmlns:r="${REL}"><p:cSld><p:spTree><p:graphicFrame><a:graphic><a:graphicData>` +
          `<c:chart xmlns:c="${C}" r:id="rId2"/></a:graphicData></a:graphic></p:graphicFrame></p:spTree></p:cSld></p:sld>`,
      ),
      "ppt/slides/_rels/slide1.xml.rels": rels(`<Relationship Id="rId2" Type="${REL}/chart" Target="../charts/chart1.xml"/>`),
      "ppt/charts/chart1.xml": strToU8(`<c:chartSpace xmlns:c="${C}"><c:chart><c:plotArea>${plot}</c:plotArea></c:chart></c:chartSpace>`),
    });
  const chart = async (zip: Uint8Array) => (await readPptx(zip)).slides[0]?.boxes[0];
  const table = async (zip: Uint8Array) => (await chart(zip))?.table;
  const scatter = (pilotX: number[] | null, productionX: number[], productionY: number[]) =>
    deck(
      `<c:scatterChart>${ser("Pilot", pilotX && ["xVal", pilotX], ["yVal", [10, 20]])}` +
        `${ser("Production", ["xVal", productionX], ["yVal", productionY])}</c:scatterChart>`,
    );

  const own = scatter([1, 2], [100, 200], [50, 60]);
  assert.deepEqual(await table(own), [
    ["", "Pilot"],
    ["1", "10"],
    ["2", "20"],
    ["", "Production"],
    ["100", "50"],
    ["200", "60"],
  ]);
  assert.deepEqual((await chart(own))?.headerRows, [0, 3]);
  assert.equal(
    await extractOfficeAttachmentText(new File([own], "deck.pptx"), "PPTX"),
    "Slide 1\n\tPilot\n1\t10\n2\t20\n\tProduction\n100\t50\n200\t60",
  );
  assert.deepEqual(await table(scatter(null, [100, 200], [50, 60])), await table(own));

  const sharedRows = [
    ["", "Pilot", "Production"],
    ["1", "10", "50"],
    ["2", "20", "60"],
  ];
  assert.deepEqual(await table(scatter([1, 2], [1, 2], [50, 60])), sharedRows);
  assert.equal((await chart(scatter([1, 2], [1, 2], [50, 60])))?.headerRows, undefined);
  assert.deepEqual(await table(scatter(null, [1, 2], [50, 60])), sharedRows);
  assert.deepEqual(await table(scatter([5, 6], [5, 6, 7], [50, 60, 70])), [
    ["", "Pilot", "Production"],
    ["5", "10", "50"],
    ["6", "20", "60"],
    ["7", "", "70"],
  ]);
  assert.deepEqual((await table(scatter([5, 6], [5, 6, 7], [50, 60])))?.at(-1), ["7", "", ""]);
  assert.deepEqual(
    await table(deck(`<c:barChart>${ser("Pilot", ["cat", [1, 2]], ["val", [10, 20]])}${ser("Production", ["cat", [1, 2]], ["val", [50, 60]])}</c:barChart>`)),
    sharedRows,
  );
  const far = (values: number[], index: number) => Object.assign(values, { [index]: 9 });
  assert.deepEqual(
    await table(
      deck(
        `<c:scatterChart>${ser("Pilot", ["xVal", far([1, 2], 1700)], ["yVal", far([10, 20], 1700)])}` +
          `${ser("Production", ["xVal", far([1, 2], 1700)], ["yVal", far([50, 60], 1700)])}</c:scatterChart>`,
      ),
    ),
    [...sharedRows, ["…"]],
  );
  // A category chart keeps the table's row limit, so a point past it cannot supply the labels.
  assert.deepEqual(
    await table(
      deck(
        `<c:barChart>${ser("Bars", ["cat", ["Late"], 1700], ["val", [5], 1700])}</c:barChart>` +
          `<c:lineChart>${ser("Line", ["cat", ["Q1", "Q2"]], ["val", [10, 20]])}</c:lineChart>`,
      ),
    ),
    [["", "Bars", "Line"], ["Q1", "", "10"], ["Q2", "", "20"], ["…"]],
  );

  const many = (count: number, offset = 0) => Array.from({ length: count }, (_, i) => i + offset);
  const blocks = async (pilot: number, production: number) =>
    (await table(
      deck(
        `<c:scatterChart>${ser("Pilot", ["xVal", many(pilot)], ["yVal", many(pilot)])}` +
          `${ser("Production", ["xVal", many(production, 0.5)], ["yVal", many(production)])}</c:scatterChart>`,
      ),
    ))!;
  const uneven = await blocks(2000, 2);
  assert.equal(uneven.length, 2004);
  assert.deepEqual(uneven.at(-1), ["1.5", "1"]);
  const cutLongest = await blocks(3000, 2);
  assert.equal(cutLongest.slice(0, -1).flat().length, 5000);
  assert.deepEqual(cutLongest.slice(-4), [["", "Production"], ["0.5", "0"], ["1.5", "1"], ["…"]]);
  const cutSparse = (await table(
    deck(
      `<c:scatterChart>${ser("Pilot", ["xVal", far([1, 2], 2400)], ["yVal", far([10, 20], 2400)])}` +
        `${ser("Production", ["xVal", many(200, 0.5)], ["yVal", many(200)])}</c:scatterChart>`,
    ),
  ))!;
  assert.deepEqual(cutSparse.slice(0, 4), [["", "Pilot"], ["1", "10"], ["2", "20"], ["", "Production"]]);
  assert.equal(cutSparse.length, 205);
  // The rows that block gives up go to the other series: all 1500 Production points fit.
  const freed = (await table(
    deck(
      `<c:scatterChart>${ser("Pilot", ["xVal", far([1, 2], 2400)], ["yVal", far([10, 20], 2400)])}` +
        `${ser("Production", ["xVal", many(1500, 0.5)], ["yVal", many(1500)])}</c:scatterChart>`,
    ),
  ))!;
  assert.equal(freed.length, 1505);
  assert.deepEqual(freed.slice(-2), [["1499.5", "1499"], ["…"]]);
  const blocked = (await table(
    deck(
      `<c:scatterChart>${ser("Pilot", ["xVal", far(far([1, 2], 1250), 2400)], ["yVal", far(far([10, 20], 1250), 2400)])}` +
        `${ser("Production", ["xVal", many(1500, 0.5)], ["yVal", many(1500)])}</c:scatterChart>`,
    ),
  ))!;
  assert.deepEqual(blocked.slice(0, 4), [["", "Pilot"], ["1", "10"], ["2", "20"], ["", "Production"]]);
  assert.equal(blocked.length, 1505);
  const cutBoth = await blocks(3000, 3000);
  assert.equal(cutBoth.slice(0, -1).flat().length, 5000);
  assert.deepEqual(cutBoth.slice(-2), [["1248.5", "1248"], ["…"]]);
});

test("pptx slides keep the deck's numbers in the viewer and in the text", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const P = "http://schemas.openxmlformats.org/presentationml/2006/main";
  const A = "http://schemas.openxmlformats.org/drawingml/2006/main";
  const deck = (slides: (string | null)[]) => {
    const each = (item: (n: number) => string) => slides.map((_, i) => item(i + 1)).join("");
    return zipSync({
      "ppt/presentation.xml": strToU8(
        `<p:presentation xmlns:p="${P}" xmlns:r="${REL}"><p:sldIdLst>${each((n) => `<p:sldId id="${255 + n}" r:id="rId${n}"/>`)}</p:sldIdLst></p:presentation>`,
      ),
      "ppt/_rels/presentation.xml.rels": rels(
        each((n) => `<Relationship Id="rId${n}" Type="${REL}/slide" Target="slides/slide${n}.xml"/>`),
      ),
      ...Object.fromEntries(
        slides.flatMap((show, i) =>
          show === null
            ? []
            : [[
                `ppt/slides/slide${i + 1}.xml`,
                strToU8(
                  `<p:sld xmlns:p="${P}" xmlns:a="${A}"${show}><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>text ${i + 1}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>`,
                ),
              ]],
        ),
      ),
    });
  };
  const [shown, hidden] = ["", ' show="0"'];
  const viewer = async (zip: Uint8Array, options = {}) => (await readPptx(zip, options)).slides.map(({ number }) => number);
  const text = async (zip: Uint8Array) =>
    (await extractOfficeAttachmentText(new File([zip as Uint8Array<ArrayBuffer>], "deck.pptx"), "PPTX")).split("\n\n");

  const second = deck([shown, hidden, shown, shown, shown]);
  assert.deepEqual(await viewer(second), [1, 3, 4, 5]);
  assert.deepEqual(await text(second), [1, 2, 3, 4, 5].map((n) => `Slide ${n}\ntext ${n}`));
  assert.deepEqual(await viewer(deck([hidden, shown, shown])), [2, 3]);
  assert.deepEqual(await viewer(deck([hidden, shown, shown]), { maxSlides: 1 }), [2]);
  assert.deepEqual(await viewer(deck([hidden, hidden, shown, hidden, shown])), [3, 5]);
  assert.deepEqual(await viewer(deck([shown, shown, shown])), [1, 2, 3]);
  const damaged = deck([shown, null, shown]);
  assert.deepEqual(await viewer(damaged), [1, 3]);
  assert.deepEqual(await text(damaged), ["Slide 1\ntext 1", "Slide 3\ntext 3"]);
});

test("sheet limits cap rows, columns and parsed sheets", async () => {
  const cells = (r: number) => Array.from({ length: 5 }, (_, c) => `<c r="${"ABCDE"[c]}${r}"><v>${r}</v></c>`).join("");
  const rows = Array.from({ length: 10 }, (_, i) => `<row r="${i + 1}">${cells(i + 1)}</row>`).join("");
  const sheet = strToU8(`<worksheet xmlns="${MAIN}"><sheetData>${rows}</sheetData></worksheet>`);
  const zip = zipSync({
    "xl/workbook.xml": strToU8(
      `<workbook xmlns="${MAIN}" xmlns:r="${REL}"><sheets><sheet name="One" sheetId="1" r:id="rId1"/><sheet name="Two" sheetId="2" r:id="rId2"/></sheets></workbook>`,
    ),
    "xl/_rels/workbook.xml.rels": rels(
      `<Relationship Id="rId1" Type="${REL}/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="${REL}/worksheet" Target="worksheets/sheet2.xml"/>`,
    ),
    "xl/worksheets/sheet1.xml": sheet,
    "xl/worksheets/sheet2.xml": sheet,
  });
  const full = await readXlsx(zip);
  assert.deepEqual([full.length, full[1]!.rows.length], [2, 10]);
  const [first, second] = await readXlsx(zip, { sheets: 1, rows: 3, columns: 2, extraNames: 1 });
  assert.equal((await readXlsx(zip, { sheets: 1, rows: 3, columns: 2, extraNames: 0 })).length, 1);
  assert.equal(first!.rows.length, 3);
  assert.ok(first!.rows.every((row) => row.length <= 2));
  assert.equal(first!.truncated, true);
  assert.deepEqual([second!.name, second!.rows.length], ["Two", 0]);

  const csv = readDelimited("a,b,c\n1,2,3\n4,5,6\n7,8,9\n", ",", "x.csv", { sheets: 1, rows: 2, columns: 2 });
  assert.deepEqual(csv.rows.map((row) => row.map((cell) => cell?.text)), [["a", "b"], ["1", "2"]]);
});

test("thumbnails render no nested controls: sheet tabs as labels, Word links without href", async () => {
  const { readFileSync } = await import("node:fs");
  const view = readFileSync(new URL("../src/components/file-viewer/office-view.tsx", import.meta.url), "utf8");
  assert.match(view, /return thumbnail \? \(\n\s*<span key=\{index\} className=\{className\}>/);
  assert.match(view, /sanitizeDocxHtml\(value, THUMBNAIL_DOCX_ELEMENTS, \{ links: false \}\)/);
  assert.match(view, /attr\.name === "href" && \(!links \|\|/);
  assert.match(view, /thumbnail=\{thumbnail\}\n\s*\/>/);
});

test("an opened Word form shows its tick boxes, ticked or empty", async () => {
  const { stripTypeScriptTypes } = await import("node:module");
  const { default: mammoth } = await import("mammoth");
  const { repackDocxPreviewArchive } = await import("../src/features/chat/attachment-content.ts");
  const view = readSrc("components/file-viewer/office-view.tsx");
  const source = view.slice(view.indexOf("const DOCX_TAGS"), view.indexOf("const DOCX_PAGE_WIDTH"));
  const parseFromString = (html: string) => {
    const body = new DOMParser().parseFromString(html, "application/xhtml+xml").documentElement;
    const elements = Array.from(body.getElementsByTagName("*"), (element) =>
      Object.assign(element, {
        replaceWith: (...nodes: (Node | string)[]) => {
          for (const node of nodes) {
            element.parentNode!.insertBefore(typeof node === "string" ? body.ownerDocument.createTextNode(node) : node, element);
          }
          element.parentNode!.removeChild(element);
        },
      }),
    );
    return { body: { querySelectorAll: () => elements, get innerHTML() { return Array.from(body.childNodes, String).join(""); } } };
  };
  const sanitize = new Function("DOMParser", `${stripTypeScriptTypes(source)}; return sanitizeDocxHtml;`)(
    function () { return { parseFromString }; },
  ) as (html: string, maxElements: number, options?: { links: boolean }) => { html: string };

  const text = (value: string) => `<w:r><w:t xml:space="preserve">${value}</w:t></w:r>`;
  const control = (checked: string, glyph: string) =>
    `<w:sdt><w:sdtPr><w14:checkbox><w14:checked w14:val="${checked}"/></w14:checkbox></w:sdtPr><w:sdtContent>${text(glyph)}</w:sdtContent></w:sdt>`;
  const field = (state: string) =>
    `<w:r><w:fldChar w:fldCharType="begin"><w:ffData><w:checkBox>${state}</w:checkBox></w:ffData></w:fldChar></w:r>` +
    `<w:r><w:instrText> FORMCHECKBOX </w:instrText></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>`;
  const paragraphs = [
    control("1", "☒") + text(" Yes ") + control("0", "☐") + text(" No"),
    field('<w:default w:val="0"/><w:checked/>') + text(" Yes ") + field('<w:default w:val="0"/>') + text(" No"),
    field('<w:default w:val="1"/>') + text(" Post ") + field('<w:default w:val="1"/><w:checked w:val="0"/>') + text(" Phone"),
    text("&lt;input checked/&gt;"),
  ];
  const W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml"';
  const form = zipSync({
    "[Content_Types].xml": strToU8("<Types/>"),
    "_rels/.rels": rels(`<Relationship Id="rId1" Type="${REL}/officeDocument" Target="word/document.xml"/>`),
    "word/document.xml": strToU8(`<w:document ${W}><w:body>${paragraphs.map((p) => `<w:p>${p}</w:p>`).join("")}</w:body></w:document>`),
  });
  for (const thumbnail of [false, true]) {
    const { archive } = repackDocxPreviewArchive("form.docx", form, 60, { keptImagesOnly: thumbnail });
    const { value } = await mammoth.convertToHtml({ buffer: Buffer.from(archive) });
    assert.equal(
      sanitize(value, 2000, { links: !thumbnail }).html,
      "<p>☒ Yes ☐ No</p><p>☒ Yes ☐ No</p><p>☒ Post ☐ Phone</p><p>&lt;input checked/&gt;</p>",
    );
  }
});

test("a .csv is split by what its own rows use", () => {
  for (const [text, delimiter] of [["a,b\n1;2,3\n", ","], ["N;B\nA;1.234,50\nB;99,00\n", ";"], ['"x;y",1\n"p;q",2\n', ","]]) assert.equal(withDelimiter(text!).delimiter, delimiter);
});

test("a marked column includes the rows not drawn, and says what it leaves out", () => {
  const sheet = readDelimited(Array.from({ length: 4000 }, (_, row) => `x,${1000 + row}`).join("\n"), ",", "a.csv");
  assert.equal(cellsText(sheet, [2, 3], null), "x\t1001\nx\t1002");
  assert.match(cellsText(sheet, null, ["B", "B"]), /^1000\n[\d\n]+\n\[\d+ more rows not included\]$/);
});

const DATES = workbook(
  `<worksheet xmlns="${MAIN}"><sheetData><row r="1">${[46089, 46089.5, 46089, 46089, 46089]
    .map((serial, index) => `<c r="${"ABCDE"[index]}1" s="${index + 1}"><v>${serial}</v></c>`)
    .join("")}</row></sheetData></worksheet>`,
  {
    "xl/styles.xml": strToU8(`<styleSheet xmlns="${MAIN}">
      <numFmts count="1"><numFmt numFmtId="164" formatCode="dd\\.mm\\.yyyy"/></numFmts>
      <cellXfs count="6"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="22"/><xf numFmtId="31"/><xf numFmtId="164"/><xf numFmtId="15"/></cellXfs>
    </styleSheet>`),
  },
);

test("xlsx: dates without an order of their own reach the model as yyyy-mm-dd", async () => {
  const { extractOfficeAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const line = "2026-03-08\t2026-03-08 12:00\t2026-03-08\t08.03.2026\t8-Mar-26";
  assert.equal(await extractOfficeAttachmentText(new File([new Uint8Array(DATES)], "dates.xlsx"), "XLSX"), `Sheet: One\n${line}`);
  assert.equal(cellsText((await readXlsx(DATES))[0]!, [1, 1], null), line);
});

test("xlsx: the viewer writes those dates the way the reader's region does", async () => {
  const { DateTimeFormat } = Intl;
  const shown = async (region: string) => {
    Intl.DateTimeFormat = function (locale?: string, options?: Intl.DateTimeFormatOptions) {
      return new DateTimeFormat(locale ?? region, options);
    } as typeof Intl.DateTimeFormat;
    try {
      return (await readXlsx(DATES))[0]!.rows[0]!.map((cell) => cell?.text);
    } finally {
      Intl.DateTimeFormat = DateTimeFormat;
    }
  };
  for (const [region, date] of [
    ["en-US", "3/8/2026"],
    ["en-GB", "08/03/2026"],
    ["de-DE", "08.03.2026"],
    ["fr-FR", "08/03/2026"],
    ["ja-JP", "2026/03/08"],
    ["th-TH", "8/3/2026"],
    ["fa-IR", "2026/3/8"],
    ["ar-EG", "8/3/2026"],
  ] as const) {
    assert.deepEqual(await shown(region), [date, `${date} 12:00`, date, "08.03.2026", "8-Mar-26"], region);
  }
  const storage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", { configurable: true, value: { getItem: () => '["en-GB"]' } });
  try {
    assert.equal((await shown("en-US"))[0], "08/03/2026");
  } finally {
    if (storage) Object.defineProperty(globalThis, "localStorage", storage);
    else delete (globalThis as { localStorage?: unknown }).localStorage;
  }
});
