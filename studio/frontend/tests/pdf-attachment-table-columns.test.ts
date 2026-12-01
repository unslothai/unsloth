// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { readAttachmentText } = await import("../src/features/chat/attachment-content.ts");

type Placed = [x: number, y: number, text: string, font?: "F2"];

// F1 for everything, F2 where a string asks for it.
const HELVETICA = [
  "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
  "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
];
// A to F drawn as six Hebrew letters, each 6pt wide at 10pt.
const HEBREW =
  "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 65 /LastChar 70 /Widths [600 600 600 600 600 600] " +
  "/Encoding << /Type /Encoding /Differences [65 /afii57664 /afii57665 /afii57666 /afii57667 /afii57668 /afii57669] >> >>";
// G reads as U+0000 through the font's ToUnicode map.
const NUL_CMAP =
  "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /N def /CMapType 2 def " +
  "1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfchar <47> <0000> endbfchar " +
  "endcmap CMapName currentdict /CMap defineresource pop end end";
const NUL_FONT = [
  "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
  `<< /Length ${NUL_CMAP.length} >>\nstream\n${NUL_CMAP}\nendstream`,
];

/** One 600 by 400 page: `drawn` operators, then each string in 10pt type at its own position, in the order given. */
function pdf(
  placed: Placed[],
  drawn = "",
  { matrix = (x: number, y: number) => `1 0 0 1 ${x} ${y}`, font = HELVETICA } = {},
): File {
  const content = [
    drawn,
    ...placed.map(
      ([x, y, text, name = "F1"]) => `BT /${name} 10 Tf ${matrix(x, y)} Tm (${text.replace(/[\\()]/g, "\\$&")}) Tj ET`,
    ),
  ].join("\n");
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 400] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`,
    ...font,
  ];
  let body = "%PDF-1.4\n";
  const offsets = objects.map((object, index) => {
    const offset = body.length;
    body += `${index + 1} 0 obj\n${object}\nendobj\n`;
    return offset;
  });
  const xref = body.length;
  body += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  body += offsets.map((offset) => `${String(offset).padStart(10, "0")} 00000 n \n`).join("");
  body += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return new File([Uint8Array.from(body, (char) => char.charCodeAt(0))], "table.pdf", { type: "application/pdf" });
}

const TOP = 300;
/** Rows 15pt apart from y = 300, each cell 6pt right of its column's left rule; an empty string draws nothing. */
const grid = (rules: number[], rows: string[][]): Placed[] =>
  rows.flatMap((row, r) => row.flatMap((text, c): Placed[] => (text ? [[rules[c]! + 6, TOP - 15 * r, text]] : [])));
/** An upright stroked line at each x, the height of `count` rows. */
const ruled = (xs: number[], count: number, top = TOP + 11) =>
  xs.map((x) => `${x} ${top - 15 * count} m ${x} ${top} l S`).join(" ");

const read = async (file: File) => (await readAttachmentText(file, file.name, file.type)).text;

const TITLE: Placed = [90, 330, "Quarterly sales"];
const RULES = [84, 228, 372, 516];
const FIRST = [["Region", "Q1", "Q2"], ["North", "$125,000", ""], ["South", "", "$75,000"]];
const SECOND = [["Region", "Q1", "Q2"], ["North", "", "$125,000"], ["South", "$75,000", ""]];
const PLAIN = "Region Q1 Q2\nNorth $125,000\nSouth $75,000";

test("an attached pdf table keeps its columns when a cell is empty", async () => {
  // The two files draw the same words; only the column each amount sits in differs.
  assert.equal(
    await read(pdf([TITLE, ...grid(RULES, FIRST)], ruled(RULES, 3))),
    "Quarterly sales\nRegion\tQ1\tQ2\nNorth\t$125,000\t\nSouth\t\t$75,000",
  );
  assert.equal(
    await read(pdf([TITLE, ...grid(RULES, SECOND)], ruled(RULES, 3))),
    "Quarterly sales\nRegion\tQ1\tQ2\nNorth\t\t$125,000\nSouth\t$75,000\t",
  );
});

for (const [how, drawn] of [
  // Word: each cell side its own thin filled bar.
  ["thin filled bars", [0, 1, 2].flatMap((r) => RULES.map((x) => `${x} ${TOP - 4 - 15 * r} 0.5 15 re f`)).join(" ")],
  // A stroked box around every cell.
  ["a box around each cell", [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => `${RULES[c]} ${TOP - 4 - 15 * r} 144 15 re S`)).join(" ")],
  // Rounded corners: each side a straight edge between two curves.
  [
    "a rounded box around each cell",
    [0, 1, 2]
      .flatMap((r) =>
        [0, 1, 2].map((c) => {
          const [l, b, rt, t] = [RULES[c]!, TOP - 4 - 15 * r, RULES[c]! + 144, TOP + 11 - 15 * r];
          return (
            `${l + 2} ${b} m ${rt - 2} ${b} l ${rt} ${b} ${rt} ${b} ${rt} ${b + 2} c ${rt} ${t - 2} l ` +
            `${rt} ${t} ${rt} ${t} ${rt - 2} ${t} c ${l + 2} ${t} l ${l} ${t} ${l} ${t} ${l} ${t - 2} c ` +
            `${l} ${b + 2} l ${l} ${b} ${l} ${b} ${l + 2} ${b} c S`
          );
        }),
      )
      .join(" "),
  ],
  // Chrome: the whole drawing under a scaling, flipped page matrix.
  ["rules under a page matrix", `q 0.5 0 0 -0.5 0 400 cm ${RULES.map((x) => `${x * 2} 178 m ${x * 2} 268 l S`).join(" ")} Q`],
] as const) {
  test(`a pdf table ruled with ${how} keeps its columns`, async () => {
    assert.equal(await read(pdf(grid(RULES, SECOND), drawn)), "Region\tQ1\tQ2\nNorth\t\t$125,000\nSouth\t$75,000\t");
  });
}

test("a pdf table keeps an empty first cell, a lone label, wide gaps inside a cell and the text around it", async () => {
  const rules = [84, 194, 314, 434, 520];
  const text = await read(
    pdf(
      [
        TITLE,
        ...grid(rules, [
          ["Team name", "Home city", "Head coach", "Wins"],
          ["", "New York", "Ana Lima", "12"],
          ["Green Bay Rovers", "", "", ""],
          ["Red Stars", "San Jose", "Li W", ""],
        ]),
        // "Li Wei" as two strings in two fonts set back to back, then a third far along the same cell
        [340, 255, "ei", "F2"],
        [400, 255, "Jr."],
        [90, 220, "Figures are for the 2025 season."],
      ],
      ruled(rules, 4),
    ),
  );
  assert.equal(
    text,
    "Quarterly sales\n" +
      "Team name\tHome city\tHead coach\tWins\n" +
      "\tNew York\tAna Lima\t12\n" +
      "Green Bay Rovers\t\t\t\n" +
      "Red Stars\tSan Jose\tLi Wei Jr.\t\n" +
      "Figures are for the 2025 season.",
  );
});

test("a pdf table reads a figure under its heading wherever each sits in the column", async () => {
  // Headings at the left of their cells, figures at the right: nothing lines up but the rules.
  const text = await read(
    pdf(
      [
        [90, 300, "Region"], [234, 300, "Q1"], [378, 300, "Q2"],
        [90, 285, "North"], [322, 285, "$125,000"],
        [90, 270, "South"], [471, 270, "$75,000"],
      ],
      ruled(RULES, 3),
    ),
  );
  assert.equal(text, "Region\tQ1\tQ2\nNorth\t$125,000\t\nSouth\t\t$75,000");
});

test("a ruled pdf table with every cell filled stays plain under one with an empty cell", async () => {
  // As many columns as the table above it, between other rules.
  const other = [84, 200, 400, 516];
  const below: Placed[] = [
    [90, 255, "Item"], [206, 255, "Amount"], [406, 255, "Paid"],
    [90, 240, "Rent"], [206, 240, "$1,200"], [406, 240, "Yes"],
  ];
  const text = await read(pdf([...grid(RULES, FIRST), ...below], `${ruled(RULES, 3)} ${ruled(other, 2, TOP - 34)}`));
  assert.equal(text, "Region\tQ1\tQ2\nNorth\t$125,000\t\nSouth\t\t$75,000\nItem Amount Paid\nRent $1,200 Yes");
});

test("a two-column pdf table keeps an empty cell on either side", async () => {
  const rules = [84, 294, 420];
  const text = await read(
    pdf(grid(rules, [["Item", "Amount"], ["Rent", "$1,200"], ["Deposit", ""], ["", "$300"]]), ruled(rules, 4)),
  );
  assert.equal(text, "Item\tAmount\nRent\t$1,200\nDeposit\t\n\t$300");
});

const COLUMNS = [34, 214, 404, 590];
// Each of these reads exactly as it did before ruled tables were recognised.
const UNCHANGED: [what: string, placed: Placed[], drawn: string, expected: string][] = [
  ["a table with an empty cell and no rules", grid(RULES, FIRST), "", PLAIN],
  [
    "a ruled table with every cell filled",
    grid(RULES, [["Region", "Q1", "Q2"], ["North", "$125,000", "$90,000"], ["South", "$75,000", "$60,000"]]),
    ruled(RULES, 3),
    "Region Q1 Q2\nNorth $125,000 $90,000\nSouth $75,000 $60,000",
  ],
  [
    "a table whose cells are only clipping paths",
    grid(RULES, FIRST),
    [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => `q ${RULES[c]} ${TOP - 4 - 15 * r} 144 15 re W n Q`)).join(" "),
    PLAIN,
  ],
  ["a table with no rule along its right side", grid(RULES, FIRST), ruled(RULES.slice(0, 3), 3), PLAIN],
  [
    "a ruled table whose rows under the headings are drawn from right to left",
    [...grid(RULES, FIRST).slice(0, 3), ...grid(RULES, FIRST).slice(3).reverse()],
    ruled(RULES, 3),
    // pdf.js marks no gap before text that steps back
    "Region Q1 Q2\n$75,000South\n$125,000North",
  ],
  ["a table ruled between its columns but not along its sides", grid(RULES, FIRST), ruled(RULES.slice(1, 3), 3), PLAIN],
  [
    "a table with a value running across a rule",
    grid(RULES, [["Region", "Q1", "Q2"], ["North", "$125,000 carried over from the prior year", ""], ["South", "", "$75,000"]]),
    ruled(RULES, 3),
    "Region Q1 Q2\nNorth $125,000 carried over from the prior year\nSouth $75,000",
  ],
  [
    "a table with no row that fills every cell",
    grid(RULES, [["Region", "Q1", ""], ["North", "", "$125,000"], ["South", "$75,000", ""]]),
    ruled(RULES, 3),
    "Region Q1\nNorth $125,000\nSouth $75,000",
  ],
  [
    "columns marked by strokes shorter than the type",
    grid(RULES, FIRST),
    [0, 1, 2].flatMap((r) => RULES.map((x) => `${x} ${TOP - 2 - 15 * r} m ${x} ${TOP + 4 - 15 * r} l S`)).join(" "),
    PLAIN,
  ],
  [
    "justified prose with wide gaps between words",
    [
      [90, 300, "The committee met on"], [222, 300, "Tuesday to review"], [334, 300, "the proposal for"],
      [90, 285, "the new water"], [176, 285, "treatment plant and several"], [326, 285, "members raised"],
      [90, 270, "concerns about the projected cost."],
    ],
    "",
    "The committee met on Tuesday to review the proposal for\nthe new water treatment plant and several members raised\nconcerns about the projected cost.",
  ],
  [
    "three columns of prose drawn line by line",
    grid(COLUMNS, [
      ["The committee met on Tuesday to", "Several members raised concerns", "The engineering report shows"],
      ["review the proposal for the plant.", "about the projected cost.", "the plant cannot meet demand."],
      ["It voted 7 to 2 to approve it.", "", "Repairs would cost far more."],
    ]),
    "",
    "The committee met on Tuesday to Several members raised concerns The engineering report shows\n" +
      "review the proposal for the plant. about the projected cost. the plant cannot meet demand.\n" +
      "It voted 7 to 2 to approve it. Repairs would cost far more.",
  ],
  [
    "boxed columns of prose with a rule between them, drawn one column after the other",
    [
      [40, 300, "The committee met on Tuesday to"], [40, 285, "review the proposal for the plant."],
      [220, 300, "Several members raised concerns"], [220, 285, "about the projected cost."],
    ],
    ruled([34, 214, 404], 2),
    "The committee met on Tuesday to\nreview the proposal for the plant.\nSeveral members raised concerns\nabout the projected cost.",
  ],
];
for (const [what, placed, drawn, expected] of UNCHANGED) {
  test(`${what} reads as the plain line join`, async () => {
    assert.equal(await read(pdf(placed, drawn)), expected);
  });
}

test("a ruled table drawn sideways on the page reads as the plain line join", async () => {
  // A quarter turn: each row runs up the page between rules that now lie flat.
  const rules = [34, 144, 254, 364];
  const flat = rules.map((y) => `${400 - TOP - 11} ${y} m ${400 - TOP + 34} ${y} l S`).join(" ");
  const text = await read(pdf(grid(rules, FIRST), flat, { matrix: (x, y) => `0 1 -1 0 ${400 - y} ${x}` }));
  assert.equal(text, PLAIN);
});

test("a ruled right-to-left table reads as the plain line join", async () => {
  const placed = grid(RULES, [["ABC", "DE", "FA"], ["BCD", "EF", ""], ["CDE", "", "AB"]]);
  assert.equal(await read(pdf(placed, ruled(RULES, 3), { font: [HEBREW] })), "גבא הד או\nדגב וה\nהדג בא");
});

test("a ruled table in a file with a NUL character outside it reads as the plain line join", async () => {
  // The row marker is a NUL, so one of the file's own would misplace the rows.
  const placed: Placed[] = [[90, 330, "QuarterlyG sales"], ...grid(RULES, FIRST)];
  assert.equal(await read(pdf(placed, ruled(RULES, 3), { font: NUL_FONT })), `Quarterly\u0000 sales\n${PLAIN}`);
});
