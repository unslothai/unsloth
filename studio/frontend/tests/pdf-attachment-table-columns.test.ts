// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { readAttachmentText } = await import("../src/features/chat/attachment-content.ts");

type Placed = [x: number, y: number, text: string, font?: "F2"];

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
  { matrix = (x: number, y: number) => `1 0 0 1 ${x} ${y}`, font = HELVETICA, annotations = "" } = {},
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
    `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 400] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R /Annots [${annotations}] >>`,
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

// The first row's baseline; its cell runs from 4pt under it to 11pt over it.
const TOP = 300;
/** Rows 15pt apart from y = 300, each cell 6pt right of its column's left rule; an empty string draws nothing. */
const grid = (rules: number[], rows: string[][]): Placed[] =>
  rows.flatMap((row, r) => row.flatMap((text, c): Placed[] => (text ? [[rules[c]! + 6, TOP - 15 * r, text]] : [])));
/** The y of each flat rule of `count` rows 15pt tall under `top`. */
const edges = (count: number, top = TOP + 11) => Array.from({ length: count + 1 }, (_, r) => top - 15 * r);
/** A stroked line at each x, the height of the rows whose flat rules are at `ys`. */
const uprights = (xs: number[], ys: number[]) => xs.map((x) => `${x} ${ys.at(-1)} m ${x} ${ys[0]} l S`).join(" ");
const flats = (xs: number[], ys: number[]) => ys.map((y) => `${xs[0]} ${y} m ${xs.at(-1)} ${y} l S`).join(" ");
const ruled = (xs: number[], count: number, top = TOP + 11) =>
  `${uprights(xs, edges(count, top))} ${flats(xs, edges(count, top))}`;

const read = async (file: File) => {
  const { text } = await readAttachmentText(file, file.name, file.type);
  const heading = "## Page 1\n\n";
  assert.ok(text.startsWith(heading), text);
  return text.slice(heading.length);
};

const TITLE: Placed = [90, 330, "Quarterly sales"];
const RULES = [84, 228, 372, 516];
/** One operator per cell of a 3 by 3 table between RULES, given the cell's left, bottom, right and top. */
const cells = (draw: (l: number, b: number, r: number, t: number) => string) =>
  [0, 1, 2]
    .flatMap((r) => [0, 1, 2].map((c) => draw(RULES[c]!, TOP - 4 - 15 * r, RULES[c + 1]!, TOP + 11 - 15 * r)))
    .join(" ");
const FIRST = [["Region", "Q1", "Q2"], ["North", "$125,000", ""], ["South", "", "$75,000"]];
const SECOND = [["Region", "Q1", "Q2"], ["North", "", "$125,000"], ["South", "$75,000", ""]];
const PLAIN = "Region Q1 Q2\nNorth $125,000\nSouth $75,000";
const TABLE = "Region\tQ1\tQ2\nNorth\t\t$125,000\nSouth\t$75,000\t";

test("an attached pdf table keeps its columns when a cell is empty", async () => {
  // The two files draw the same words; only the column each amount sits in differs.
  assert.equal(
    await read(pdf([TITLE, ...grid(RULES, FIRST)], ruled(RULES, 3))),
    "Quarterly sales\nRegion\tQ1\tQ2\nNorth\t$125,000\t\nSouth\t\t$75,000",
  );
  assert.equal(await read(pdf([TITLE, ...grid(RULES, SECOND)], ruled(RULES, 3))), `Quarterly sales\n${TABLE}`);
});

test("a reversed baseline preserves the PDF's reading order", async () => {
  const options = { matrix: (x: number, y: number) => `-1 0 0 -1 ${640 - x} ${y}` };
  const placed = grid(RULES, SECOND).map(([x, y, text]): Placed => [x + 80, y, text]);
  const plain = await read(pdf(placed, "", options));
  assert.match(plain, /Region Q1 Q2/);
  assert.equal(await read(pdf(placed, ruled(RULES, 3), options)), plain);
});

// Filled rectangles rather than PDF dash settings: Chrome groups dashes in one fill but paints each dot separately.
function brokenGrid(length: number, gap: number, separate: boolean): string {
  const side = (x: number, y: number, span: number, vertical: boolean) => {
    const marks: string[] = [];
    for (let d = 0; d < span; d += length + gap) {
      const size = Math.min(length, span - d);
      marks.push(vertical ? `${x} ${y + d} 1 ${size} re` : `${x + d} ${y} ${size} 1 re`);
    }
    return marks.join(separate ? " f " : " ") + " f";
  };
  const ys = edges(3);
  return [
    ...RULES.map((x) => side(x, ys.at(-1)!, ys[0]! - ys.at(-1)!, true)),
    ...ys.map((y) => side(RULES[0]!, y, RULES.at(-1)! - RULES[0]!, false)),
  ].join(" ");
}

const RULED: [how: string, drawn: string][] = [
  ["detached margin lines on both sides", `${uprights([54, 554], [330, 240])} ${ruled(RULES, 3)}`],
  ["dashed filled borders", brokenGrid(3, 2, false)],
  ["dotted filled borders", brokenGrid(1, 1, true)],
  // Word and Chrome: each side of each cell its own thin filled bar, so two bars stand between neighbours.
  [
    "thin filled bars",
    cells((l, b, r, t) => `${l} ${b} 0.5 15 re f ${r - 0.5} ${b} 0.5 15 re f ${l} ${b} 144 0.5 re f ${l} ${t - 0.5} 144 0.5 re f`),
  ],
  ["a box around each cell", cells((l, b) => `${l} ${b} 144 15 re S`)],
  // Rounded corners: each side a straight edge between two curves.
  [
    "a rounded box around each cell",
    cells(
      (l, b, r, t) =>
        `${l + 2} ${b} m ${r - 2} ${b} l ${r} ${b} ${r} ${b} ${r} ${b + 2} c ${r} ${t - 2} l ` +
        `${r} ${t} ${r} ${t} ${r - 2} ${t} c ${l + 2} ${t} l ${l} ${t} ${l} ${t} ${l} ${t - 2} c ` +
        `${l} ${b + 2} l ${l} ${b} ${l} ${b} ${l + 2} ${b} c S`,
    ),
  ],
  ["rules over shaded cells", `0.9 g ${cells((l, b) => `${l} ${b} 144 15 re f`)} 0 g ${ruled(RULES, 3)}`],
  // Chrome: the whole drawing under a scaling, flipped page matrix.
  [
    "rules under a page matrix",
    `q 0.5 0 0 -0.5 0 400 cm ${uprights(RULES.map((x) => x * 2), [178, 268])} ` +
      `${flats(RULES.map((x) => x * 2), [178, 208, 238, 268])} Q`,
  ],
];
for (const [how, drawn] of RULED) {
  test(`a pdf table ruled with ${how} keeps its columns`, async () => {
    assert.equal(await read(pdf(grid(RULES, SECOND), drawn)), TABLE);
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

test("a tight pdf table keeps its columns when its cells are closer than a space", async () => {
  // "Region" ends 2pt short of the rule and "Q1" starts 6pt past it, at 10pt type.
  const rules = [81, 121, 169, 217];
  assert.equal(await read(pdf(grid(rules, SECOND), ruled(rules, 3))), TABLE);
});

test("a pdf table whose cells are drawn out of order reads each under its heading", async () => {
  const placed = grid(RULES, FIRST);
  const text = await read(pdf([...placed.slice(0, 3), ...placed.slice(3).reverse()], ruled(RULES, 3)));
  // pdf.js lists the South row first here, so it stands first.
  assert.equal(text, "Region\tQ1\tQ2\nSouth\t\t$75,000\nNorth\t$125,000\t");
});

// A task that wraps over two printed lines in a row 30pt tall, drawn cell by cell as LibreOffice does.
const wrapped = (owner: string): Placed[] => [
  ...grid(RULES, [["Task", "Owner", "Notes"]]),
  [90, 285, "Review the report"],
  [90, 270, "for the council"],
  ...(owner ? ([[234, 285, owner]] as Placed[]) : []),
  [378, 285, "Due Friday"],
  [90, 255, "Book room"], [234, 255, "Sam"], [378, 255, "Done"],
];
const WRAPPED_RULES = `${uprights(RULES, [311, 251])} ${flats(RULES, [311, 296, 266, 251])}`;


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

test("a ruled pdf table with every cell filled stays plain under a separate one between the same rules", async () => {
  const below = grid(RULES, [["East", "$5", "$6"], ["West", "$7", "$8"]]).map(([x, y, text]): Placed => [x, y - 75, text]);
  const text = await read(pdf([...grid(RULES, FIRST), ...below], `${ruled(RULES, 3)} ${ruled(RULES, 2, TOP - 64)}`));
  assert.equal(text, "Region\tQ1\tQ2\nNorth\t$125,000\t\nSouth\t\t$75,000\nEast $5 $6\nWest $7 $8");
});

test("a two-column pdf table keeps an empty cell on either side", async () => {
  const rules = [84, 294, 420];
  const text = await read(
    pdf(grid(rules, [["Item", "Amount"], ["Rent", "$1,200"], ["Deposit", ""], ["", "$300"]]), ruled(rules, 4)),
  );
  assert.equal(text, "Item\tAmount\nRent\t$1,200\nDeposit\t\n\t$300");
});

const COLUMNS = [34, 214, 404, 590];
const QUARTERS = [84, 192, 300, 408, 516];
const PROSE: Placed[] = [
  [40, 300, "By train"], [220, 300, "By car"],
  [40, 285, "Bring your ticket to the"], [40, 270, "station and find the platform."],
  [220, 285, "Check the weather before"], [220, 270, "you leave for the road."],
];
const PROSE_PLAIN =
  "By train By car\nBring your ticket to the\nstation and find the platform.\nCheck the weather before\nyou leave for the road.";
// Each of these reads exactly as it did before ruled tables were recognised.
const UNCHANGED: [what: string, placed: Placed[], drawn: string, expected: string][] = [
  ["a table with an empty cell and no rules", grid(RULES, FIRST), "", PLAIN],
  ["a borderless table beside a margin line", grid(RULES, FIRST), uprights([554], [330, 240]), PLAIN],
  ["a table with widely separated marks instead of borders", grid(RULES, FIRST), brokenGrid(1, 8, true), PLAIN],
  [
    "a ruled table with every cell filled",
    grid(RULES, [["Region", "Q1", "Q2"], ["North", "$125,000", "$90,000"], ["South", "$75,000", "$60,000"]]),
    ruled(RULES, 3),
    "Region Q1 Q2\nNorth $125,000 $90,000\nSouth $75,000 $60,000",
  ],
  [
    "a ruled table with every cell filled and one of them wrapped",
    wrapped("Lee"),
    WRAPPED_RULES,
    "Task Owner Notes\nReview the report\nfor the council\nLee Due Friday\nBook room Sam Done",
  ],
  // Two printed lines between the same rules may be one wrapped cell or two rows; read as one, the next two tables
  // would both say "North South", "$125,000", "$75,000". Q3 stays empty so that row would still have a cell to lose.
  [
    "a table ruled under its headings and not between its rows",
    grid(QUARTERS, [["Region", "Q1", "Q2", "Q3"], ["North", "$125,000", "", ""], ["South", "", "$75,000", ""]]),
    `${uprights(QUARTERS, edges(3))} ${flats(QUARTERS, [311, 296, 266])}`,
    "Region Q1 Q2 Q3\nNorth $125,000\nSouth $75,000",
  ],
  [
    "the same table with its amounts on the other rows",
    grid(QUARTERS, [["Region", "Q1", "Q2", "Q3"], ["North", "", "$75,000", ""], ["South", "$125,000", "", ""]]),
    `${uprights(QUARTERS, edges(3))} ${flats(QUARTERS, [311, 296, 266])}`,
    "Region Q1 Q2 Q3\nNorth $75,000\nSouth $125,000",
  ],
  [
    "a ruled table with a wrapped cell beside an empty one",
    wrapped(""),
    WRAPPED_RULES,
    "Task Owner Notes\nReview the report\nfor the council\nDue Friday\nBook room Sam Done",
  ],
  ["a table with upright rules and none between its rows", grid(RULES, FIRST), uprights(RULES, edges(3)), PLAIN],
  ["a table with rules between its rows and none between its columns", grid(RULES, FIRST), flats(RULES, edges(3)), PLAIN],
  ["a table whose cells are only shaded", grid(RULES, FIRST), `0.9 g ${cells((l, b) => `${l} ${b} 143 14 re f`)}`, PLAIN],
  ["a table whose cells are only clipping paths", grid(RULES, FIRST), cells((l, b) => `q ${l} ${b} 144 15 re W n Q`), PLAIN],
  [
    "a table with no rule over its first row",
    grid(RULES, FIRST),
    `${uprights(RULES, edges(3))} ${flats(RULES, edges(3).slice(1))}`,
    PLAIN,
  ],
  [
    // The second printed line of the wrapped row runs through the Owner column.
    "a table with a line inside it that crosses a rule",
    [...wrapped("").slice(0, 4), [90, 270, "for the council and the rest of the committee"], ...wrapped("").slice(5)],
    WRAPPED_RULES,
    "Task Owner Notes\nReview the report\nfor the council and the rest of the committee\nDue Friday\nBook room Sam Done",
  ],
  [
    "a table ruled between its columns but not along its sides",
    grid(RULES, FIRST),
    `${uprights(RULES.slice(1, 3), edges(3))} ${flats(RULES, edges(3))}`,
    PLAIN,
  ],
  [
    "a table with no rule along its right side",
    grid(RULES, FIRST),
    `${uprights(RULES.slice(0, 3), edges(3))} ${flats(RULES, edges(3))}`,
    PLAIN,
  ],
  [
    "a table with a value running across a rule",
    grid(RULES, [["Region", "Q1", "Q2"], ["North", "$125,000 carried over from the prior year", ""], ["South", "", "$75,000"]]),
    ruled(RULES, 3),
    "Region Q1 Q2\nNorth $125,000 carried over from the prior year\nSouth $75,000",
  ],
  [
    "a table with a cell spanning two rows",
    grid(RULES, FIRST),
    // no rule under "North" in the first column
    `${uprights(RULES, edges(3))} ${flats(RULES, [311, 296, 266])} ${flats(RULES.slice(1), [281])}`,
    PLAIN,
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
    `${[0, 1, 2].flatMap((r) => RULES.map((x) => `${x} ${TOP - 2 - 15 * r} m ${x} ${TOP + 4 - 15 * r} l S`)).join(" ")} ` +
      flats(RULES, edges(3)),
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
  // Chrome prints a background as a filled box: its sides are not rules.
  [
    "two columns of prose on shaded backgrounds",
    PROSE,
    "0.9 g 34 296 180 15 re f 214 296 180 15 re f 34 266 180 30 re f 214 266 180 30 re f",
    PROSE_PLAIN,
  ],
  // Headings over two boxed paragraphs: every box holds text, so no cell is lost.
  [
    "two columns of prose in ruled boxes",
    PROSE,
    `${uprights([34, 214, 394], [311, 266])} ${flats([34, 394], [311, 296, 266])}`,
    PROSE_PLAIN,
  ],
];
for (const [what, placed, drawn, expected] of UNCHANGED) {
  test(`${what} reads as the plain line join`, async () => {
    assert.equal(await read(pdf(placed, drawn)), expected);
  });
}

test("a ruled table drawn sideways on the page reads as the plain line join", async () => {
  // A quarter turn: each row runs up the page, so its upright rules lie flat and its flat ones stand upright.
  const rules = [34, 144, 254, 364];
  const turned = [89, 104, 119, 134];
  const drawn = `${rules.map((y) => `${turned[0]} ${y} m ${turned[3]} ${y} l S`).join(" ")} ${uprights(turned, [364, 34])}`;
  const text = await read(pdf(grid(rules, FIRST), drawn, { matrix: (x, y) => `0 1 -1 0 ${400 - y} ${x}` }));
  assert.equal(text, PLAIN);
});

test("a ruled right-to-left table reads as the plain line join", async () => {
  const placed = grid(RULES, [["ABC", "DE", "FA"], ["BCD", "EF", ""], ["CDE", "", "AB"]]);
  assert.equal(await read(pdf(placed, ruled(RULES, 3), { font: [HEBREW] })), "גבא הד או\nדגב וה\nהדג בא");
});

type Word = [x: number, text: string, font?: "F2"];
/** One line of words in the order they are drawn: Hebrew ones in F1, the others in F2. */
const readLine = (words: Word[], other = HELVETICA[1]!) =>
  read(pdf(words.map(([x, text, font]): Placed => (font ? [x, 330, text, font] : [x, 330, text])), "", { font: [HEBREW, other] }));

test("a right-to-left line drawn from left to right is read from its right end", async () => {
  const line: Word[] = [
    [40, ".1956", "F2"],
    [72, "DC"],
    [90, "1,250", "F2"],
    [122, "FE"],
    [140, "Foo", "F2"],
    [164, "bar", "F2"],
    [186, "FE"],
    [204, "(", "F2"],
    [208, "DC"],
    [220, ")", "F2"],
    [230, "BA"],
  ];
  assert.equal(await readLine(line), "אב (גד) הו Foo bar הו 1,250 גד 1956.");
});

test("a right-to-left line drawn from right to left keeps its order", async () => {
  assert.equal(await readLine([[104, "BA"], [84, "DC"], [66, "12", "F2"], [46, "FE"]]), "אבגד12הו");
});

test("a bracket listed as it was typed is not turned around", async () => {
  assert.equal(await readLine([[40, "DC"], [58, ")", "F2"], [62, "BA"], [74, "(", "F2"]]), "(אב) גד");
});

test("a vowel mark drawn before its letter is read after it", async () => {
  const point = HEBREW.replace("/Helvetica", "/Courier").replace("[600 ", "[0 ").replace("/afii57664", "/afii57799");
  assert.equal(await readLine([[40, "DC"], [58, "B"], [68, "A", "F2"], [64, "A"]], point), "א\u05b0ב גד");
});

test("right-to-left words in a left-to-right line are put in order where they stand", async () => {
  const line: Word[] = [[40, "See", "F2"], [66, "FE"], [84, "12", "F2"], [102, "BA"], [120, "here (or there)", "F2"]];
  assert.equal(await readLine(line), "See אב 12 הו here (or there)");
});

test("a number keeps its minus or plus-minus sign in a right-to-left line", async () => {
  const signs = HELVETICA[1]!.replace(" >>", " /Encoding << /Type /Encoding /Differences [43 /plusminus 45 /minus] >> >>");
  const line: Word[] = [[40, "FE"], [58, "5-3", "F2"], [80, "DC"], [98, "+3", "F2"], [116, "BA"], [134, "-12", "F2"], [158, "BA"]];
  assert.equal(await readLine(line, signs), "אב \u221212 אב ±3 גד 5\u22123 הו");
});

test("a comparison in a right-to-left line keeps its meaning", async () => {
  const signs = HELVETICA[1]!.replace(" >>", " /Encoding << /Type /Encoding /Differences [60 /lessequal 62 /greaterequal] >> >>");
  const line = (sign: string): Word[] => [[40, "DC"], [58, "10", "F2"], [75, sign, "F2"], [87, "5", "F2"], [98, "BA"]];
  assert.equal(await readLine(line(">"), signs), "אב 5 ≤ 10 גד");
  assert.equal(await readLine(line(">")), "אב 5 < 10 גד");
  // One piece, as drawn when all of it is in one font.
  assert.equal(await readLine([[40, "DC"], [58, "10 > 5", "F2"], [98, "BA"]], signs), "אב 5 ≤ 10 גד");
});

test("a fraction in a right-to-left line is not turned over", async () => {
  const slash = HELVETICA[1]!.replace(" >>", " /Encoding << /Type /Encoding /Differences [47 /fraction] >> >>");
  assert.equal(await readLine([[40, "DC"], [58, "1/2", "F2"], [80, "BA"]], slash), "אב 1\u20442 גד");
});

test("a power with a sign in a right-to-left line is not turned over", async () => {
  const powers = HELVETICA[1]!.replace(" >>", " /Encoding << /Type /Encoding /Differences [42 /uni00B3 /uni207A 45 /uni207B] >> >>");
  for (const [drawn, sign] of [["10-*", "\u207b"], ["10+*", "\u207a"]]) {
    assert.equal(await readLine([[40, "DC"], [58, drawn!, "F2"], [84, "BA"]], powers), `אב 10${sign}³ גד`);
  }
});

test("a number keeps the signs drawn in another font, as the ₪ of a web font is", async () => {
  const signs = HEBREW.replace("/LastChar 70", "/LastChar 74")
    .replace("600]", "600 600 600 600 600]")
    .replace("/afii57669]", "/afii57669 /minus /plusminus /degree /Euro]");
  const number = (...pieces: Word[]) => {
    const words: Word[] = [[40, "DC"], [52, " ", "F2"], ...pieces, [90, "BA"]];
    const placed = words.map(([x, text, font]): Placed => (font ? [x, 330, text, font] : [x, 330, text]));
    return read(pdf(placed, "", { font: [signs, HELVETICA[1]!] }));
  };
  assert.equal(await number([58, "12", "F2"], [69.1, "G"], [75.1, "3", "F2"]), "אב 12\u22123 גד");
  assert.equal(await number([58, "G"], [64, "12", "F2"]), "אב \u221212 גד");
  assert.equal(await number([58, "H"], [64, "5", "F2"]), "אב ±5 גד");
  assert.equal(await number([58, "45", "F2"], [69.1, "I"]), "אב 45° גד");
  assert.equal(await number([58, "J"], [64, "300", "F2"]), "אב €300 גד");
});

test("on a right-to-left page a mostly English line is read from the side it is aligned to", async () => {
  // Hebrew lines end at x=400, English ones start at x=40.
  const hebrew = (y: number, length: number): Placed => [400 - length * 6, y, "ABCDEF".repeat(10).slice(0, length)];
  const placed: Placed[] = [
    hebrew(380, 60),
    hebrew(360, 50),
    [40, 340, "See", "F2"],
    [66, 340, "BA"],
    [84, 340, "here", "F2"],
    [310, 320, "Visual Studio", "F2"],
    [376, 320, "DCBA"],
    hebrew(300, 55),
  ];
  const lines = (await read(pdf(placed, "", { font: [HEBREW, HELVETICA[0]!] }))).split("\n");
  assert.deepEqual(lines.slice(2, 4), ["See אב here", "אבגד Visual Studio"]);
});

/** A line of words for each row, 20pt apart, in the fonts of readLine. */
const readLines = (rows: Word[][]) =>
  read(
    pdf(
      rows.flatMap((row, r) => row.map(([x, text, font]): Placed => (font ? [x, 330 - 20 * r, text, font] : [x, 330 - 20 * r, text]))),
      "",
      { font: [HEBREW, HELVETICA[1]!] },
    ),
  );

test("a table of right-to-left words on a left-to-right page keeps its columns", async () => {
  const head: Word[] = [[40, "Item", "F2"], [80, "Qty", "F2"], [116, "Total", "F2"]];
  const row: Word[] = [[40, "BA"], [80, "3", "F2"], [102, "15.00", "F2"]];
  const letters: Word[] = [[40, "A"], [56, "1", "F2"], [72, "B"], [88, "20", "F2"]];
  assert.equal(await readLines([head, row, letters]), "Item Qty Total\nאב 3 15.00\nא 1 ב 20");
});

test("numbers close to a right-to-left cell of a left-to-right row stay in their columns", async () => {
  const head: Word[] = [[40, "Item", "F2"], [80, "Hebrew", "F2"], [124, "Qty", "F2"], [150, "Total", "F2"]];
  const row: Word[] = [[40, "Pen", "F2"], [80, "DC"], [96, "BA"], [112, "3", "F2"], [122, "15", "F2"]];
  assert.equal(await readLines([head, row]), "Item Hebrew Qty Total\nPen אב גד 3 15");
});

test("a table drawn from left to right on a right-to-left page keeps its headings over its numbers", async () => {
  const rows: Word[][] = [
    [[40, "BA"], [76, "DC"], [112, "FE"]],
    [[40, "2021", "F2"], [76, "100", "F2"], [112, "50", "F2"]],
    [[40, "2022", "F2"], [76, "240", "F2"], [112, "75", "F2"]],
  ];
  assert.equal(await readLines(rows), "אב גד הו\n2021 100 50\n2022 240 75");
});

test("one row of numbers is enough to keep the headings of a table over it", async () => {
  const head: Word[] = [[40, "BA"], [76, "DC"], [112, "FE"]];
  const table = (...row: string[]) => readLines([head, row.map((text, i): Word => [40 + 36 * i, text, "F2"])]);
  assert.equal(await table("2021", "100", "50"), "אב גד הו\n2021 100 50");
  assert.equal(await table("2021", "EUR", "50"), "אב גד הו\n2021 EUR 50");
  assert.equal(await table("2021", "-", "50"), "אב גד הו\n2021 - 50");
  const wide: Word[][] = [[[40, "BADCFE"], [106, "DCBAFE"]], [[40, "1", "F2"], [106, "2", "F2"]]];
  assert.equal(await readLines(wide), "הוגדאב הואבגד\n1 2");
});

test("numbers in two corners of a right-to-left page are not a row of a table", async () => {
  const rows: Word[][] = [[[40, "BA"], [76, "DC"], [112, "FE"]], [[40, "3/30", "F2"], [400, "20-09967", "F2"]]];
  assert.equal(await readLines(rows), "הו גד אב\n3/30 20-09967");
});

test("brackets of every kind face the words they hold, however the file lists them", async () => {
  for (const [open, close] of ["()", "[]", "{}"]) {
    assert.equal(await readLine([[40, "DC"], [58, close!, "F2"], [62, "BA"], [74, open!, "F2"]]), `${open}אב${close} גד`);
    assert.equal(await readLine([[40, "DC"], [58, open!, "F2"], [62, "BA"], [74, close!, "F2"]]), `${open}אב${close} גד`);
  }
  // Two notes with words between them, listed as they look: "] words [" is not a pair.
  const notes: Word[] = [[40, "[2]", "F2"], [54, "DC"], [70, "[1]", "F2"], [84, "BA"]];
  assert.equal(await readLine(notes), "אב [1] גד [2]");
});

test("a list of right-to-left words keeps the order its commas show", async () => {
  const line: Word[] = [[40, "before", "F2"], [76, "A"], [82, ",", "F2"], [88, "B"], [94, ",", "F2"], [100, "C"], [109, "respectively", "F2"]];
  assert.equal(await readLine(line), "before א, ב, ג respectively");
});

test("a number after right-to-left words drawn in their reading order stays after them", async () => {
  const line: Word[] = [[40, "Conjunctive", "F2"], [122, "BA"], [110, "DC"], [137, "21", "F2"]];
  assert.equal(await readLine(line), "Conjunctive אבגד 21");
});

test("a ruled table in a file with a NUL character outside it reads as the plain line join", async () => {
  // The row marker is a NUL, so one of the file's own would misplace the rows.
  const placed: Placed[] = [[90, 330, "QuarterlyG sales"], ...grid(RULES, FIRST)];
  assert.equal(await read(pdf(placed, ruled(RULES, 3), { font: NUL_FONT })), `Quarterly\u0000 sales\n${PLAIN}`);
});

test("a pdf page whose rules were listed lets go of its decoded images", async (t) => {
  const { getDocumentProxy } = await import("unpdf");
  const file = pdf(grid(RULES, FIRST), ruled(RULES, 3));
  const doc = await getDocumentProxy(new Uint8Array(await file.arrayBuffer()));
  const proto = Object.getPrototypeOf(await doc.getPage(1));
  await doc.destroy();
  const listed = new Set<object>();
  const cleaned = new Set<object>();
  const { getOperatorList, cleanup } = proto;
  t.mock.method(proto, "getOperatorList", function (this: object, ...args: unknown[]) {
    listed.add(this);
    return getOperatorList.apply(this, args);
  });
  t.mock.method(proto, "cleanup", function (this: object, ...args: unknown[]) {
    cleaned.add(this);
    return cleanup.apply(this, args);
  });
  assert.equal(await read(file), "Region\tQ1\tQ2\nNorth\t$125,000\t\nSouth\t\t$75,000");
  assert.equal(listed.size, 1);
  assert.deepEqual([...listed].filter((page) => !cleaned.has(page)), []);
});

test("sticky notes follow the text, with their page; links and hidden notes do not", async () => {
  const annotations = [["Text", "Check\\nthis", "/T (Sam)"], ["FreeText", "Aside", ""], ["Link", "tooltip", ""], ["Text", "hidden", "/F 2"]]
    .map(([subtype, contents, extra]) => `<< /Type /Annot /Subtype /${subtype} /Rect [10 10 30 30] /Contents (${contents}) ${extra} >>`)
    .join(" ");
  assert.equal(await read(pdf([TITLE], "", { annotations })), "Quarterly sales\n\n[Note on page 1 by Sam: Check this]\n[Note on page 1: Aside]");
});

const column = (x: number, texts: string[], top = 300, step = 15): Placed[] =>
  texts.flatMap((text, i): Placed[] => (text ? [[x, top - step * i, text]] : []));
const NAILS = ["Manicure", "Luxury Manicure", "Pedicure", "Luxury Pedicure"];
const NAIL_PRICES = ["$9", "$14", "$10", "$12"];
const FACE = ["Facial", "Hot stone massage", "Waxing", "Eyebrow tint"];
const FACE_PRICES = ["$35", "$60", "$22", "$8"];
const HAIR = ["Cut and wash", "Perm", "Colour", "Blow dry"];
const PRICE_LISTS: [what: string, placed: Placed[], expected: string[]][] = [
  [
    "after the names",
    [...column(40, NAILS), ...column(200, NAIL_PRICES)],
    ["Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12"],
  ],
  [
    "before the names",
    [...column(200, NAIL_PRICES), ...column(40, NAILS)],
    ["Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12"],
  ],
  [
    "after two columns of names",
    [...column(40, NAILS), ...column(260, FACE), ...column(200, NAIL_PRICES), ...column(420, FACE_PRICES, 298)],
    [
      "Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12",
      "Facial $35", "Hot stone massage $60", "Waxing $22", "Eyebrow tint $8",
    ],
  ],
  [
    "in two columns, with lines about the dishes between the names",
    [
      ...column(40, ["Soup", "of the day", "Burger", "beef and cheese", "Salad"]),
      ...column(200, ["6", "12", "9.50"], 300, 30),
      ...column(260, ["8", "15.50", "11"], 300, 30),
    ],
    ["Soup 6 8", "of the day", "Burger 12 15.50", "beef and cheese", "Salad 9.50 11"],
  ],
  [
    "after the names, on a page with other prices right before their names,",
    [...column(40, FACE), ...column(200, FACE_PRICES), ...column(225, HAIR), ...column(40, NAILS, 200), ...column(300, NAIL_PRICES, 200)],
    [...FACE, ...FACE_PRICES, ...HAIR, "Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12"],
  ],
  [
    "after the names, with words far to the right of some,",
    [...column(40, FACE), ...column(160, FACE_PRICES), ...column(400, HAIR), ...column(40, NAILS, 200), ...column(300, NAIL_PRICES, 200)],
    [
      "Facial $35", "Hot stone massage $60", "Waxing $22", "Eyebrow tint $8", ...HAIR,
      "Manicure $9", "Luxury Manicure $14", "Pedicure $10", "Luxury Pedicure $12",
    ],
  ],
  [
    "in two columns, above a part of the page with one price each",
    [...column(40, [...NAILS, "", "", "", ...FACE]), ...column(200, [...NAIL_PRICES, "", "", "", ...FACE_PRICES]), ...column(260, ["$12", "$18", "$15", "$16"])],
    [
      "Manicure $9 $12", "Luxury Manicure $14 $18", "Pedicure $10 $15", "Luxury Pedicure $12 $16",
      "Facial $35", "Hot stone massage $60", "Waxing $22", "Eyebrow tint $8",
    ],
  ],
];
for (const [what, placed, expected] of PRICE_LISTS) {
  test(`prices drawn ${what} stand behind the names on their printed lines`, async () => {
    assert.equal(await read(pdf(placed)), expected.join("\n"));
  });
}

test("the numbers of the dishes in the next column stay before their dishes", async () => {
  const placed = [...column(40, NAILS), ...column(200, ["31", "33", "34", "38"]), ...column(225, FACE), ...column(420, FACE_PRICES)];
  assert.equal(
    await read(pdf(placed)),
    [...NAILS, "31", "33", "34", "38", "Facial $35", "Hot stone massage $60", "Waxing $22", "Eyebrow tint $8"].join("\n"),
  );
});

const LEFT_ALONE: [what: string, placed: Placed[]][] = [
  ["the scale of a chart", [...column(40, NAILS), ...column(200, ["10", "5", "0", "-5"])]],
  ["prices printed before their names", [...column(40, NAIL_PRICES), ...column(70, NAILS), ...column(300, FACE_PRICES), ...column(370, FACE)]],
  ["form numbers before their titles", [...column(40, NAILS), ...column(200, ["501", "503", "519", "526"]), ...column(225, FACE)]],
  ["the scale of a chart in thousands", [...column(40, NAILS), ...column(200, ["2,000", "1,500", "1,000", "500"])]],
  ["the scale of a chart in thousands with points", [...column(40, NAILS), ...column(200, ["2.000", "1.500", "1.000", "500"])]],
  ["the logarithmic scale of a chart", [...column(40, NAILS), ...column(200, ["1,000", "100", "10", "1"])]],
  ["two columns of prices, the right one drawn first,", [...column(40, NAILS), ...column(260, ["Large", ...FACE_PRICES], 315), ...column(200, ["Small", ...NAIL_PRICES], 315)]],
  ["running text beside a column of numbers", [...column(40, ["The rate rose again in", "the last quarter, while", "wages did not follow", "as the bank expected"]), ...column(200, ["31", "8", "55", "12"])]],
  ["prices between the lines of the names", [...column(40, NAILS), ...column(200, NAIL_PRICES, 308)]],
  ["a price above the first name", [...column(40, NAILS), ...column(200, ["$20", ...NAIL_PRICES], 315)]],
  ["prices between two lines that could both be theirs", [...column(40, NAILS, 300, 30), ...column(40, FACE, 293, 30), ...column(200, NAIL_PRICES, 296, 30)]],
  ["a list in which one row has a price range as well", [...column(40, NAILS), ...column(200, NAIL_PRICES), [260, 270, "$8 - $11"]]],
  ["a list in which one price is not given", [...column(40, NAILS), ...column(200, ["$9", "$14", "$10", "N/A"]), ...column(260, FACE_PRICES)]],
  ["two columns of prices, the second without its last", [...column(40, NAILS), ...column(200, NAIL_PRICES), ...column(260, FACE_PRICES.slice(0, 3))]],
  ["two columns of prices, the first without its last", [...column(40, NAILS), ...column(200, NAIL_PRICES.slice(0, 3)), ...column(260, FACE_PRICES)]],
  ["two columns of prices, the second with only the one that the first lacks", [...column(40, NAILS), ...column(200, NAIL_PRICES.slice(0, 3)), ...column(260, ["", "", "", "$8"])]],
  ["money out and money in, one of them per row", [...column(40, [...NAILS, ...FACE]), ...column(200, ["$9", "", "$14", "", "$10", "", "$12"]), ...column(260, ["", "$35", "", "$60", "", "$22", "", "$8"])]],
  ["two columns of prices, the first with a word as its last", [...column(40, NAILS), ...column(200, [...NAIL_PRICES.slice(0, 3), "Free"]), ...column(260, FACE_PRICES)]],
  ["two columns of prices, the first with words between its heading and its prices", [...column(40, NAILS), ...column(200, ["Small", "from 9", ...NAIL_PRICES.slice(1)], 315), ...column(260, ["Large", ...FACE_PRICES], 315)]],
  ["two prices alone", [...column(40, NAILS), ...column(200, ["$9", "$14"])]],
  ["two prices on a page with a longer list of numbers", [...column(40, NAILS), ...column(200, ["$9", "$14"]), ...column(40, ["7", "2", "5"], 200)]],
];
for (const [what, placed] of LEFT_ALONE) {
  test(`${what}: the pdf text keeps the order it is drawn in`, async () => {
    assert.equal(await read(pdf(placed)), placed.map(([, , text]) => text).join("\n"));
  });
}

const ADDRESS = ["Acme Limited", "Rose Street 14", "London", "United Kingdom"];
const INVOICE = [...column(40, ADDRESS), ...column(306, ["Item", "501", "519", "503", "526"], 315), ...column(406, ["Amount", ...NAIL_PRICES], 315)];
const SIDES = [300, 400, 500];
const INVOICE_RULES: [how: string, drawn: string][] = [
  ["lines", ruled(SIDES, 5, 326)],
  ["thin boxes", [...SIDES.map((x) => `${x} 251 1 75 re f`), ...edges(5, 326).map((y) => `300 ${y} 201 1 re f`)].join(" ")],
  ["lines between its rows only", flats(SIDES, edges(5, 326))],
];
for (const [how, drawn] of INVOICE_RULES) {
  test(`the amounts of a table ruled with ${how} stay out of the address beside it`, async () => {
    assert.equal(await read(pdf(INVOICE, drawn)), INVOICE.map(([, , text]) => text).join("\n"));
  });
}

test("prices in a ruled table and in boxes of their own stand behind their names", async () => {
  const placed = [...column(40, NAILS), ...column(306, NAIL_PRICES)];
  const expected = "Manicure $9\nLuxury Manicure $14\nPedicure $10\nLuxury Pedicure $12";
  assert.equal(await read(pdf(placed, ruled([34, 300, 400], 4))), expected);
  assert.equal(await read(pdf(placed, ruled([300, 400], 4))), expected);
});
