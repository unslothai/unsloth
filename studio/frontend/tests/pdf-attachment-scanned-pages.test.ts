// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

const { extractPdfAttachmentText } = await import("../src/features/chat/attachment-content.ts");
const { setAuthFetchHandler } = await import("./helpers/store-stubs/auth.ts");
const { recordedToasts } = await import("./helpers/store-stubs/toast.ts");

function pdf(pages: { content: string; resources: string; annots?: string; rotate?: number }[], extra: string[], size = "200 200"): Uint8Array<ArrayBuffer> {
  const first = 3 + pages.length;
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    `<< /Type /Pages /Kids [${pages.map((_, i) => `${3 + i} 0 R`).join(" ")}] /Count ${pages.length} >>`,
    ...pages.map(
      ({ resources, annots, rotate }, i) =>
        `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${size}] /Resources ${resources} /Contents ${first + i} 0 R${annots ? ` /Annots ${annots}` : ""}${rotate ? ` /Rotate ${rotate}` : ""} >>`,
    ),
    ...pages.map(({ content }) => `<< /Length ${content.length} >>\nstream\n${content}\nendstream`),
    ...extra,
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
  return Uint8Array.from(body, (char) => char.charCodeAt(0));
}

const typedPage = (words: string, font: number) => ({
  content: `BT /F1 12 Tf 20 100 Td (${words}) Tj ET`,
  resources: `<< /Font << /F1 ${font} 0 R >> >>`,
});
const scannedPage = (image: number, stamp?: { words: string; font: number; y?: number }) => ({
  content: `q 200 0 0 200 0 0 cm /Im1 Do Q${stamp ? ` BT /F1 8 Tf 10 ${stamp.y ?? 5} Td (${stamp.words}) Tj ET` : ""}`,
  resources: `<< /XObject << /Im1 ${image} 0 R >>${stamp ? ` /Font << /F1 ${stamp.font} 0 R >>` : ""} >>`,
});
const FONT = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
const IMAGE = `<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 4 >>\nstream\n${"\x80".repeat(4)}\nendstream`;

const contract = () =>
  new File([pdf([typedPage("Contract terms", 7), scannedPage(8)], [FONT, IMAGE])], "contract.pdf", {
    type: "application/pdf",
  });

function serve(body: Record<string, unknown>, status = 200): string[] {
  const requests: string[] = [];
  setAuthFetchHandler((input) => {
    requests.push(input);
    return Response.json(body, { status });
  });
  return requests;
}

test.afterEach(() => {
  setAuthFetchHandler(null);
  recordedToasts.length = 0;
});

test("a scanned page of an attached pdf reaches the model instead of being dropped", async () => {
  const requests = serve({
    filename: "contract.pdf",
    text: "Contract terms\n\nANNEX B: Penalty is 50000 EUR per day.",
    truncated: false,
  });
  assert.equal(
    await extractPdfAttachmentText(contract()),
    "Contract terms\n\nANNEX B: Penalty is 50000 EUR per day.",
  );
  assert.equal(requests.length, 1);
  assert.match(requests[0]!, /\/rag\/extract-text$/);
  assert.deepEqual(recordedToasts, []);
});

test("a scanned page that cannot be read is named in a warning", async () => {
  const warning =
    "Could not read scanned page 2 of contract.pdf. Reading scanned pages needs a vision model loaded in Chat, or Tesseract OCR installed, and covers at most 50 pages.";
  serve({ filename: "contract.pdf", text: "Contract terms", truncated: false, warning });
  assert.equal(await extractPdfAttachmentText(contract()), "Contract terms");
  assert.deepEqual(recordedToasts, [{ kind: "warning", message: warning, description: undefined }]);
});

test("the model is told which scanned pages are missing from the text", async () => {
  serve({ text: "Terms", truncated: false, warning: "Page 2 was not read.", unread_pages: [2] });
  assert.equal(await extractPdfAttachmentText(contract()), "Terms\n\n[Scanned pages that could not be read, so their text is missing here: 2.]");
});

test("a typed pdf is read in the browser without a server round trip", async () => {
  const requests = serve({ text: "unused", truncated: false });
  const typed = new File(
    [pdf([typedPage("page one", 7), typedPage("page two", 7)], [FONT])],
    "typed.pdf",
    { type: "application/pdf" },
  );
  assert.equal(await extractPdfAttachmentText(typed), "## Page 1\n\npage one\n\n## Page 2\n\npage two");
  assert.deepEqual(requests, []);
});

test("each page keeps its own number after a blank one, and a pdf with no text stays empty", async () => {
  serve({ text: "unused", truncated: false });
  const empty = { content: "", resources: "<< >>" };
  const open = (pages: Parameters<typeof pdf>[0]) =>
    new File([pdf(pages, [FONT])], "report.pdf", { type: "application/pdf" });
  assert.equal(
    await extractPdfAttachmentText(open([typedPage("page one", 9), empty, typedPage("page three", 9)])),
    "## Page 1\n\npage one\n\n## Page 3\n\npage three",
  );
  assert.equal(await extractPdfAttachmentText(open([empty, empty])), "");
});

test("the server is asked to number the pages it reads", async () => {
  let asked: unknown;
  setAuthFetchHandler((_input, init) => {
    asked = (init?.body as FormData).get("page_numbers");
    return Response.json({ text: "## Page 1\n\nContract terms", truncated: false });
  });
  assert.equal(await extractPdfAttachmentText(contract()), "## Page 1\n\nContract terms");
  assert.equal(asked, "true");
});

test("a scanned page carrying a page number stamp is still read by the server", async () => {
  const requests = serve({ filename: "stamped.pdf", text: "Contract terms\n\nANNEX B", truncated: false });
  const stamped = new File(
    [pdf([typedPage("Contract terms", 7), scannedPage(8, { words: "Page 2", font: 7, y: 100 })], [FONT, IMAGE])],
    "stamped.pdf",
    { type: "application/pdf" },
  );
  assert.equal(await extractPdfAttachmentText(stamped), "Contract terms\n\nANNEX B");
  assert.equal(requests.length, 1);
});

for (const [edge, y] of [["footer", 5], ["header", 190]] as const) {
  test(`a scanned page with a selectable ${edge} is still read by the server`, async () => {
    const requests = serve({ filename: "invoice.pdf", text: "Invoice total: 4,250.00 EUR", truncated: false });
    const stamp = { words: "ACME Corp Confidential - Page 1 of 1", font: 5, y };
    const invoice = new File([pdf([scannedPage(6, stamp)], [FONT, IMAGE])], "invoice.pdf", {
      type: "application/pdf",
    });
    assert.equal(await extractPdfAttachmentText(invoice), "Invoice total: 4,250.00 EUR");
    assert.equal(requests.length, 1);
  });
}

// Letter page with 1-inch margins: heading inside top 10-20%, scan covering 54%.
function expensePdf(y: number, pageLabel?: number) {
  const stamp = pageLabel ? ` BT /F1 9 Tf 290 ${pageLabel} Td (Page 1) Tj ET` : "";
  const page = {
    content: `q 468 0 0 563.25 72 126 cm /Im1 Do Q BT /F1 18 Tf 72 ${y} Td (August expense receipts) Tj ET${stamp}`,
    resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>",
  };
  return new File([pdf([page], [FONT, IMAGE], "612 792")], "expense.pdf", { type: "application/pdf" });
}

for (const [label, y] of [["heading", 703.5], ["footer", 88.5]] as const) {
  test(`an inset scan with a separate typed ${label} is read by the server`, async () => {
    const text = "## Page 1\n\nAugust expense receipts\nAmount due $223.00";
    const requests = serve({ text, truncated: false });
    assert.equal(await extractPdfAttachmentText(expensePdf(y)), text);
    assert.equal(requests.length, 1);
    assert.deepEqual(recordedToasts, []);
  });
}

for (const [edge, y] of [["footer", 36], ["header", 756]] as const) {
  test(`a page number in the ${edge} does not hide a scan below a typed heading`, async () => {
    const text = "## Page 1\n\nAugust expense receipts\nAmount due $223.00\nPage 1";
    const requests = serve({ text, truncated: false });
    assert.equal(await extractPdfAttachmentText(expensePdf(703.5, y)), text);
    assert.equal(requests.length, 1);
    assert.deepEqual(recordedToasts, []);
  });
}

function headedPicture(size: string, picture: string, headings: number[]) {
  const lines = headings.map((y) => `BT /F1 12 Tf 72 ${y} Td (August expense receipts) Tj ET`).join(" ");
  const page = {
    content: `q ${picture} cm /Im1 Do Q ${lines}`,
    resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>",
  };
  return new File([pdf([page], [FONT, IMAGE], size)], "headed.pdf", { type: "application/pdf" });
}

for (const [name, size, picture, headings, sent] of [
  ["a scan below three heading lines", "612 792", "468 0 0 525 72 126", [703.5, 683, 665], 1],
  ["a picture below a slide title", "960 540", "800 0 0 380 80 40", [460], 0],
  ["a picture below the title of a slide printed on paper", "792 612", "648 0 0 400 72 90", [516], 0],
  ["a picture between a heading and a closing line", "612 792", "468 0 0 525 72 126", [703.5, 100], 0],
  ["a background behind two heading lines", "612 792", "612 0 0 792 0 0", [703.5, 683], 0],
] as const) {
  test(`${name} is read ${sent ? "by the server" : "in the browser"}`, async () => {
    const requests = serve({ text: "Amount due $223.00", truncated: false });
    const text = await extractPdfAttachmentText(headedPicture(size, picture, [...headings]));
    assert.equal(text.includes("223.00"), sent === 1);
    assert.equal(requests.length, sent);
  });
}

test("headings over full-page backgrounds stay local without decoding the pictures", async (t) => {
  const requests = serve({ text: "unused", truncated: false });
  const slide = {
    content: "q 612 0 0 792 0 0 cm /Im1 Do Q BT /F1 18 Tf 72 703.5 Td (August expense receipts) Tj ET",
    resources: "<< /XObject << /Im1 10 0 R >> /Font << /F1 9 0 R >> >>",
  };
  const bytes = pdf([slide, slide, slide], [FONT, IMAGE], "612 792");
  const file = new File([bytes], "deck.pdf", { type: "application/pdf" });
  const reads = t.mock.method(file, "arrayBuffer");
  assert.match(await extractPdfAttachmentText(file), /## Page 3\n\nAugust expense receipts$/);
  assert.equal(reads.mock.callCount(), 1);
  assert.deepEqual(requests, []);
  assert.deepEqual(recordedToasts, []);
});

test("a large transform alone is not a scan under a heading", async () => {
  const requests = serve({ text: "unused", truncated: false });
  const page = {
    content: "q 468 0 0 563.25 72 126 cm Q BT /F1 18 Tf 72 703.5 Td (August expense receipts) Tj ET",
    resources: "<< /Font << /F1 5 0 R >> >>",
  };
  const file = new File([pdf([page], [FONT], "612 792")], "heading.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(file), "## Page 1\n\nAugust expense receipts");
  assert.deepEqual(requests, []);
});

test("a failed scan below a heading keeps the heading and marks the missing text", async () => {
  serve({ detail: "No OCR" }, 422);
  assert.equal(
    await extractPdfAttachmentText(expensePdf(703.5)),
    "## Page 1\n\nAugust expense receipts\n\n[Some scanned pages could not be read, so their text is missing here.]",
  );
});

for (const [name, content] of [
  [
    "a large title with a small subtitle above a scan",
    "q 468 0 0 550 72 125 cm /Im1 Do Q BT /F1 36 Tf 72 700 Td (INVOICE RECEIPTS) Tj ET BT /F1 10 Tf 72 682 Td (August 2026 Office Supplies) Tj ET",
  ],
  [
    "a small caption above a large footer below a scan",
    "q 468 0 0 560 72 126 cm /Im1 Do Q BT /F1 10 Tf 72 110 Td (Receipt scan caption text) Tj ET BT /F1 36 Tf 72 85 Td (EXPENSE REPORT) Tj ET",
  ],
] as const) {
  test(`${name} is read by the server`, async () => {
    const requests = serve({ text: "Amount due $223.00", truncated: false });
    const page = { content, resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>" };
    const file = new File([pdf([page], [FONT, IMAGE], "612 792")], "mixed-heading.pdf", { type: "application/pdf" });
    assert.equal(await extractPdfAttachmentText(file), "Amount due $223.00");
    assert.equal(requests.length, 1);
  });
}

for (const [name, picture, sent] of [
  ["a rotated portrait scan below a typed heading", "563 0 0 468 103 72", 1],
  ["a rotated portrait title over a full-page background", "792 0 0 612 0 0", 0],
] as const) {
  test(`${name} is read ${sent ? "by the server" : "in the browser"}`, async () => {
    const requests = serve({ text: "Amount due $223.00", truncated: false });
    const page = {
      content: `q ${picture} cm /Im1 Do Q BT /F1 18 Tf 0 1 -1 0 88.5 72 Tm (August expense receipts) Tj ET`,
      resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>",
      rotate: 90,
    };
    const file = new File([pdf([page], [FONT, IMAGE], "792 612")], "rotated.pdf", { type: "application/pdf" });
    const text = await extractPdfAttachmentText(file);
    assert.equal(text.includes("223.00"), sent === 1);
    assert.equal(requests.length, sent);
  });
}

test("a landscape scan's footer along the rotated page edge is still read by the server", async () => {
  const requests = serve({ filename: "landscape.pdf", text: "Invoice total", truncated: false });
  const page = {
    content: "q 200 0 0 200 0 0 cm /Im1 Do Q BT /F1 8 Tf 0 1 -1 0 195 30 Tm (ACME Corp Confidential - Page 1 of 1) Tj ET",
    resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>",
    rotate: 90,
  };
  const file = new File([pdf([page], [FONT, IMAGE])], "landscape.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(file), "Invoice total");
  assert.equal(requests.length, 1);
});

test("a typed title over a background image with a footer stays in the browser", async () => {
  const requests = serve({ text: "unused", truncated: false });
  const slide = {
    content: "q 200 0 0 200 0 0 cm /Im1 Do Q BT /F1 24 Tf 20 100 Td (Agenda) Tj ET BT /F1 8 Tf 10 5 Td (Company Confidential 2026) Tj ET",
    resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>",
  };
  const deck = new File([pdf([slide], [FONT, IMAGE])], "deck.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(deck), "## Page 1\n\nAgenda\nCompany Confidential 2026");
  assert.deepEqual(requests, []);
});

test("pictures beside a ruled table are not decoded to read the table", async () => {
  const cell = (x: number, y: number, text: string) => `BT /F1 8 Tf 1 0 0 1 ${x} ${y} Tm (${text}) Tj ET`;
  const rules = [20, 80, 140].map((x) => `${x} 100 m ${x} 145 l S`).concat([100, 115, 130, 145].map((y) => `20 ${y} m 140 ${y} l S`));
  const page = {
    content: [
      "q 50 0 0 50 145 20 cm /Im1 Do Q",
      ...rules,
      "q 50 0 0 50 20 20 cm /Im1 Do Q",
      ...[cell(24, 134, "Region"), cell(84, 134, "Q1"), cell(24, 119, "North"), cell(24, 104, "South"), cell(84, 104, "75")],
    ].join("\n"),
    resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>",
  };
  const file = new File([pdf([page], [FONT, IMAGE])], "report.pdf", { type: "application/pdf" });
  // pdf.js hands each decoded picture over with this.
  const { structuredClone: clone } = globalThis;
  let pictures = 0;
  globalThis.structuredClone = ((value: { data?: unknown[] }, options) => {
    if (Array.isArray(value?.data) && value.data.includes("Image")) pictures++;
    return clone(value, options);
  }) as typeof clone;
  try {
    assert.equal(await extractPdfAttachmentText(file), "## Page 1\n\nRegion\tQ1\nNorth\t\nSouth\t75");
  } finally {
    globalThis.structuredClone = clone;
  }
  assert.equal(pictures, 0);
});

test("each page checked for a scan lets go of its pictures before the next is read", async (t) => {
  const page = (n: number) => ({
    content: `q 50 0 0 50 75 75 cm /Im1 Do Q BT /F1 8 Tf 10 5 Td (${n}) Tj ET`,
    resources: "<< /XObject << /Im1 9 0 R >> /Font << /F1 10 0 R >> >>",
  });
  const bytes = pdf([page(1), page(2), page(3)], [IMAGE, FONT]);
  const { getDocumentProxy } = await import("unpdf");
  const doc = await getDocumentProxy(bytes.slice());
  const proto = Object.getPrototypeOf(await doc.getPage(1));
  await doc.destroy();
  const { getOperatorList, cleanup } = proto;
  const calls: string[] = [];
  t.mock.method(proto, "getOperatorList", function (this: { pageNumber: number }, ...args: unknown[]) {
    calls.push(`list ${this.pageNumber}`);
    return getOperatorList.apply(this, args);
  });
  t.mock.method(proto, "cleanup", function (this: { pageNumber: number }, ...args: unknown[]) {
    calls.push(`free ${this.pageNumber}`);
    return cleanup.apply(this, args);
  });
  const text = await extractPdfAttachmentText(new File([bytes], "photos.pdf", { type: "application/pdf" }));
  assert.equal(text, "## Page 1\n\n1\n\n## Page 2\n\n2\n\n## Page 3\n\n3");
  assert.deepEqual(calls, ["list 1", "free 1", "list 2", "free 2", "list 3", "free 3"]);
});

test("a scan drawn under nested transforms is still read by the server", async () => {
  const requests = serve({ filename: "nested.pdf", text: "Invoice total", truncated: false });
  const nested = {
    content: "q 1 0 0 1 50 50 cm q 150 0 0 150 0 0 cm /Im1 Do Q Q BT /F1 8 Tf 10 5 Td (ACME Corp Confidential - Page 1 of 1) Tj ET",
    resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>",
  };
  const file = new File([pdf([nested], [FONT, IMAGE])], "nested.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(file), "Invoice total");
  assert.equal(requests.length, 1);
});

test("a scan placed through a form's matrix is still read by the server", async () => {
  const requests = serve({ filename: "form.pdf", text: "Invoice total", truncated: false });
  const page = {
    content: "/Fm1 Do BT /F1 8 Tf 10 5 Td (ACME Corp Confidential - Page 1 of 1) Tj ET",
    resources: "<< /XObject << /Fm1 7 0 R >> /Font << /F1 5 0 R >> >>",
  };
  const form = "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Matrix [200 0 0 200 0 0] /Resources << /XObject << /Im1 6 0 R >> >> /Length 7 >>\nstream\n/Im1 Do\nendstream";
  const file = new File([pdf([page], [FONT, IMAGE, form])], "form.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(file), "Invoice total");
  assert.equal(requests.length, 1);
});

test("a page that is only a small image is still read by the server", async () => {
  const requests = serve({ filename: "receipt.pdf", text: "Receipt", truncated: false });
  const receipt = { content: "q 80 0 0 80 60 60 cm /Im1 Do Q", resources: "<< /XObject << /Im1 5 0 R >> >>" };
  const file = new File([pdf([receipt], [IMAGE])], "receipt.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(file), "Receipt");
  assert.equal(requests.length, 1);
});

// The leading q/Q scales nothing on the page; it is there so an ignored restore would enlarge the logo.
for (const [what, image] of [
  ["a logo", "q 10 0 0 10 0 0 cm Q q 20 0 0 20 5 5 cm"],
  ["an image hanging off the page", "q 400 0 0 400 190 190 cm"],
] as const) {
  test(`${what} on a typed cover does not send the deck to the server`, async () => {
    const requests = serve({ text: "unused", truncated: false });
    const cover = {
      content: `${image} /Im1 Do Q BT /F1 8 Tf 10 190 Td (Northwind Quarterly Review) Tj ET`,
      resources: "<< /XObject << /Im1 6 0 R >> /Font << /F1 5 0 R >> >>",
    };
    const deck = new File([pdf([cover], [FONT, IMAGE])], "deck.pdf", { type: "application/pdf" });
    assert.equal(await extractPdfAttachmentText(deck), "## Page 1\n\nNorthwind Quarterly Review");
    assert.deepEqual(requests, []);
  });
}

test("a scan stored as a stamp annotation is still read by the server", async () => {
  const requests = serve({ filename: "stamp.pdf", text: "Invoice total", truncated: false });
  const page = {
    content: "BT /F1 8 Tf 10 5 Td (ACME Corp Confidential - Page 1 of 1) Tj ET",
    resources: "<< /Font << /F1 5 0 R >> >>",
    annots: "[7 0 R]",
  };
  const stamp = "<< /Type /Annot /Subtype /Stamp /Rect [0 0 200 200] /AP << /N 8 0 R >> >>";
  const look = "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /Im1 6 0 R >> >> /Length 7 >>\nstream\n/Im1 Do\nendstream";
  const file = new File([pdf([page], [FONT, IMAGE, stamp, look])], "stamp.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(file), "Invoice total");
  assert.equal(requests.length, 1);
});

test("an image stamp annotation on a typed cover does not send the deck to the server", async () => {
  const requests = serve({ text: "unused", truncated: false });
  const cover = {
    content: "BT /F1 8 Tf 10 190 Td (Northwind Quarterly Review) Tj ET",
    resources: "<< /Font << /F1 5 0 R >> >>",
    annots: "[7 0 R]",
  };
  const stamp = "<< /Type /Annot /Subtype /Stamp /Rect [180 180 190 190] /AP << /N 8 0 R >> >>";
  const look = "<< /Type /XObject /Subtype /Form /BBox [0 0 200 200] /Resources << /XObject << /Im1 6 0 R >> >> /Length 26 >>\nstream\n200 0 0 200 0 0 cm /Im1 Do\nendstream";
  const deck = new File([pdf([cover], [FONT, IMAGE, stamp, look])], "deck.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(deck), "## Page 1\n\nNorthwind Quarterly Review");
  assert.deepEqual(requests, []);
});

test("a blank page with no image stays in the browser", async () => {
  const requests = serve({ text: "unused", truncated: false });
  const blank = new File(
    [pdf([typedPage("page one", 7), { content: "", resources: "<< >>" }], [FONT])],
    "blank.pdf",
    { type: "application/pdf" },
  );
  assert.equal(await extractPdfAttachmentText(blank), "## Page 1\n\npage one");
  assert.deepEqual(requests, []);
});

test("a pdf the server cannot read keeps the text the browser found", async () => {
  serve({ detail: "contract.pdf could not be read: no OCR" }, 422);
  const reasons: string[] = [];
  assert.equal(
    await extractPdfAttachmentText(contract(), { onUnread: (reason) => reasons.push(reason) }),
    "## Page 1\n\nContract terms\n\n[Some scanned pages could not be read, so their text is missing here.]",
  );
  assert.deepEqual(reasons, ["contract.pdf could not be read: no OCR"]);
});

test("a scan whose footer is set in two pieces is sent to the server without reading every page's drawing", async (t) => {
  const requests = serve({ filename: "scan.pdf", text: "Invoice total: 4,250.00 EUR", truncated: false });
  // Objects 1 and 2 are the catalog and page tree, then 3 pages and their 3 contents.
  const page = (n: number) => ({
    content: `q 200 0 0 200 0 0 cm /Im1 Do Q BT /F1 8 Tf 10 5 Td (Page ${n}) Tj ET BT /F1 8 Tf 120 5 Td (ACME Corp) Tj ET`,
    resources: "<< /XObject << /Im1 10 0 R >> /Font << /F1 9 0 R >> >>",
  });
  const bytes = pdf([page(1), page(2), page(3)], [FONT, IMAGE]);
  const { getDocumentProxy } = await import("unpdf");
  const doc = await getDocumentProxy(bytes.slice());
  const proto = Object.getPrototypeOf(await doc.getPage(1));
  await doc.destroy();
  const listed = t.mock.method(proto, "getOperatorList");
  const scan = new File([bytes], "scan.pdf", { type: "application/pdf" });
  assert.equal(await extractPdfAttachmentText(scan), "Invoice total: 4,250.00 EUR");
  assert.equal(requests.length, 1);
  assert.equal(listed.mock.callCount(), 1);
});
