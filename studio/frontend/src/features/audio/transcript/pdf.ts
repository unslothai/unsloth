// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { strToU8, zlibSync } from "fflate";
import { tokensOf } from "./spoken-words.ts";
import { type TranscriptPage, isRightToLeft } from "./transcript-document.ts";

export const PDF_MIME = "application/pdf";

const WIDTH = 595;
const HEIGHT = 842;
const MARGIN = 64;
const COLUMN = WIDTH - MARGIN * 2;
const IMAGE_SCALE = 2.5;
const INK = 0.07;
const QUIET = 0.4;

interface Line {
  x: number;
  y: number;
  text: string;
  size: number;
  bold: boolean;
  gray: number;
  rtl: boolean;
}
type Measure = (text: string, size: number, bold: boolean) => number;

/** Adobe's widths for the two built-in fonts, characters 32 to 126. */
const widths = (list: string) => list.split(" ").map(Number);
const REGULAR = widths(
  "278 278 355 556 556 889 667 191 333 333 389 584 278 333 278 278 556 556 556 556 556 556 556 556 556 556 278 278 584 584 584 556 1015 667 667 722 722 667 611 778 722 278 500 667 556 833 722 778 667 778 722 667 611 722 667 944 667 667 611 278 278 278 469 556 333 556 556 500 556 556 278 556 556 222 222 500 222 833 556 556 556 556 333 500 278 556 500 722 500 500 500 334 260 334 584",
);
const BOLD = widths(
  "278 333 474 556 556 889 722 238 333 333 389 584 278 333 278 278 556 556 556 556 556 556 556 556 556 556 333 333 584 584 584 611 975 722 722 722 722 667 611 778 722 278 556 722 611 833 722 778 667 778 722 667 611 722 667 944 667 667 611 333 278 333 584 556 333 556 611 556 611 556 333 611 611 278 278 556 278 889 611 611 611 611 389 556 333 611 556 778 556 556 500 389 280 389 584",
);
// WinAnsi 0x80 to 0x9f; a dot has no character.
const HIGH = "€.‚ƒ„…†‡ˆ‰Š‹Œ.Ž..‘’“”•–—˜™š›œ.žŸ";
const HIGH_WIDTH: Record<string, number> = {
  "…": 1000,
  "—": 1000,
  "‰": 1000,
  "™": 1000,
  Œ: 1000,
  œ: 944,
  "‘": 222,
  "’": 222,
  "‚": 222,
  "“": 333,
  "”": 333,
  "„": 333,
  "‹": 333,
  "›": 333,
  "•": 350,
};

function winAnsi(char: string): number | null {
  const code = char.codePointAt(0) ?? 0;
  if ((code >= 32 && code < 127) || (code >= 160 && code < 256)) return code;
  const high = HIGH.indexOf(char);
  return high < 0 ? null : 0x80 + high;
}

const measureAnsi: Measure = (text, size, bold) => {
  const table = bold ? BOLD : REGULAR;
  let total = 0;
  for (const char of text) {
    const base = char.normalize("NFD").charCodeAt(0);
    total += HIGH_WIDTH[char] ?? table[base - 32] ?? 556;
  }
  return (total / 1000) * size;
};

function wrap(
  text: string,
  width: number,
  size: number,
  bold: boolean,
  measure: Measure,
): string[] {
  const lines: string[] = [];
  let line = "";
  for (const { text: word, space } of tokensOf(text)) {
    const longer = line && space ? `${line} ${word}` : line + word;
    if (measure(longer, size, bold) <= width) {
      line = longer;
      continue;
    }
    if (line) lines.push(line);
    line = "";
    for (const char of word) {
      if (line && measure(line + char, size, bold) > width) {
        lines.push(line);
        line = "";
      }
      line += char;
    }
  }
  if (line) lines.push(line);
  return lines;
}

function layout(
  { title, about, blocks }: TranscriptPage,
  measure: Measure,
): Line[][] {
  const pages: Line[][] = [[]];
  let y = MARGIN;
  const put = (
    text: string,
    size: number,
    leading: number,
    bold: boolean,
    gray: number,
    keep = 0,
  ) => {
    const rtl = isRightToLeft(text);
    for (const line of wrap(text, COLUMN, size, bold, measure)) {
      if (y + leading + keep > HEIGHT - MARGIN) {
        pages.push([]);
        y = MARGIN;
      }
      y += leading;
      pages[pages.length - 1].push({
        x: rtl ? WIDTH - MARGIN - measure(line, size, bold) : MARGIN,
        y,
        text: line,
        size,
        bold,
        gray,
        rtl,
      });
    }
  };
  put(title, 24, 29, true, INK);
  if (about) {
    y += 3;
    put(about, 10, 14, false, QUIET);
  }
  y += 14;
  for (const { name, time, text } of blocks) {
    const label = [name, time].filter(Boolean).join(" · ");
    if (label)
      put(label, name ? 11 : 9, 15, name !== null, name ? INK : QUIET, 34);
    put(text, 11.5, 17, false, INK);
    y += 9;
  }
  return pages;
}

const hex = (bytes: Iterable<number>) =>
  [...bytes].map((byte) => byte.toString(16).padStart(2, "0")).join("");
const titleHex = (title: string) =>
  `feff${[...Array(title.length).keys()].map((i) => title.charCodeAt(i).toString(16).padStart(4, "0")).join("")}`;

type Body = string | { head: string; data: Uint8Array };

function file(
  objects: readonly Body[],
  title: string,
): Uint8Array<ArrayBuffer> {
  const parts: Uint8Array[] = [
    strToU8("%PDF-1.4\n%\u00e2\u00e3\u00cf\u00d3\n", true),
  ];
  let size = parts[0].length;
  const add = (part: Uint8Array) => {
    parts.push(part);
    size += part.length;
  };
  const starts = objects.map((body, index) => {
    const start = size;
    add(strToU8(`${index + 1} 0 obj\n`, true));
    if (typeof body === "string") add(strToU8(body, true));
    else {
      add(
        strToU8(`<<${body.head}/Length ${body.data.length}>>\nstream\n`, true),
      );
      add(body.data);
      add(strToU8("\nendstream", true));
    }
    add(strToU8("\nendobj\n", true));
    return start;
  });
  const at = size;
  const rows = starts
    .map((start) => `${String(start).padStart(10, "0")} 00000 n \n`)
    .join("");
  add(
    strToU8(
      `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${rows}trailer\n<</Size ${objects.length + 1}/Root 1 0 R/Info<</Title<${titleHex(title)}>>>>>\nstartxref\n${at}\n%%EOF\n`,
      true,
    ),
  );
  const out = new Uint8Array(size);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

function book(
  pages: readonly {
    content: string;
    image?: { data: Uint8Array; width: number; height: number };
  }[],
  title: string,
): Uint8Array<ArrayBuffer> {
  const objects: Body[] = [
    "<</Type/Catalog/Pages 2 0 R>>",
    "",
    "<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>",
    "<</Type/Font/Subtype/Type1/BaseFont/Helvetica-Bold/Encoding/WinAnsiEncoding>>",
  ];
  const kids = pages.map(({ content, image }) => {
    objects.push({
      head: "/Filter/FlateDecode",
      data: zlibSync(strToU8(content, true)),
    });
    const text = objects.length;
    if (image)
      objects.push({
        head: `/Type/XObject/Subtype/Image/Width ${image.width}/Height ${image.height}/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode`,
        data: image.data,
      });
    objects.push(
      `<</Type/Page/Parent 2 0 R/MediaBox[0 0 ${WIDTH} ${HEIGHT}]/Contents ${text} 0 R/Resources<</Font<</F1 3 0 R/F2 4 0 R>>${image ? `/XObject<</I ${text + 1} 0 R>>` : ""}>>>>`,
    );
    return `${objects.length} 0 R`;
  });
  objects[1] = `<</Type/Pages/Kids[${kids.join(" ")}]/Count ${kids.length}>>`;
  return file(objects, title);
}

const plain = (text: string) =>
  text.normalize("NFC").replace(/[\u200b-\u200f\ufeff\u00ad]/g, "");

const everyText = ({ title, about, blocks }: TranscriptPage) =>
  [
    title,
    about,
    ...blocks.flatMap(({ name, text }) => [name ?? "", text]),
  ].join(" ");

export const writesAsText = (page: TranscriptPage) =>
  [...plain(everyText(page)).replace(/\s/g, "")].every(
    (char) => winAnsi(char) !== null,
  );

export function textPdf(page: TranscriptPage): Uint8Array<ArrayBuffer> {
  const clean: TranscriptPage = {
    title: plain(page.title),
    about: plain(page.about),
    blocks: page.blocks.map((block) => ({
      ...block,
      name: block.name && plain(block.name),
      text: plain(block.text),
    })),
  };
  return book(
    layout(clean, measureAnsi).map((lines) => ({
      content: lines
        .map(({ x, y, text, size, bold, gray }) => {
          const bytes = [...text].map((char) => winAnsi(char) ?? 32);
          return `BT /${bold ? "F2" : "F1"} ${size} Tf ${gray} g ${x.toFixed(2)} ${(HEIGHT - y).toFixed(2)} Td <${hex(bytes)}> Tj ET`;
        })
        .join("\n"),
    })),
    page.title,
  );
}

/** The built-in PDF fonts only write Latin, so other scripts are drawn with the computer's own. */
async function picturePdf(
  page: TranscriptPage,
): Promise<Uint8Array<ArrayBuffer>> {
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(WIDTH * IMAGE_SCALE);
  canvas.height = Math.round(HEIGHT * IMAGE_SCALE);
  const pen = canvas.getContext("2d");
  if (!pen)
    throw new Error(
      "This browser cannot draw the PDF. Save it as Word instead.",
    );
  const font = (size: number, bold: boolean) =>
    `${bold ? 600 : 400} ${size}px system-ui, sans-serif`;
  const measure: Measure = (text, size, bold) => {
    pen.font = font(size, bold);
    return pen.measureText(text).width;
  };
  const pages: Parameters<typeof book>[0][number][] = [];
  for (const lines of layout(page, measure)) {
    pen.setTransform(IMAGE_SCALE, 0, 0, IMAGE_SCALE, 0, 0);
    pen.fillStyle = "#fff";
    pen.fillRect(0, 0, WIDTH, HEIGHT);
    for (const { x, y, text, size, bold, gray, rtl } of lines) {
      pen.font = font(size, bold);
      pen.direction = rtl ? "rtl" : "ltr";
      pen.textAlign = "left";
      const shade = Math.round(gray * 255);
      pen.fillStyle = `rgb(${shade} ${shade} ${shade})`;
      pen.fillText(text, x, y);
    }
    const blob = await new Promise<Blob | null>((done) =>
      canvas.toBlob(done, "image/jpeg", 0.9),
    );
    if (!blob)
      throw new Error("Could not draw the PDF. Save it as Word instead.");
    pages.push({
      content: `q ${WIDTH} 0 0 ${HEIGHT} 0 0 cm /I Do Q`,
      image: {
        data: new Uint8Array(await blob.arrayBuffer()),
        width: canvas.width,
        height: canvas.height,
      },
    });
  }
  return book(pages, page.title);
}

export const toPdf = async (page: TranscriptPage) =>
  writesAsText(page) ? textPdf(page) : picturePdf(page);
