// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { strToU8, zipSync } from "fflate";
import { type TranscriptPage, isRightToLeft } from "./transcript-document.ts";

const XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n';
const W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const RELS = "http://schemas.openxmlformats.org/package/2006/relationships";
const OFFICE =
  "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml";

export const DOCX_MIME = `${TYPE}.document`;

const xml = (text: string) =>
  text
    // biome-ignore lint/suspicious/noControlCharactersInRegex: Word refuses a file that holds one.
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\ufffe\uffff]/g, "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");

const run = (text: string, look = "") => {
  const style = look + (isRightToLeft(text) ? "<w:rtl/>" : "");
  return `<w:r>${style && `<w:rPr>${style}</w:rPr>`}<w:t xml:space="preserve">${xml(text)}</w:t></w:r>`;
};
const paragraph = (style: string, text: string, runs = run(text)) =>
  `<w:p><w:pPr><w:pStyle w:val="${style}"/>${isRightToLeft(text) ? "<w:bidi/>" : ""}</w:pPr>${runs}</w:p>`;
const styled = (id: string, name: string, spacing: string, look: string) =>
  `<w:style w:type="paragraph" w:styleId="${id}"><w:name w:val="${name}"/><w:basedOn w:val="Normal"/><w:pPr>${spacing}</w:pPr><w:rPr>${look}</w:rPr></w:style>`;

const STYLES = `${XML}<w:styles xmlns:w="${W}"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="200" w:line="300" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>${styled("Title", "Title", '<w:spacing w:after="60"/>', '<w:b/><w:bCs/><w:sz w:val="44"/><w:szCs w:val="44"/>')}${styled("Subtitle", "Subtitle", '<w:spacing w:after="360"/>', '<w:color w:val="595959"/><w:sz w:val="20"/><w:szCs w:val="20"/>')}${styled("Speaker", "Speaker", '<w:keepNext/><w:spacing w:before="200" w:after="40"/>', "<w:b/><w:bCs/>")}</w:styles>`;

export function toDocx({
  title,
  about,
  blocks,
}: TranscriptPage): Uint8Array<ArrayBuffer> {
  const quiet =
    '<w:color w:val="595959"/><w:sz w:val="18"/><w:szCs w:val="18"/>';
  const body = [
    paragraph("Title", title),
    ...(about ? [paragraph("Subtitle", about)] : []),
    ...blocks.flatMap(({ name, time, text }) => [
      ...(name
        ? [
            paragraph(
              "Speaker",
              text,
              run(name) +
                (time ? run(`   ${time}`, `<w:b w:val="0"/>${quiet}`) : ""),
            ),
          ]
        : []),
      paragraph(
        "Normal",
        text,
        (time && !name ? run(`${time}   `, quiet) : "") + run(text),
      ),
    ]),
  ].join("");
  const files = {
    "[Content_Types].xml": `${XML}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="${TYPE}.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="${TYPE}.styles+xml"/></Types>`,
    "_rels/.rels": `${XML}<Relationships xmlns="${RELS}"><Relationship Id="rId1" Type="${OFFICE}/officeDocument" Target="word/document.xml"/></Relationships>`,
    "word/_rels/document.xml.rels": `${XML}<Relationships xmlns="${RELS}"><Relationship Id="rId1" Type="${OFFICE}/styles" Target="styles.xml"/></Relationships>`,
    "word/styles.xml": STYLES,
    "word/document.xml": `${XML}<w:document xmlns:w="${W}"><w:body>${body}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1300" w:right="1300" w:bottom="1300" w:left="1300" w:header="700" w:footer="700" w:gutter="0"/></w:sectPr></w:body></w:document>`,
  };
  return zipSync(
    Object.fromEntries(
      Object.entries(files).map(([name, text]) => [name, strToU8(text)]),
    ),
  ) as Uint8Array<ArrayBuffer>;
}
