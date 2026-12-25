// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const DOCX_NOTE_BREAKS = new Set(["p", "tab", "br", "cr"]);
export const DOCX_NOTE_SKIP = new Set(["del", "moveFrom", "rt", "Fallback"]);

export function childElements(node: Node, ns: string, name: string): Element[] {
  return Array.from(node.childNodes).filter(
    (child): child is Element =>
      child.nodeType === 1 &&
      (child as Element).localName === name &&
      (child as Element).namespaceURI === ns,
  );
}

/** An unfilled content control holds Word's prompt, not a value. */
export function isDocxPlaceholder(element: Element, ns: string): boolean {
  const flag = childElements(element, ns, "sdtPr").flatMap((pr) =>
    childElements(pr, ns, "showingPlcHdr"),
  )[0];
  return (
    flag !== undefined &&
    !["0", "false", "off"].includes(flag.getAttributeNS(ns, "val") ?? "")
  );
}

export function docxNoteText(node: Node, ns: string): string {
  let text = "";
  for (const child of Array.from(node.childNodes)) {
    if (child.nodeType !== 1) continue;
    const element = child as Element;
    const name = element.localName;
    if (DOCX_NOTE_SKIP.has(name)) continue;
    if (name === "sdt" && isDocxPlaceholder(element, ns)) continue;
    if (name === "t" && element.namespaceURI === ns) {
      text += element.textContent ?? "";
    } else if (name === "noBreakHyphen") {
      text += "-";
    } else {
      text +=
        (DOCX_NOTE_BREAKS.has(name) ? " " : "") + docxNoteText(element, ns);
    }
  }
  return text;
}

export const OMML_NAMESPACES = new Set([
  "http://schemas.openxmlformats.org/officeDocument/2006/math",
  "http://purl.oclc.org/ooxml/officeDocument/math",
]);
const OMML_ROWS: Record<string, [string, string]> = {
  oMathPara: ["oMath", "\n"],
  eqArr: ["e", "\n"],
  m: ["mr", " \\\\ "],
  mr: ["e", " & "],
};

/** Linear LaTeX-style text for an equation; mirrors the backend's _docx_math_text. */
export function docxMathText(element: Element, w: string): string {
  const name = element.localName;
  const ns = element.namespaceURI ?? "";
  if (DOCX_NOTE_SKIP.has(name) || (name === "sdt" && isDocxPlaceholder(element, w))) return "";
  if (ns === w && name === "r") return docxNoteText(element, w);
  if (OMML_NAMESPACES.has(ns) && name === "t") return element.textContent ?? "";
  const children = (key: string) => childElements(element, ns, key);
  const join = (nodes: Element[], sep = "") => nodes.map((node) => docxMathText(node, w)).join(sep);
  const arg = (key: string) =>
    ["0", "false", "off"].includes(prop(`${key}Hide`, "off")) ? join(children(key).slice(0, 1)) : "";
  const prop = (key: string, fallback: string) => {
    const node = children(`${name}Pr`).flatMap((pr) => childElements(pr, ns, key))[0];
    return node ? (node.getAttributeNS(ns, "val") ?? "") : fallback;
  };
  const scripts = (sub: string, sup: string) => (sub ? `_{${sub}}` : "") + (sup ? `^{${sup}}` : "");
  const all = Array.from(element.childNodes).filter((node): node is Element => node.nodeType === 1);
  if (!OMML_NAMESPACES.has(ns)) return join(all);
  switch (name) {
    case "f":
      return prop("type", "bar") === "noBar"
        ? `{${arg("num")} \\atop ${arg("den")}}`
        : `\\frac{${arg("num")}}{${arg("den")}}`;
    case "phant":
      return ["0", "false", "off"].includes(prop("show", "on")) ? "" : join(all);
    case "sSub":
    case "sSup":
    case "sSubSup":
      return arg("e") + scripts(arg("sub"), arg("sup"));
    case "sPre":
      return `{}${scripts(arg("sub"), arg("sup"))}${arg("e")}`;
    case "limLow":
      return arg("e") + scripts(arg("lim"), "");
    case "limUpp":
      return arg("e") + scripts("", arg("lim"));
    case "nary":
      return prop("chr", "∫") + scripts(arg("sub"), arg("sup")) + arg("e");
    case "rad": {
      const deg = arg("deg");
      return deg ? `\\sqrt[${deg}]{${arg("e")}}` : `\\sqrt{${arg("e")}}`;
    }
    case "acc":
      return arg("e") + prop("chr", "̂");
    case "bar":
    case "groupChr": {
      const side = prop("pos", "bot") === "top" ? "over" : "under";
      if (name === "bar") return `\\${side}line{${arg("e")}}`;
      const mark = prop("chr", "⏟");
      if (mark === "⏞" || mark === "⏟") return `\\${side}brace{${arg("e")}}`;
      return `\\${side}set{${mark}}{${arg("e")}}`;
    }
    case "func":
      return `${arg("fName")} ${arg("e")}`;
    case "d":
      return prop("begChr", "(") + join(children("e"), prop("sepChr", "|")) + prop("endChr", ")");
  }
  const row = OMML_ROWS[name];
  return row ? join(children(row[0]), row[1]) : join(all);
}
