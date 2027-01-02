// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type Unzipped, strFromU8, strToU8, unzipSync, zipSync } from "fflate";

import {
  MAX_TEXT_ATTACHMENT_BYTES,
  TEXT_ATTACHMENT_ACCEPT,
  decodeTextAttachmentBytes,
  isBinaryOfficeTemplate,
  isTextAttachmentName,
} from "./text-attachment-accept";
import { readableText } from "./readable-text";

import { SUPERSCRIPT_BASE_CHARS, isNoteReference, raiseSuperscript } from "./superscript";
import {
  MAX_OPEN_DOCUMENT_ARCHIVE_BYTES,
  MAX_OPEN_DOCUMENT_XML_BYTES,
  isServerReadAttachmentName,
  isToolOnlyAttachmentName,
} from "./open-document-accept";
import { childElements, docxNoteText } from "../../lib/office-math";
import { listNumber } from "../../lib/list-number";
import { normalizeExtractedText } from "./extracted-text";
import { readPdf } from "./read-pdf";

export type AttachmentTextLabel =
  | "PDF"
  | "DOCX"
  | "HTML"
  | "ODS"
  | "ODT"
  | "XLSX"
  | "PPTX"
  | "RTF";

export { TEXT_ATTACHMENT_ACCEPT };

export type AttachmentText = {
  label: AttachmentTextLabel | null;
  text: string;
  truncated: boolean;
};

const AUDIO_ATTACHMENT_RE =
  /\.(wav|mp3|mp2|m4a|ogg|oga|opus|flac|webm|mp4|aac|aiff|aif|aifc|caf|wma|amr|m4b|weba|mka)$/i;
const AUDIO_MIME_RE = /^audio\//i;
const PDF_ATTACHMENT_RE = /\.pdf$/i;
const OFFICE_TEMPLATE_NAME_RE = /\.(?:dot|pot)$/i;
const DOCX_ATTACHMENT_RE = /\.docx$/i;
const HTML_ATTACHMENT_RE = /\.x?html?$/i;
const LABELLED_ATTACHMENT_TEXT_RE = /^\[(PDF|DOCX|HTML|ODS|ODT|XLSX|PPTX|RTF): [^\n]*\]\n/;
const ATTACHMENT_TAG_OPEN_RE = /^<(attachment|pasted_text) name=[^\n]*>\n/;
const MAX_ATTACHMENT_WRAPPER_LENGTH = 4096;
const DOCX_MIME =
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
// Like mammoth's docx-reader.js, resolve parts by relationships, not filenames.
const DOCX_CONTENT_TYPES_PART = "[Content_Types].xml";
const DOCX_PACKAGE_RELATIONSHIPS = "_rels/.rels";
const DOCX_RELATIONSHIP_NAMESPACE =
  "http://schemas.openxmlformats.org/officeDocument/2006/relationships/";
const DOCX_MAIN_DOCUMENT_TYPE = `${DOCX_RELATIONSHIP_NAMESPACE}officeDocument`;
const DOCX_RELATED_PART_NAMES = [
  "comments",
  "endnotes",
  "footnotes",
  "numbering",
  "styles",
];
// mammoth opens each body part's own .rels.
const DOCX_BODY_PART_NAMES = new Set(["comments", "endnotes", "footnotes"]);
const DOCX_MAIN_DOCUMENT_FALLBACK = "word/document.xml";
const DOCX_RELATIONSHIP_TAG_RE =
  /<(?:[^\s/>"'=]+:)?Relationship(?=[\s/>])(?:"[^"]*"|'[^']*'|[^"'>])*>/g;
// Match whole name="value" pairs: Target= inside a value is no attribute; mammoth ignores r:Target.
const XML_ATTRIBUTE_RE = /([^\s/>"'=]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
/** mammoth ignores <Relationship> in comments, CDATA and PIs. */
const XML_NON_ELEMENT_RE =
  /<!--[\s\S]*?-->|<!\[CDATA\[[\s\S]*?\]\]>|<\?[\s\S]*?\?>/g;
const XML_ENTITY_RE = /&(?:#(\d+)|#[xX]([\da-fA-F]+)|([a-zA-Z]+));/g;
const XML_NAMED_ENTITIES: Record<string, string> = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
};
/** jszip fully inflates (zip bombs), so mammoth gets a size-bounded repack. */
const MAX_DOCX_UNPACKED_BYTES = 2 * MAX_OPEN_DOCUMENT_ARCHIVE_BYTES;
const MAX_DOCX_ENTRIES = 100_000;
const AUDIO_EXTENSION_MIMES: Record<string, string> = {
  wav: "audio/wav",
  mp3: "audio/mpeg",
  mp2: "audio/mpeg",
  m4a: "audio/mp4",
  mp4: "audio/mp4",
  ogg: "audio/ogg",
  oga: "audio/ogg",
  opus: "audio/opus",
  flac: "audio/flac",
  aac: "audio/aac",
  aiff: "audio/aiff",
  aif: "audio/aiff",
  aifc: "audio/aiff",
  caf: "audio/x-caf",
  wma: "audio/x-ms-wma",
  amr: "audio/amr",
  m4b: "audio/mp4",
  weba: "audio/webm",
  mka: "audio/x-matroska",
  webm: "audio/webm",
};
// For where DOM globals are missing.
const TEXT_NODE = 3;
const ELEMENT_NODE = 1;
const HTML_BLOCK_TAGS = new Set([
  "address",
  "article",
  "aside",
  "blockquote",
  "dd",
  "div",
  "dl",
  "dt",
  "fieldset",
  "figcaption",
  "figure",
  "footer",
  "form",
  "h1",
  "h2",
  "h3",
  "h4",
  "h5",
  "h6",
  "header",
  "hr",
  "li",
  "main",
  "nav",
  "ol",
  "p",
  "pre",
  "section",
  "table",
  "tbody",
  "td",
  "tfoot",
  "th",
  "thead",
  "tr",
  "ul",
]);
const CODE_ATTACHMENT_LANGUAGES: Record<string, string> = {
  ada: "ada",
  adb: "ada",
  adoc: "asciidoc",
  ads: "ada",
  applescript: "applescript",
  asciidoc: "asciidoc",
  asm: "asm",
  astro: "astro",
  avsc: "json",
  awk: "awk",
  bash: "shellscript",
  bat: "bat",
  bazel: "python",
  bib: "bibtex",
  bicep: "bicep",
  bzl: "python",
  c: "c",
  cabal: "haskell",
  cairo: "cairo",
  cbl: "cobol",
  cc: "cpp",
  cfg: "ini",
  cjs: "javascript",
  cl: "lisp",
  clj: "clojure",
  cljc: "clojure",
  cljs: "clojure",
  cls: "latex",
  cmake: "cmake",
  cmd: "bat",
  cnf: "ini",
  cob: "cobol",
  comp: "glsl",
  conf: "ini",
  containerfile: "docker",
  cpp: "cpp",
  cql: "sql",
  cr: "crystal",
  cs: "csharp",
  csh: "shellscript",
  cshtml: "razor",
  csproj: "xml",
  css: "css",
  cts: "typescript",
  cu: "cuda",
  cuh: "cuda",
  cxx: "cpp",
  d: "d",
  dart: "dart",
  desktop: "ini",
  dhall: "dhall",
  diff: "diff",
  dockerfile: "docker",
  dot: "dot",
  edn: "clojure",
  ejs: "ejs",
  el: "lisp",
  env: "dotenv",
  erb: "erb",
  erl: "erlang",
  ex: "elixir",
  exs: "elixir",
  f: "fortran-free-form",
  f03: "fortran-free-form",
  f90: "fortran-free-form",
  f95: "fortran-free-form",
  feature: "gherkin",
  fish: "fish",
  for: "fortran-free-form",
  frag: "glsl",
  fs: "fsharp",
  fsi: "fsharp",
  fsproj: "xml",
  fsx: "fsharp",
  gd: "gdscript",
  gemspec: "ruby",
  geojson: "json",
  geom: "glsl",
  glsl: "glsl",
  gn: "python",
  gni: "python",
  go: "go",
  gql: "graphql",
  gradle: "groovy",
  graphql: "graphql",
  groovy: "groovy",
  gv: "dot",
  h: "c",
  haml: "haml",
  handlebars: "handlebars",
  har: "json",
  hbs: "handlebars",
  hcl: "hcl",
  hh: "cpp",
  hlsl: "hlsl",
  hpp: "cpp",
  hql: "sql",
  hrl: "erlang",
  hs: "haskell",
  htm: "html",
  html: "html",
  http: "http",
  hx: "haxe",
  hxx: "cpp",
  ini: "ini",
  inl: "cpp",
  ipp: "cpp",
  j2: "jinja",
  jade: "pug",
  java: "java",
  jinja: "jinja",
  jinja2: "jinja",
  jl: "julia",
  js: "javascript",
  json: "json",
  json5: "json5",
  jsonc: "jsonc",
  jsonl: "json",
  jsx: "jsx",
  ksh: "shellscript",
  kt: "kotlin",
  kts: "kotlin",
  latex: "latex",
  less: "less",
  lhs: "haskell",
  liquid: "liquid",
  lisp: "lisp",
  lsp: "lisp",
  lua: "lua",
  mak: "make",
  makefile: "make",
  markdown: "markdown",
  md: "markdown",
  mdx: "mdx",
  mermaid: "mermaid",
  metal: "cpp",
  mjs: "javascript",
  mk: "make",
  ml: "ocaml",
  mli: "ocaml",
  mmd: "mermaid",
  mojo: "mojo",
  move: "move",
  mts: "typescript",
  mustache: "handlebars",
  ndjson: "json",
  nim: "nim",
  nimble: "nim",
  nims: "nim",
  ninja: "ninja",
  nix: "nix",
  njk: "jinja",
  nu: "nushell",
  pas: "pascal",
  php: "php",
  pl: "perl",
  plantuml: "plantuml",
  plist: "xml",
  plsql: "sql",
  pm: "perl",
  podspec: "ruby",
  pp: "pascal",
  prisma: "prisma",
  properties: "ini",
  props: "xml",
  proto: "proto",
  ps1: "powershell",
  psd1: "powershell",
  psm1: "powershell",
  psql: "sql",
  psv: "csv",
  pug: "pug",
  puml: "plantuml",
  pxd: "python",
  py: "python",
  pyi: "python",
  pyx: "python",
  qmd: "markdown",
  qml: "qml",
  r: "r",
  rake: "ruby",
  razor: "razor",
  rb: "ruby",
  reg: "ini",
  rest: "http",
  resx: "xml",
  rkt: "racket",
  rmd: "markdown",
  ron: "rust",
  rs: "rust",
  rst: "rst",
  s: "asm",
  sas: "sas",
  sass: "sass",
  sbt: "scala",
  scala: "scala",
  scm: "scheme",
  scss: "scss",
  service: "ini",
  sh: "shellscript",
  shader: "hlsl",
  sol: "solidity",
  sql: "sql",
  ss: "scheme",
  star: "python",
  starlark: "python",
  sty: "latex",
  styl: "stylus",
  sv: "system-verilog",
  svelte: "svelte",
  svg: "xml",
  svh: "system-verilog",
  swift: "swift",
  targets: "xml",
  tcl: "tcl",
  tcsh: "shellscript",
  tex: "latex",
  tf: "terraform",
  tfstate: "json",
  tfvars: "terraform",
  toml: "toml",
  ts: "typescript",
  tsx: "tsx",
  twig: "twig",
  v: "v",
  vb: "vb",
  vbproj: "xml",
  vbs: "vb",
  vert: "glsl",
  vhd: "vhdl",
  vhdl: "vhdl",
  vue: "vue",
  wgsl: "wgsl",
  xlf: "xml",
  xliff: "xml",
  xml: "xml",
  yaml: "yaml",
  yml: "yaml",
  zig: "zig",
  zsh: "shellscript",
};
const MAX_PREVIEW_TEXT_LENGTH = 200_000;
// A 5-bytes-per-char slice of any UTF-8 exceeds the char cap, so truncation is detected.
const MAX_PREVIEW_TEXT_BYTES = MAX_PREVIEW_TEXT_LENGTH * 5;

/** Own-property only: "constructor" must not resolve. */
function lookUp(
  table: Record<string, string>,
  key: string,
): string | undefined {
  return Object.hasOwn(table, key) ? table[key] : undefined;
}

export function isAudioAttachment(
  name: string | undefined,
  contentType: string | undefined,
): boolean {
  return (
    AUDIO_MIME_RE.test(contentType ?? "") ||
    AUDIO_ATTACHMENT_RE.test(name ?? "")
  );
}

export function attachmentAudioSrc(
  audio: { data: string; format: string },
  contentType: string | undefined,
  name: string | undefined,
): string {
  const extension = name?.toLowerCase().split(".").pop() ?? "";
  const mime = AUDIO_MIME_RE.test(contentType ?? "")
    ? (contentType as string)
    : (lookUp(AUDIO_EXTENSION_MIMES, extension) ??
      (audio.format === "mp3" ? "audio/mpeg" : "audio/wav"));
  return `data:${mime};base64,${audio.data}`;
}

export function isPdfAttachment(
  name: string | undefined,
  contentType: string | undefined,
): boolean {
  return (
    contentType === "application/pdf" || PDF_ATTACHMENT_RE.test(name ?? "")
  );
}

export function isDocxAttachment(
  name: string | undefined,
  contentType: string | undefined,
): boolean {
  return contentType === DOCX_MIME || DOCX_ATTACHMENT_RE.test(name ?? "");
}

export function isHtmlAttachment(
  name: string | undefined,
  contentType: string | undefined,
): boolean {
  return contentType === "text/html" || HTML_ATTACHMENT_RE.test(name ?? "");
}

// CompositeAttachmentAdapter takes the first matching accept; text precedes documents.
export function isTextAttachment(
  name: string,
  contentType: string | undefined,
): boolean {
  const extension = `.${name.split(".").pop()?.toLowerCase() ?? ""}`;
  const mime = contentType?.toLowerCase() ?? "";
  return TEXT_ATTACHMENT_ACCEPT.split(",").some((entry) => {
    const accepted = entry.trim().toLowerCase();
    if (accepted.startsWith(".")) {
      return accepted === extension;
    }
    if (accepted.endsWith("/*")) {
      return mime.startsWith(`${accepted.slice(0, -1)}`);
    }
    return accepted === mime;
  });
}

// Refuses oversized files unread; check in add() too: composer clears before awaiting send().
export function getDocumentAttachmentSizeError(
  file: File,
  label: "PDF" | "XLSX" | "PPTX",
): string | null {
  return file.size > MAX_OPEN_DOCUMENT_ARCHIVE_BYTES
    ? `${label} file is too large: ${file.name}`
    : null;
}

export function assertDocumentAttachmentSize(
  file: File,
  label: "PDF" | "XLSX" | "PPTX",
): void {
  const error = getDocumentAttachmentSizeError(file, label);
  if (error) {
    throw new Error(error);
  }
}

// mammoth's joinPath: an absolute target drops the base path.
function joinDocxPath(basePath: string, target: string): string {
  const joined = target.startsWith("/")
    ? target
    : [basePath, target].filter(Boolean).join("/");
  return joined.startsWith("/") ? joined.slice(1) : joined;
}

// mammoth decodes attribute entities, so targets must be decoded to match.
function decodeXmlEntities(value: string): string {
  return value.replace(XML_ENTITY_RE, (match, decimal, hex, name) => {
    const code = decimal
      ? Number.parseInt(decimal, 10)
      : hex
        ? Number.parseInt(hex, 16)
        : Number.NaN;
    if (Number.isNaN(code)) {
      return lookUp(XML_NAMED_ENTITIES, name) ?? match;
    }
    return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match;
  });
}

// Accepts all attribute forms mammoth resolves, so crafted rels can't hide a target.
function readDocxXmlTargets(
  rels: Uint8Array | undefined,
  basePath: string,
): Map<string, string[]> {
  const targets = new Map<string, string[]>();
  if (!rels) {
    return targets;
  }
  const markup = strFromU8(rels).replace(XML_NON_ELEMENT_RE, "");
  for (const tag of markup.match(DOCX_RELATIONSHIP_TAG_RE) ?? []) {
    let type: string | undefined;
    let target: string | undefined;
    for (const [, name, quoted, apostrophed] of tag.matchAll(
      XML_ATTRIBUTE_RE,
    )) {
      const value = quoted ?? apostrophed ?? "";
      if (name === "Type") {
        type = decodeXmlEntities(value);
      } else if (name === "Target") {
        target = decodeXmlEntities(value);
      }
    }
    if (type && target) {
      const resolved = targets.get(type) ?? [];
      resolved.push(joinDocxPath(basePath, target));
      targets.set(type, resolved);
    }
  }
  return targets;
}

function docxRelationshipsPath(path: string): string {
  const cut = path.lastIndexOf("/");
  const dirname = cut === -1 ? "" : path.slice(0, cut);
  const basename = path.slice(cut + 1);
  return joinDocxPath(dirname, `_rels/${basename}.rels`);
}

type DocxArchive = {
  entries: Unzipped;
  names: Set<string>;
  oversized: Set<string>;
};

/** Oversized XML entries are skipped; assertDocxPartSizes refuses parsed ones. */
const DOCX_IMAGE_PART = /\.(png|jpe?g|gif|bmp|tiff?|emf|wmf|svg|webp)$/i;

function docxPreviewImages(bytes: Uint8Array): { isImage: (name: string) => boolean; used: Set<string> } {
  const names = new Set<string>();
  const read = (name: string) =>
    unzipSync(bytes, {
      filter: (entry) => {
        names.add(entry.name);
        return entry.name === name && entry.originalSize <= MAX_OPEN_DOCUMENT_XML_BYTES;
      },
    })[name];
  const types = read(DOCX_CONTENT_TYPES_PART);
  const defaults = new Map<string, string>();
  const overrides = new Map<string, string>();
  const markup = types ? strFromU8(types).replace(XML_NON_ELEMENT_RE, "") : "";
  for (const [, tag, attributes] of markup.matchAll(/<(?:[\w.-]+:)?(Default|Override)\b([^>]*)>/g)) {
    const values = new Map<string, string>();
    for (const [, key, double, single] of attributes!.matchAll(XML_ATTRIBUTE_RE)) {
      values.set(key!, double ?? single ?? "");
    }
    const type = (values.get("ContentType") ?? "").toLowerCase();
    if (tag === "Default") defaults.set((values.get("Extension") ?? "").toLowerCase(), type);
    else overrides.set((values.get("PartName") ?? "").replace(/^\//, "").toLowerCase(), type);
  }
  const isImage = (name: string) => {
    const dot = name.lastIndexOf(".");
    const type =
      overrides.get(name.toLowerCase()) ?? (dot === -1 ? undefined : defaults.get(name.slice(dot + 1).toLowerCase()));
    return type ? type.startsWith("image/") : DOCX_IMAGE_PART.test(name);
  };
  const targetsOf = (path: string) =>
    readDocxXmlTargets(read(docxRelationshipsPath(path)), path.slice(0, Math.max(0, path.lastIndexOf("/"))));
  const resolve = (targets: string[] | undefined, fallback: string) =>
    targets?.find((path) => names.has(path)) ?? fallback;
  const main = resolve(targetsOf("").get(DOCX_MAIN_DOCUMENT_TYPE), DOCX_MAIN_DOCUMENT_FALLBACK);
  const mainTargets = targetsOf(main);
  const used = new Set([...mainTargets.values()].flat());
  for (const name of DOCX_BODY_PART_NAMES) {
    const path = resolve(mainTargets.get(`${DOCX_RELATIONSHIP_NAMESPACE}${name}`), `word/${name}.xml`);
    for (const target of [...targetsOf(path).values()].flat()) used.add(target);
  }
  return { isImage, used };
}

function unpackDocxEntries(
  filename: string,
  bytes: Uint8Array,
  skipImages: boolean,
): DocxArchive {
  const names = new Set<string>();
  const oversized = new Set<string>();
  let count = 0;
  unzipSync(bytes, {
    filter: () => {
      if (++count > MAX_DOCX_ENTRIES) throw new Error(`DOCX file is too large: ${filename}`);
      return false;
    },
  });
  const images = docxPreviewImages(bytes);
  let unpacked = 0;

  const entries = unzipSync(bytes, {
    filter: (entry) => {
      names.add(entry.name);
      const image = images.isImage(entry.name);
      if (image && (skipImages || !images.used.has(entry.name))) return false;
      if (entry.originalSize > MAX_OPEN_DOCUMENT_XML_BYTES) {
        oversized.add(entry.name);
        if (!image) return false;
      }
      unpacked += entry.originalSize;
      if (unpacked > MAX_DOCX_UNPACKED_BYTES) {
        throw new Error(`DOCX file is too large: ${filename}`);
      }
      return true;
    },
  });

  return { entries, names, oversized };
}

/** Resolve parts as mammoth's findPartPaths does; mammoth takes no entry filter. */
function assertDocxPartSizes(filename: string, archive: DocxArchive): string {
  const { entries, names, oversized } = archive;
  const bound = (path: string) => {
    if (oversized.has(path)) {
      throw new Error(`DOCX XML file is too large: ${filename}:${path}`);
    }
  };
  // findPartPath keeps the first existing target; mammoth opens no others.
  const resolve = (targets: string[] | undefined, fallback: string) =>
    targets?.find((path) => names.has(path)) ?? fallback;

  bound(DOCX_CONTENT_TYPES_PART);
  bound(DOCX_PACKAGE_RELATIONSHIPS);
  const mainDocument = resolve(
    readDocxXmlTargets(entries[DOCX_PACKAGE_RELATIONSHIPS], "").get(
      DOCX_MAIN_DOCUMENT_TYPE,
    ),
    DOCX_MAIN_DOCUMENT_FALLBACK,
  );
  bound(mainDocument);
  const mainDocumentRels = docxRelationshipsPath(mainDocument);
  bound(mainDocumentRels);

  const cut = mainDocument.lastIndexOf("/");
  const documentTargets = readDocxXmlTargets(
    entries[mainDocumentRels],
    cut === -1 ? "" : mainDocument.slice(0, cut),
  );
  for (const name of DOCX_RELATED_PART_NAMES) {
    const path = resolve(
      documentTargets.get(`${DOCX_RELATIONSHIP_NAMESPACE}${name}`),
      `word/${name}.xml`,
    );
    bound(path);
    if (DOCX_BODY_PART_NAMES.has(name)) {
      bound(docxRelationshipsPath(path));
    }
  }
  return mainDocument;
}

const WORDPROCESSINGML_NAMESPACES = new Set([
  "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
  "http://purl.oclc.org/ooxml/wordprocessingml/main",
]);

function wordValue(node: Element | undefined, name: string): string | undefined {
  const ns = node?.namespaceURI ?? "";
  return (node && childElements(node, ns, name)[0]?.getAttributeNS(ns, "val")) || undefined;
}

function writeDocxListNumberParts(parts: Record<string, Uint8Array>): Record<string, Uint8Array> | null {
  try {
    return injectDocxListNumbers(parts);
  } catch {
    return null;
  }
}

function injectDocxListNumbers(parts: Record<string, Uint8Array>): Record<string, Uint8Array> | null {
  const resolve = (targets: string[] | undefined, fallback: string) =>
    targets?.find((path) => Object.hasOwn(parts, path)) ?? fallback;
  const main = resolve(readDocxXmlTargets(parts[DOCX_PACKAGE_RELATIONSHIPS], "").get(DOCX_MAIN_DOCUMENT_TYPE), DOCX_MAIN_DOCUMENT_FALLBACK);
  const targets = readDocxXmlTargets(parts[docxRelationshipsPath(main)], main.slice(0, Math.max(0, main.lastIndexOf("/"))));
  const parse = (path: string) => {
    const bytes = Object.hasOwn(parts, path) ? parts[path] : undefined;
    if (!bytes) return null;
    const doc = new DOMParser().parseFromString(strFromU8(bytes), "application/xml");
    const root = doc.documentElement;
    if (!WORDPROCESSINGML_NAMESPACES.has(root?.namespaceURI ?? "") || doc.getElementsByTagName("parsererror").length) return null;
    return { doc, root, w: root.namespaceURI ?? "" };
  };
  const related = (name: string) => parse(resolve(targets.get(`${DOCX_RELATIONSHIP_NAMESPACE}${name}`), `word/${name}.xml`));
  const numbering = related("numbering");
  const body = numbering && parse(main);
  if (!numbering || !body) return null;

  const byId = (parent: Element, ns: string, name: string, id: string) =>
    new Map(childElements(parent, ns, name).map((node) => [node.getAttributeNS(ns, id) ?? "", node]));
  const n = numbering.w;
  const abstracts = byId(numbering.root, n, "abstractNum", "abstractNumId");
  const nums = byId(numbering.root, n, "num", "numId");
  const styles = related("styles");
  const styleById = styles ? byId(styles.root, styles.w, "style", "styleId") : new Map<string, Element>();
  const defaultStyle = [...styleById].find(
    ([, style]) => style.getAttributeNS(style.namespaceURI ?? "", "type") === "paragraph" &&
      ["1", "true", "on"].includes(style.getAttributeNS(style.namespaceURI ?? "", "default") ?? ""),
  )?.[0];
  const styleNumbering = new Map<string, string | undefined>();
  const styleNum = (id: string | undefined, name: "numId" | "ilvl", depth = 0): string | undefined => {
    if (id === undefined) return undefined;
    const key = `${name}:${id}`;
    if (styleNumbering.has(key)) return styleNumbering.get(key);
    const style = styleById.get(id);
    if (!style || depth > 20) return undefined;
    const pPr = childElements(style, style.namespaceURI ?? "", "pPr")[0];
    const numPr = pPr && childElements(pPr, style.namespaceURI ?? "", "numPr")[0];
    const value = wordValue(numPr, name) ?? styleNum(wordValue(style, "basedOn"), name, depth + 1);
    styleNumbering.set(key, value);
    return value;
  };

  type Level = { lvl?: Element; start: number; format?: string; restart?: string; legal: boolean; text: string };
  const firstByLevel = (nodes: Element[]) => {
    const byLevel = new Map<string, Element>();
    for (const node of nodes) {
      const at = node.getAttributeNS(n, "ilvl") ?? "";
      if (!byLevel.has(at)) byLevel.set(at, node);
    }
    return byLevel;
  };
  const definedLevels = new Map<string, Map<string, Element>>();
  type Instance = { abstractId: string; levels: Level[]; restarts: number[]; byStyle: Map<string, number> };
  const instances = new Map<string, Instance | undefined>();
  // numStyleLink lists take their levels from that style's list.
  const linkedAbstract = (id: string, depth = 0): string => {
    const numId = styleNum(wordValue(abstracts.get(id), "numStyleLink"), "numId");
    if (numId === undefined || depth > 5) return id;
    const target = wordValue(nums.get(numId), "abstractNumId");
    return target === undefined || target === id ? id : linkedAbstract(target, depth + 1);
  };
  const instance = (numId: string): Instance | undefined => {
    if (instances.has(numId)) return instances.get(numId);
    const num = nums.get(numId);
    const abstractId = linkedAbstract(wordValue(num, "abstractNumId") ?? "");
    const abstract = abstracts.get(abstractId);
    let resolved: Instance | undefined;
    if (num && abstract) {
      const overrides = firstByLevel(childElements(num, n, "lvlOverride"));
      const defined = definedLevels.get(abstractId) ?? firstByLevel(childElements(abstract, n, "lvl"));
      definedLevels.set(abstractId, defined);
      const levels = Array.from({ length: 9 }, (_, index): Level => {
        const override = overrides.get(String(index));
        const lvl = (override && childElements(override, n, "lvl")[0]) ?? defined.get(String(index));
        return {
          lvl,
          start: Number(wordValue(override, "startOverride") ?? wordValue(lvl, "start") ?? 0) || 0,
          format: wordValue(lvl, "numFmt"),
          restart: wordValue(lvl, "lvlRestart"),
          // isLgl shows every level's number in Arabic digits.
          legal: !!lvl && childElements(lvl, n, "isLgl").some((node) => !/^(?:0|false|off)$/.test(node.getAttributeNS(n, "val") ?? "")),
          text: wordValue(lvl, "lvlText") ?? "",
        };
      });
      const restarts = Array.from(overrides.entries())
        .filter(([at, node]) => /^[0-8]$/.test(at) && childElements(node, n, "startOverride").length)
        .map(([at]) => Number(at));
      const byStyle = new Map<string, number>();
      levels.forEach(({ lvl }, index) => {
        const style = wordValue(lvl, "pStyle");
        if (style !== undefined && !byStyle.has(style)) byStyle.set(style, index);
      });
      resolved = { abstractId, levels, restarts, byStyle };
    }
    instances.set(numId, resolved);
    return resolved;
  };
  const W15 = "http://schemas.microsoft.com/office/word/2012/wordml";
  const restartsAfterBreak = new Set(
    Array.from(abstracts.entries())
      .filter(([, node]) => /^(?:1|true|on)$/.test(node.getAttributeNS(W15, "restartNumberingAfterBreak") ?? ""))
      .map(([id]) => linkedAbstract(id)),
  );

  const counters = new Map<string, (number | undefined)[]>();
  const restartable = new Set<string>();
  const started = new Set<string>();
  const { doc, w } = body;
  const tag = (local: string) => (body.root.prefix ? `${body.root.prefix}:${local}` : local);
  let found = false;
  let budget = 1 << 20;
  // Mammoth folds a tracked-deleted paragraph into the next, so the number precedes both.
  let folded: Element | undefined;
  const label = (p: Element, pPr: Element | undefined) => {
    const mark = pPr && childElements(pPr, w, "rPr")[0];
    const first = folded?.parentNode === p.parentNode ? folded : undefined;
    folded = mark && childElements(mark, w, "del").length ? (first ?? p) : undefined;
    if (folded || (mark && childElements(mark, w, "moveFrom").length)) return;
    const direct = pPr && childElements(pPr, w, "numPr")[0];
    const styleId = wordValue(pPr, "pStyle") ?? defaultStyle;
    const numId = wordValue(direct, "numId") ?? styleNum(styleId, "numId");
    const list = numId === undefined ? undefined : instance(numId);
    if (!list) return;
    const { abstractId, levels, restarts, byStyle } = list;
    // A heading style's numPr may omit ilvl; the style's linked level supplies it.
    let linked: number | undefined;
    for (let style = styleId, depth = 0; style !== undefined && linked === undefined && depth <= 20; depth++) {
      linked = byStyle.get(style);
      style = wordValue(styleById.get(style), "basedOn");
    }
    const ilvl = Math.min(8, Math.max(0, Math.trunc(Number(wordValue(direct, "ilvl") ?? styleNum(styleId, "ilvl") ?? linked ?? 0) || 0)));
    const { lvl, format, legal, text } = levels[ilvl];
    if (!lvl) return;
    // Lists of one abstract share counters; a startOverride restarts once.
    const counts = counters.get(abstractId) ?? [];
    counters.set(abstractId, counts);
    if (restartsAfterBreak.has(abstractId)) restartable.add(abstractId);
    if (!started.has(numId!)) {
      started.add(numId!);
      for (const at of restarts) if (at < counts.length) counts.length = at;
    }
    for (let i = 0; i < ilvl; i++) counts[i] ??= levels[i].start;
    const current = counts[ilvl];
    counts[ilvl] = current === undefined ? levels[ilvl].start : current + 1;
    // Deeper levels restart after a shallower one unless lvlRestart (1-based, 0 = never) says otherwise.
    for (let i = ilvl + 1; i < counts.length; i++) {
      const restart = levels[i].restart;
      if (restart === undefined || ilvl < Number(restart)) counts[i] = undefined;
    }
    if (format === "bullet" || text.length > 256) return;
    let value = "";
    for (const [index, piece] of text.split(/%([1-9])/).entries()) {
      if (index % 2 === 0) value += piece;
      else {
        const { start, format } = levels[Number(piece) - 1];
        value += listNumber(counts[Number(piece) - 1] ?? start, legal && format !== "none" && !format?.startsWith("decimal") ? "decimal" : format);
      }
      if (value.length > 256) return;
    }
    found = true;
    if (!value.trim()) return;
    budget -= value.length;
    if (budget < 0) return;
    const run = doc.createElementNS(w, tag("r"));
    const t = doc.createElementNS(w, tag("t"));
    t.setAttributeNS("http://www.w3.org/XML/1998/namespace", "xml:space", "preserve");
    t.appendChild(doc.createTextNode(`${value} `));
    run.appendChild(t);
    const at = first ?? p;
    const properties = childElements(at, w, "pPr")[0];
    at.insertBefore(run, properties ? properties.nextSibling : at.firstChild);
  };
  // mammoth reads only mc:Fallback, so mc:Choice paragraphs must not count.
  const MC = "http://schemas.openxmlformats.org/markup-compatibility/2006";
  const paragraphs: Element[] = [];
  const stack: Element[] = [doc.documentElement];
  while (stack.length) {
    const node = stack.pop()!;
    if (node.localName === "Choice" && node.namespaceURI === MC) continue;
    if (node.localName === "p" && node.namespaceURI === w) paragraphs.push(node);
    const kids = Array.from(node.childNodes).filter((child): child is Element => child.nodeType === ELEMENT_NODE);
    for (let i = kids.length - 1; i >= 0; i--) stack.push(kids[i]);
  }
  for (const p of paragraphs) {
    const pPr = childElements(p, w, "pPr")[0];
    label(p, pPr);
    if (budget < 0) return null;
    // w15:restartNumberingAfterBreak
    if (pPr && restartable.size && childElements(pPr, w, "sectPr").length) {
      for (const id of restartable) counters.delete(id);
      restartable.clear();
    }
  }
  if (!found) return null;
  return { [main]: strToU8(new XMLSerializer().serializeToString(doc)) };
}

const XML_TOKEN_RE =
  /<!--[\s\S]*?-->|<!\[CDATA\[[\s\S]*?\]\]>|<[?!][\s\S]*?>|<(\/?)([^\s/>]+)(?:\s+[^\s=/>]+\s*=\s*(?:"[^"]*"|'[^']*'))*\s*(\/?)>/g;
const PARAGRAPH_RE = /<(?:[\w.-]+:)?p[\s/>]/;

function cutDocxParagraphs(xml: string, max: number): string | null {
  const open: string[] = [];
  let count = 0;
  XML_TOKEN_RE.lastIndex = 0;
  for (let match = XML_TOKEN_RE.exec(xml); match; match = XML_TOKEN_RE.exec(xml)) {
    const [, closing, name, empty] = match;
    if (!name) continue;
    if (!closing && !empty) {
      open.push(name);
      continue;
    }
    if (closing) open.pop();
    if (/(?:^|:)p$/.test(name) && ++count === max) {
      const end = XML_TOKEN_RE.lastIndex;
      if (!PARAGRAPH_RE.test(xml.slice(end))) return null;
      return `${xml.slice(0, end)}${open.reverse().map((tag) => `</${tag}>`).join("")}`;
    }
  }
  return null;
}

export function repackDocxPreviewArchive(
  filename: string,
  bytes: Uint8Array,
  maxParagraphs: number,
  { keptImagesOnly = false } = {},
): { archive: Uint8Array; numbered: boolean; truncated: boolean; header: string; footer: string } {
  const archive = unpackDocxEntries(filename, bytes, keptImagesOnly);
  const mainDocument = assertDocxPartSizes(filename, archive);
  const main = archive.entries[mainDocument];
  const cut = main ? cutDocxParagraphs(strFromU8(main), maxParagraphs) : null;
  if (cut !== null) archive.entries[mainDocument] = strToU8(cut);
  if (keptImagesOnly && main) {
    addKeptDocxImages(bytes, archive, mainDocument, cut ?? strFromU8(main));
  }
  const numbers = writeDocxListNumberParts(archive.entries);
  const margin = (kind: "header" | "footer") => (keptImagesOnly || !main ? "" : docxMarginText(archive, mainDocument, strFromU8(main), kind));
  return {
    archive: zipSync({ ...archive.entries, ...numbers }, { level: 0 }),
    numbered: numbers !== null,
    truncated: cut !== null,
    header: margin("header"),
    footer: margin("footer"),
  };
}

function docxMarginText({ entries }: DocxArchive, mainDocument: string, main: string, kind: "header" | "footer"): string {
  const tags = main.match(new RegExp(`<(?:[\\w.-]+:)?${kind}Reference\\b[^>]*>`, "g")) ?? [];
  const id = /:id="([^"]+)"/.exec(tags.find((tag) => /type="default"/.test(tag)) ?? tags[0] ?? "")?.[1];
  const base = mainDocument.slice(0, Math.max(0, mainDocument.lastIndexOf("/")));
  const path = id && docxRelationships(entries[docxRelationshipsPath(mainDocument)], base).find((rel) => rel.id === id)?.path;
  const xml = path ? entries[path] : undefined;
  if (!xml) return "";
  const root = new DOMParser().parseFromString(strFromU8(xml), "application/xml").documentElement;
  const ns = root?.namespaceURI ?? "";
  if (!WORDPROCESSINGML_NAMESPACES.has(ns)) return "";
  return Array.from(root.getElementsByTagNameNS(ns, "p"), (paragraph) => docxNoteText(paragraph, ns).trim()).filter(Boolean).join("\n");
}

const XML_ELEMENT_TAG_RE = /<[^\s/>!?](?:"[^"]*"|'[^']*'|[^"'>])*>/g;
const DOCX_RELATIONSHIP_ID_ATTRIBUTE_RE = /^[\w.-]+:(?:embed|link|id)$/;
const DOCX_IMAGE_RELATIONSHIP_TYPE_RE = /\/image$/;

type DocxRelationship = { id: string; type: string; path: string };

function docxRelationships(rels: Uint8Array | undefined, base: string): DocxRelationship[] {
  if (!rels) return [];
  const list: DocxRelationship[] = [];
  const markup = strFromU8(rels).replace(XML_NON_ELEMENT_RE, "");
  for (const tag of markup.match(DOCX_RELATIONSHIP_TAG_RE) ?? []) {
    let id = "";
    let target = "";
    let type = "";
    for (const [, name, double, single] of tag.matchAll(XML_ATTRIBUTE_RE)) {
      const value = decodeXmlEntities(double ?? single ?? "");
      if (name === "Id") id = value;
      else if (name === "Target") target = value;
      else if (name === "Type") type = value;
    }
    if (id && target) list.push({ id, type, path: joinDocxPath(base, target) });
  }
  return list;
}

function* docxElementTags(xml: string): Generator<{ local: string; attributes: Map<string, string> }> {
  for (const tag of xml.replace(XML_NON_ELEMENT_RE, "").match(XML_ELEMENT_TAG_RE) ?? []) {
    const name = /^<([^\s/>]+)/.exec(tag)![1]!;
    const attributes = new Map<string, string>();
    for (const [, key, double, single] of tag.matchAll(XML_ATTRIBUTE_RE)) {
      attributes.set(key!, decodeXmlEntities(double ?? single ?? ""));
    }
    yield { local: name.slice(name.indexOf(":") + 1), attributes };
  }
}

function relationshipIdsIn(xml: string): Set<string> {
  const ids = new Set<string>();
  for (const { attributes } of docxElementTags(xml)) {
    for (const [name, value] of attributes) if (DOCX_RELATIONSHIP_ID_ATTRIBUTE_RE.test(name)) ids.add(value);
  }
  return ids;
}

const DOCX_NOTE_REFERENCES: Record<string, string> = {
  footnoteReference: "footnote",
  endnoteReference: "endnote",
  commentReference: "comment",
};

function addKeptDocxImages(bytes: Uint8Array, archive: DocxArchive, mainDocument: string, body: string): void {
  const dirname = (path: string) => path.slice(0, Math.max(0, path.lastIndexOf("/")));
  const wanted = new Set<string>();
  const addImages = (relationships: DocxRelationship[], ids: Set<string>) => {
    for (const rel of relationships) {
      // Images only: an oversized altChunk or OLE part must stay out.
      if (ids.has(rel.id) && DOCX_IMAGE_RELATIONSHIP_TYPE_RE.test(rel.type)) wanted.add(rel.path);
    }
  };
  const mainRels = docxRelationships(archive.entries[docxRelationshipsPath(mainDocument)], dirname(mainDocument));
  addImages(mainRels, relationshipIdsIn(body));
  const notes = new Map<string, Set<string>>();
  for (const { local, attributes } of docxElementTags(body)) {
    const note = DOCX_NOTE_REFERENCES[local];
    const id = [...attributes].find(([name]) => name === "id" || name.endsWith(":id"))?.[1];
    if (note && id !== undefined) notes.set(note, (notes.get(note) ?? new Set()).add(id));
  }
  for (const [note, noteIds] of notes) {
    const part = mainRels.find((rel) => rel.type.endsWith(`/${note}s`))?.path;
    const xml = part ? archive.entries[part] : undefined;
    if (!part || !xml) continue;
    const element = new RegExp(`<([\\w.-]+:)?${note}(?=[\\s/>])(?:"[^"]*"|'[^']*'|[^"'>])*>[\\s\\S]*?</\\1?${note}>`, "g");
    const kept = [...strFromU8(xml).replace(XML_NON_ELEMENT_RE, "").matchAll(element)]
      .map(([whole]) => whole)
      .filter((whole) => {
        const open = docxElementTags(whole).next().value;
        const id = open && [...open.attributes].find(([name]) => name === "id" || name.endsWith(":id"))?.[1];
        return id !== undefined && noteIds.has(id);
      });
    addImages(docxRelationships(archive.entries[docxRelationshipsPath(part)], dirname(part)), relationshipIdsIn(kept.join("")));
  }
  if (wanted.size === 0) return;
  let unpacked = Object.values(archive.entries).reduce((total, entry) => total + entry.length, 0);
  const images = unzipSync(bytes, {
    filter: (entry) => {
      if (!wanted.has(entry.name) || archive.entries[entry.name]) return false;
      if (unpacked + entry.originalSize > MAX_DOCX_UNPACKED_BYTES) return false;
      unpacked += entry.originalSize;
      return true;
    },
  });
  Object.assign(archive.entries, images);
}

export function getPdfAttachmentTextError(
  fileName: string,
  text: string,
  pythonToolOpensFile: boolean,
): string | null {
  return text || pythonToolOpensFile
    ? null
    : `PDF has no readable text: ${fileName}. Scanned pages can't be read.`;
}

const UNREAD_SCANS_NOTE = "[Some scanned pages could not be read, so their text is missing here.]";

export async function extractPdfAttachmentText(
  file: File,
  { password, onUnread, signal }: { password?: string; onUnread?: (reason: string) => void; signal?: AbortSignal } = {},
): Promise<string> {
  assertDocumentAttachmentSize(file, "PDF");
  const { text, notes, hasScannedPage } = await readPdf(file, password, signal);
  const withNotes = (body: string) => [body, notes].filter(Boolean).join("\n\n");
  let unreadScans = false;
  if (hasScannedPage) {
    try {
      const { extractServerDocumentText } = await import("./server-document");
      return withNotes(await extractServerDocumentText(file));
    } catch (cause) {
      onUnread?.((cause as Error).message);
      unreadScans = true;
    }
  }
  return withNotes(unreadScans && text ? `${text}\n\n${UNREAD_SCANS_NOTE}` : text);
}

// Cells are uncapped, so cap total UTF-8 bytes.
const MAX_OFFICE_TEXT_BYTES = MAX_TEXT_ATTACHMENT_BYTES;

function utf8Within(text: string, limit: number): { bytes: number; end: number } {
  let bytes = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    const pair = code >= 0xd800 && code < 0xdc00 && i + 1 < text.length;
    const size = code < 0x80 ? 1 : code < 0x800 ? 2 : pair ? 4 : 3;
    if (bytes + size > limit) return { bytes, end: i };
    bytes += size;
    if (pair) i++;
  }
  return { bytes, end: text.length };
}

function textBudget(limit: number) {
  let left = limit;
  let cut = false;
  return {
    take(text: string): string {
      if (cut) return "";
      const { bytes, end } = utf8Within(text, Math.max(0, left - 1));
      if (end < text.length) cut = true;
      left -= bytes + 1;
      return text.slice(0, end);
    },
    get cut() {
      return cut;
    },
  };
}

export async function extractOfficeAttachmentText(
  file: File,
  label: "XLSX" | "PPTX",
  signal?: AbortSignal,
): Promise<string> {
  assertDocumentAttachmentSize(file, label);
  const [{ MAX_SHEET_COLUMNS, MAX_SHEET_ROWS, readPptx, readXlsx, slices }, buffer] = await Promise.all([
    import("@/components/file-viewer/office"),
    file.arrayBuffer(),
  ]);
  const bytes = new Uint8Array(buffer);
  const budget = textBudget(MAX_OFFICE_TEXT_BYTES);
  const parts: string[] = [];
  const slice = slices(signal);
  if (label === "PPTX") {
    const deck = await readPptx(bytes, { images: false, notes: true, keepHidden: true, signal });
    for (const slide of deck.slides) {
      if (budget.cut) break;
      await slice();
      const lines = [budget.take(`Slide ${slide.number}`)];
      for (const box of slide.boxes) {
        for (const p of box.paragraphs ?? []) lines.push(budget.take(p.number ? `${p.number} ${p.text}` : p.text));
        if (box.caption) lines.push(budget.take(box.caption));
        for (const row of box.table ?? []) lines.push(row.map((cell) => budget.take(cell)).join("\t"));
      }
      if (slide.notes) lines.push(budget.take("Notes:"), ...slide.notes.map((text) => budget.take(text)));
      parts.push(lines.join("\n"));
    }
    if (deck.truncated && !budget.cut) {
      parts.push(`[Truncated: only the first ${deck.slides.length} slides are included.]`);
    }
  } else {
    for (const sheet of await readXlsx(bytes, undefined, { keepHidden: true, signal })) {
      if (budget.cut) break;
      const lines = [budget.take(`Sheet: ${sheet.name}`)];
      for (const row of sheet.rows) {
        if (!row || budget.cut) continue;
        await slice();
        const line = Array.from(row, (cell) => budget.take(cell?.plain ?? cell?.text ?? "")).join("\t").trimEnd();
        if (line) lines.push(line);
      }
      if (sheet.truncated) {
        lines.push(
          `[Truncated: only part of the workbook is included, at most ${MAX_SHEET_ROWS} rows and ${MAX_SHEET_COLUMNS} columns per sheet.]`,
        );
      }
      parts.push(lines.join("\n"));
    }
  }
  if (budget.cut) {
    parts.push(`[Truncated: the text stops after ${MAX_OFFICE_TEXT_BYTES.toLocaleString("en-US")} bytes.]`);
  }
  return parts.join("\n\n");
}

// The server reads by extension; a Word file may arrive with only its type.
export async function extractDocxAttachmentText(file: File): Promise<string> {
  const { extractServerDocumentText } = await import("./server-document");
  const named = DOCX_ATTACHMENT_RE.test(file.name) ? file : new File([file], `${file.name}.docx`, { type: file.type });
  return extractServerDocumentText(file, named).catch((cause: Error) => {
    // Picture-only files this small still attach: the python tool opens them.
    if (cause.name === "NoDocumentTextError" && file.size <= MAX_OPEN_DOCUMENT_ARCHIVE_BYTES) return "";
    throw cause;
  });
}

const HTML_PRESCAN_BYTES = 1024;
// An unterminated tag ends the scan, as in browsers.
const HTML_PRESCAN_TAG_RE =
  /<!--[\s\S]*?(?:-->|$)|<([a-z][^\s/>]*)((?:[\s/](?:[^>"']|"[^"]*"|'[^']*')*)?)>|<[!/?][^>]*>|<[a-z!/?][\s\S]*/gi;
const HTML_META_ATTR_RE =
  /([^\s"'/=>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]*)))?/g;
const HTML_META_CONTENT_CHARSET_RE = /charset\s*=\s*["']?\s*([^\s"';]+)/i;

function declaredHtmlEncoding(bytes: Uint8Array): string | null {
  const head = new TextDecoder("windows-1252").decode(
    bytes.subarray(0, HTML_PRESCAN_BYTES),
  );
  for (const [, tag, attributes] of head.matchAll(HTML_PRESCAN_TAG_RE)) {
    if (tag?.toLowerCase() !== "meta") {
      continue;
    }
    const attrs = new Map<string, string>();
    for (const [, name, ...values] of attributes.matchAll(HTML_META_ATTR_RE)) {
      const key = name.toLowerCase();
      if (!attrs.has(key)) {
        attrs.set(key, values.join(""));
      }
    }
    let label = attrs.get("charset");
    if (
      label === undefined &&
      attrs.get("http-equiv")?.toLowerCase() === "content-type"
    ) {
      label = attrs.get("content")?.match(HTML_META_CONTENT_CHARSET_RE)?.[1];
    }
    if (!label) {
      continue;
    }
    let encoding: string;
    try {
      encoding = new TextDecoder(label).encoding;
    } catch {
      continue;
    }
    // WHATWG prescan: a <meta> claiming UTF-16 means UTF-8.
    if (encoding.startsWith("utf-16")) {
      return "utf-8";
    }
    return encoding === "x-user-defined" ? "windows-1252" : encoding;
  }
  return null;
}

export function decodeHtmlAttachmentBytes(
  bytes: Uint8Array,
  truncated = false,
): string {
  const bom =
    bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf
      ? "utf-8"
      : bytes[0] === 0xff && bytes[1] === 0xfe
        ? "utf-16le"
        : bytes[0] === 0xfe && bytes[1] === 0xff
          ? "utf-16be"
          : null;
  if (bom) {
    return new TextDecoder(bom).decode(bytes);
  }
  const declared = declaredHtmlEncoding(bytes);
  // Meta may be stale; short CJK can decode both ways, and ISO-2022-JP is 7-bit.
  if (declared && declared !== "utf-8") {
    const utf8 = strictDecode("utf-8", bytes, truncated);
    if (
      utf8 !== null &&
      utf8.length !== bytes.length &&
      (!MULTIBYTE_HTML_ENCODINGS.has(declared) ||
        strictDecode(declared, bytes, truncated) === null)
    ) {
      return utf8;
    }
  }
  return new TextDecoder(declared ?? "utf-8").decode(bytes);
}

const MULTIBYTE_HTML_ENCODINGS = new Set([
  "big5",
  "euc-jp",
  "euc-kr",
  "gb18030",
  "gbk",
  "iso-2022-jp",
  "shift_jis",
]);

function strictDecode(
  label: string,
  bytes: Uint8Array,
  truncated: boolean,
): string | null {
  try {
    return new TextDecoder(label, { fatal: true }).decode(bytes, {
      stream: truncated,
    });
  } catch {
    return null;
  }
}

const SAVED_INPUT_TYPES = new Set([
  "text",
  "search",
  "tel",
  "url",
  "email",
  "number",
  "date",
  "month",
  "week",
  "time",
  "datetime-local",
]);

function protoGetter<T, R>(
  proto: object | undefined,
  key: string,
): ((this: T) => R) | undefined {
  for (
    let current: object | null = proto ?? null;
    current;
    current = Object.getPrototypeOf(current)
  ) {
    const get = Object.getOwnPropertyDescriptor(current, key)?.get;
    if (get) {
      return get as (this: T) => R;
    }
  }
  return undefined;
}

type DomGetters = {
  nodeCtor: typeof Node;
  htmlElementCtor: typeof HTMLElement;
  parentElement?: (this: Node) => Element | null;
  hidden?: (this: HTMLElement) => boolean | string;
  style?: (this: HTMLElement) => CSSStyleDeclaration;
};

let cachedDomGetters: DomGetters | undefined;

// Prototype getters avoid HTMLFormElement named-control clobbering.
function domGetters(): DomGetters | undefined {
  if (typeof Node !== "function" || typeof HTMLElement !== "function") {
    return undefined;
  }
  if (
    cachedDomGetters?.nodeCtor === Node &&
    cachedDomGetters.htmlElementCtor === HTMLElement
  ) {
    return cachedDomGetters;
  }
  cachedDomGetters = {
    nodeCtor: Node,
    htmlElementCtor: HTMLElement,
    parentElement: protoGetter<Node, Element | null>(
      Node.prototype,
      "parentElement",
    ),
    hidden: protoGetter<HTMLElement, boolean | string>(
      HTMLElement.prototype,
      "hidden",
    ),
    style: protoGetter<HTMLElement, CSSStyleDeclaration>(
      HTMLElement.prototype,
      "style",
    ),
  };
  return cachedDomGetters;
}

function readSavedFields(doc: Document): void {
  const getters = domGetters();
  for (const field of doc.querySelectorAll("input, select")) {
    if (field.tagName.toLowerCase() === "input") {
      const input = field as HTMLInputElement;
      if (
        input.hasAttribute("value") &&
        input.value &&
        SAVED_INPUT_TYPES.has(input.type) &&
        !hiddenInForm(input, getters)
      ) {
        input.replaceWith(` ${input.value} `);
      }
    } else {
      const select = field as HTMLSelectElement;
      if (select.options && !hiddenInForm(select, getters)) {
        for (const option of select.options) {
          if (option.label) {
            option.textContent = ` ${option.selected ? "☒" : "☐"} ${option.label} `;
          }
        }
      }
    }
  }
}

function readNodeVisibility(
  node: Element,
  getters: DomGetters | undefined,
): { hidden: boolean; display?: string; visibility?: string } {
  const html = Boolean(getters && node instanceof getters.htmlElementCtor);
  const hidden = Boolean(
    html && getters?.hidden
      ? getters.hidden.call(node as HTMLElement)
      : (node as HTMLElement).hidden,
  );
  const style =
    html && getters?.style
      ? getters.style.call(node as HTMLElement)
      : (node as HTMLElement).style;
  return { hidden, display: style?.display, visibility: style?.visibility };
}

function hiddenInForm(
  node: Element | null,
  getters = domGetters(),
): boolean {
  let visible = false;
  let current = node;
  while (current) {
    const { hidden, display, visibility } = readNodeVisibility(current, getters);
    if (hidden || display === "none") {
      return true;
    }
    if (visibility === "visible") {
      visible = true;
    } else if (
      !visible &&
      (visibility === "hidden" || visibility === "collapse")
    ) {
      return true;
    }
    current =
      getters?.parentElement && current instanceof getters.nodeCtor
        ? getters.parentElement.call(current)
        : current.parentElement;
  }
  return false;
}

export function extractHtmlAttachmentText(
  html: string,
  { includeFormValues = false } = {},
): string {
  const doc = new DOMParser().parseFromString(html, "text/html");
  for (const el of doc.querySelectorAll("script, style, noscript, template")) {
    el.remove();
  }
  if (includeFormValues) {
    readSavedFields(doc);
  }
  const preformatted: string[] = [];
  return normalizeExtractedText(collectHtmlBlockText(doc.body, preformatted))
    .split("\u0000")
    .map((text, index) => text + (preformatted[index] ?? ""))
    .join("");
}

function collectHtmlBlockText(
  node: Node | null,
  preformatted?: string[],
  rowSpans?: number[],
  before = "",
): string {
  if (!node) {
    return "";
  }
  if (node.nodeType === TEXT_NODE) {
    return node.nodeValue ?? "";
  }
  if (node.nodeType !== ELEMENT_NODE) {
    return "";
  }

  const element = node as Element;
  const tag = element.tagName.toLowerCase();
  if (tag === "br") {
    return "\n";
  }
  if (tag === "input" && /^(checkbox|radio)$/i.test(element.getAttribute("type") ?? "")) {
    return element.hasAttribute("checked") ? " ☒ " : " ☐ ";
  }

  if (tag === "pre" && preformatted) {
    const code = Array.from(element.childNodes)
      .map((child) => collectHtmlBlockText(child))
      .join("")
      .replace(/^(?:[^\S\n]*\n)+/, "")
      .trimEnd();
    if (!code.trim()) {
      return "\n";
    }
    preformatted.push(code);
    return "\n\u0000\n";
  }

  if (tag === "tr" && preformatted) {
    const cells = Array.from(element.childNodes).filter(
      (child): child is Element =>
        child.nodeType === ELEMENT_NODE &&
        ["td", "th"].includes((child as Element).tagName.toLowerCase()),
    );
    const covered = rowSpans ?? [];
    const slots: (Element | null)[] = [];
    const skipCovered = () => {
      while (covered[slots.length] > 0) {
        covered[slots.length]--;
        slots.push(null);
      }
    };
    const span = (value: string | null, max: number) =>
      Math.min(Math.max(Number(value) || 1, 1), max);
    for (const cell of cells) {
      skipCovered();
      const rowspan = cell.getAttribute("rowspan");
      const rows =
        rowspan !== null && /^0+$/.test(rowspan)
          ? Number.POSITIVE_INFINITY
          : span(rowspan, 65534);
      for (let i = 0; i < span(cell.getAttribute("colspan"), 1000); i++) {
        covered[slots.length] = rows - 1;
        slots.push(i ? null : cell);
      }
    }
    for (let i = slots.length; i < covered.length; i++) {
      if (covered[i] > 0) covered[i]--;
    }
    if (slots.length > 1 && !cells.some(containsPre)) {
      const row = slots
        .map((cell) => (cell ? collectHtmlBlockText(cell).replace(/\s+/g, " ").trim() : ""))
        .join("\t");
      if (!row.trim()) {
        return "\n";
      }
      preformatted.push(row);
      return "\n\u0000\n";
    }
  }

  const groupSpans = HTML_ROW_GROUP_TAGS.has(tag) ? [] : rowSpans;
  const isItem = (child: Node) =>
    tag === "ol" && child.nodeType === ELEMENT_NODE && (child as Element).tagName.toLowerCase() === "li";
  const reversed = tag === "ol" && element.getAttribute("reversed") !== null;
  const start = tag === "ol" ? Number.parseInt(element.getAttribute("start") ?? "", 10) : Number.NaN;
  let number = Number.isNaN(start) ? (reversed ? Array.from(element.childNodes).filter(isItem).length : 1) : start;
  const format = tag === "ol" ? lookUp(HTML_LIST_FORMATS, element.getAttribute("type") ?? "") : undefined;
  // a link's text starts fresh, so a footnote <a><sup>1</sup></a> has no base
  let tail = HTML_BLOCK_TAGS.has(tag) ? "\n" : tag === "a" ? "" : before;
  const text = Array.from(element.childNodes)
    .map((child) => {
      const inner = collectHtmlBlockText(child, preformatted, groupSpans, tail);
      if (!isItem(child)) {
        tail = (tail + inner).slice(-SUPERSCRIPT_BASE_CHARS);
        return inner;
      }
      const value = Number.parseInt((child as Element).getAttribute("value") ?? "", 10);
      if (!Number.isNaN(value)) number = value;
      const label = listNumber(number, lookUp(HTML_LIST_FORMATS, (child as Element).getAttribute("type") ?? "") ?? format);
      number += reversed ? -1 : 1;
      tail = "\n";
      return `\n${label}. ${inner.trimStart()}`;
    })
    .join("");
  if (tag === "sup" && !isNoteReference(element.getAttribute("class"), element.getAttribute("role")) && !containsLink(element)) {
    return raiseSuperscript(before, text);
  }
  return HTML_BLOCK_TAGS.has(tag) ? `\n${text}\n` : text;
}

function containsLink(node: Node): boolean {
  return Array.from(node.childNodes).some(
    (child) => child.nodeType === ELEMENT_NODE && ((child as Element).tagName.toLowerCase() === "a" || containsLink(child)),
  );
}

const HTML_ROW_GROUP_TAGS = new Set(["table", "thead", "tbody", "tfoot"]);
const HTML_LIST_FORMATS: Record<string, string> = {
  "1": "decimal",
  a: "lowerAlpha",
  A: "upperAlpha",
  i: "lowerRoman",
  I: "upperRoman",
};

function containsPre(node: Node): boolean {
  return Array.from(node.childNodes).some(
    (child) =>
      child.nodeType === ELEMENT_NODE &&
      ((child as Element).tagName.toLowerCase() === "pre" || containsPre(child)),
  );
}

// Matches what the adapter sends, except HTML previews as raw markup.
export async function readAttachmentText(
  file: File,
  name: string,
  contentType: string | undefined,
  signal?: AbortSignal,
): Promise<AttachmentText> {
  // Before text, which claims a .mht sent as message/rfc822.
  if (
    isServerReadAttachmentName(name) ||
    (OFFICE_TEMPLATE_NAME_RE.test(name) && (await isBinaryOfficeTemplate(file)))
  ) {
    const { extractServerDocumentText } = await import("./server-document");
    return { label: null, text: await extractServerDocumentText(file), truncated: false };
  }
  if (isTextAttachment(name, contentType)) {
    return { label: null, ...(await readBoundedText(file)) };
  }
  if (isPdfAttachment(name, contentType)) {
    return {
      label: "PDF",
      text: await extractPdfAttachmentText(file, { signal }),
      truncated: false,
    };
  }
  if (isDocxAttachment(name, contentType)) {
    return {
      label: "DOCX",
      text: await extractDocxAttachmentText(file),
      truncated: false,
    };
  }
  if (isHtmlAttachment(name, contentType)) {
    return { label: null, ...(await readBoundedHtml(file)) };
  }
  if (isToolOnlyAttachmentName(name)) {
    return {
      label: null,
      text: `${name} has no preview: only the python tool can read it.`,
      truncated: false,
    };
  }
  return { label: null, ...(await readBoundedText(file)) };
}

const DECLARES_ITS_CHARSET_RE = /\.(?:po|pot|eml|mbox|vcf)$/i;

async function readBoundedText(
  file: File,
): Promise<{ text: string; truncated: boolean }> {
  const truncated = file.size > MAX_PREVIEW_TEXT_BYTES;
  const slice = truncated ? file.slice(0, MAX_PREVIEW_TEXT_BYTES) : file;
  // Must not be stricter than the accepting adapter.
  if (!isTextAttachmentName(file.name)) {
    return { text: await slice.text(), truncated };
  }
  const bytes = new Uint8Array(await slice.arrayBuffer());
  // The charset declaration may be past the preview slice.
  const whole =
    truncated && DECLARES_ITS_CHARSET_RE.test(file.name)
      ? new Uint8Array(await file.arrayBuffer())
      : bytes;
  const text = decodeTextAttachmentBytes(bytes, file.name, truncated, whole);
  return { text: truncated ? text : readableText(file.name, text), truncated };
}

async function readBoundedHtml(
  file: File,
): Promise<{ text: string; truncated: boolean }> {
  const truncated = file.size > MAX_PREVIEW_TEXT_BYTES;
  const slice = truncated ? file.slice(0, MAX_PREVIEW_TEXT_BYTES) : file;
  const bytes = new Uint8Array(await slice.arrayBuffer());
  return { text: decodeHtmlAttachmentBytes(bytes, truncated), truncated };
}

// Stored payload is unbounded: copy only the capped body.
export function parseAttachmentText(raw: string): AttachmentText {
  const { label, start, end } = attachmentBodyRange(raw);
  return { label, ...sliceAttachmentBody(raw, start, end) };
}

export function attachmentBodyText(raw: string): string {
  const { start, end } = attachmentBodyRange(raw);
  return raw.slice(start, Math.max(start, end));
}

function attachmentBodyRange(raw: string): {
  label: AttachmentTextLabel | null;
  start: number;
  end: number;
} {
  const head = raw.slice(0, MAX_ATTACHMENT_WRAPPER_LENGTH);

  const labelled = head.match(LABELLED_ATTACHMENT_TEXT_RE);
  if (labelled) {
    return {
      label: labelled[1] as AttachmentTextLabel,
      start: labelled[0].length,
      end: raw.length,
    };
  }

  const tagOpen = head.match(ATTACHMENT_TAG_OPEN_RE);
  const close = tagOpen && `\n</${tagOpen[1]}>`;
  if (close && raw.endsWith(close)) {
    return {
      label: null,
      start: tagOpen[0].length,
      end: raw.length - close.length,
    };
  }

  return { label: null, start: 0, end: raw.length };
}

function sliceAttachmentBody(
  raw: string,
  start: number,
  end: number,
): { text: string; truncated: boolean } {
  const bodyEnd = Math.max(start, end);
  const cappedEnd = Math.min(bodyEnd, start + MAX_PREVIEW_TEXT_LENGTH);
  return {
    text: raw.slice(start, cappedEnd),
    truncated: cappedEnd < bodyEnd,
  };
}

export function truncateAttachmentPreviewText(text: string): {
  text: string;
  truncated: boolean;
} {
  if (text.length <= MAX_PREVIEW_TEXT_LENGTH) {
    return { text, truncated: false };
  }
  return { text: text.slice(0, MAX_PREVIEW_TEXT_LENGTH), truncated: true };
}

/** Only the filename decides; a label (extracted PDF/DOCX) means prose. */
export function attachmentTextLanguage(
  name: string | undefined,
  label: AttachmentTextLabel | null,
): string | null {
  if (label) {
    return null;
  }
  const lower = name?.toLowerCase() ?? "";
  const extension = lower.includes(".") ? lower.split(".").pop() : lower;
  return lookUp(CODE_ATTACHMENT_LANGUAGES, extension ?? "") ?? null;
}

export function countAttachmentTextLines(text: string): number {
  if (!text) {
    return 0;
  }
  return text.split("\n").length;
}
