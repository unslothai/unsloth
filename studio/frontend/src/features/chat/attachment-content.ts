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

import {
  MAX_OPEN_DOCUMENT_ARCHIVE_BYTES,
  MAX_OPEN_DOCUMENT_XML_BYTES,
  readOpenDocumentAttachmentContent,
} from "./open-document";
import { SUPERSCRIPT_BASE_CHARS, isNoteReference, raiseSuperscript } from "./superscript";
import {
  OPEN_DOCUMENT_SPREADSHEET_MIME,
  OPEN_DOCUMENT_TEXT_MIME,
  RTF_MIMES,
  isRtfAttachmentName,
  isServerDocumentAttachmentName,
  isToolOnlyAttachmentName,
} from "./open-document-accept";
import { readRtfAttachmentContent } from "./rtf";
import { pdfDataOptions } from "../../lib/pdf-data";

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
// Tested first so every other file starts its read without waiting on a sniff.
const OFFICE_TEMPLATE_NAME_RE = /\.(?:dot|pot)$/i;
const DOCX_ATTACHMENT_RE = /\.docx$/i;
const HTML_ATTACHMENT_RE = /\.x?html?$/i;
const OPEN_DOCUMENT_ATTACHMENT_RE = /\.(ods|odt)$/i;
const LABELLED_ATTACHMENT_TEXT_RE = /^\[(PDF|DOCX|HTML|ODS|ODT|XLSX|PPTX|RTF): [^\n]*\]\n/;
const ATTACHMENT_TAG_OPEN_RE = /^<(attachment|pasted_text) name=[^\n]*>\n/;
// Both wrappers start on the first line, so only a prefix is matched against.
const MAX_ATTACHMENT_WRAPPER_LENGTH = 4096;
const DOCX_MIME =
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
// mammoth picks parts from the relationships, not filenames, so the bound follows docx-reader.js:
// two package parts plus the five resolved targets, each with its "word/<name>.xml" fallback.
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
// readXmlFileWithBody opens each body part's relationships, so these carry their own .rels.
const DOCX_BODY_PART_NAMES = new Set(["comments", "endnotes", "footnotes"]);
const DOCX_MAIN_DOCUMENT_FALLBACK = "word/document.xml";
// Matches the prefixes mammoth's namespace mapping accepts, skipping ">" inside attributes.
const DOCX_RELATIONSHIP_TAG_RE =
  /<(?:[^\s/>"'=]+:)?Relationship(?=[\s/>])(?:"[^"]*"|'[^']*'|[^"'>])*>/g;
// Whole name="value" pairs, so a value containing Target= is not an attribute; mammoth ignores r:Target.
const XML_ATTRIBUTE_RE = /([^\s/>"'=]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
/** Non-element markup: a `<Relationship>` inside a comment, CDATA section or processing
 *  instruction is text to mammoth's parser, and each ends at its first delimiter. */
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
/** jszip inflates each part fully before anything can reject it (zip bombs), so mammoth gets a
 *  repack of fflate's declared-size output. */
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
// Node.TEXT_NODE and Node.ELEMENT_NODE, spelled out so the extractor runs where the DOM globals do not.
const TEXT_NODE = 3;
const ELEMENT_NODE = 1;
/** The elements that end a line of rendered text; everything else stays inline. */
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
/** The extensions the text and html previews colour, mapped to shiki ids; one missing here previews unstyled. */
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
// Cap so a single huge <pre> does not stall the webview.
const MAX_PREVIEW_TEXT_LENGTH = 200_000;
// 5 bytes per char keeps the slice past the char cap for any UTF-8, so truncation is detected.
const MAX_PREVIEW_TEXT_BYTES = MAX_PREVIEW_TEXT_LENGTH * 5;

/** Own-property lookup, so "constructor" does not resolve to Object.prototype. */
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

// Prefer content type, then extension for empty browser types, then the part format.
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

export function isOpenDocumentAttachment(
  name: string | undefined,
  contentType: string | undefined,
): boolean {
  return (
    contentType === OPEN_DOCUMENT_SPREADSHEET_MIME ||
    contentType === OPEN_DOCUMENT_TEXT_MIME ||
    OPEN_DOCUMENT_ATTACHMENT_RE.test(name ?? "")
  );
}

export function isRtfAttachment(
  name: string | undefined,
  contentType: string | undefined,
): boolean {
  return (
    RTF_MIMES.includes(contentType?.toLowerCase() ?? "") ||
    isRtfAttachmentName(name ?? "")
  );
}

// CompositeAttachmentAdapter takes the first matching accept, and text comes before documents.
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

// Refuse oversized documents before reading (decoded on the main thread), also from add(): the
// composer clears the message before awaiting send().
export function getDocumentAttachmentSizeError(
  file: File,
  label: "PDF" | "DOCX" | "XLSX" | "PPTX",
): string | null {
  return file.size > MAX_OPEN_DOCUMENT_ARCHIVE_BYTES
    ? `${label} file is too large: ${file.name}`
    : null;
}

export function assertDocumentAttachmentSize(
  file: File,
  label: "PDF" | "DOCX" | "XLSX" | "PPTX",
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

// mammoth's parser entity-decodes attributes, so targets match the archive only once decoded.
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

// Scanned, not parsed (no DOMParser under test); accepts every attribute form mammoth resolves so
// a crafted rels file cannot hide a target.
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

// The .rels part that names the XML parts of the part at `path`.
function docxRelationshipsPath(path: string): string {
  const cut = path.lastIndexOf("/");
  const dirname = cut === -1 ? "" : path.slice(0, cut);
  const basename = path.slice(cut + 1);
  return joinDocxPath(dirname, `_rels/${basename}.rels`);
}

type DocxArchive = {
  entries: Unzipped;
  /** All central-directory names, so targets resolve the way findPartPath resolves them. */
  names: Set<string>;
  oversized: Set<string>;
};

/** Entries past the XML ceiling are left out rather than refused (unreferenced parts must still
 *  preview); `assertDocxPartSizes` refuses the ones mammoth parses. */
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
  keepLarge = false,
  skipImages = false,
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
  const images = keepLarge ? docxPreviewImages(bytes) : null;
  let unpacked = 0;

  const entries = unzipSync(bytes, {
    filter: (entry) => {
      names.add(entry.name);
      const image = images?.isImage(entry.name) ?? false;
      if (image && (skipImages || !images!.used.has(entry.name))) return false;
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

/** Refuses the parts mammoth goes on to parse when they exceed the XML ceiling. mammoth takes
 *  no entry filter, so the set is resolved as findPartPaths resolves it, each falling back
 *  to a fixed name when no target resolves. Both sides read the same bytes. */
function assertDocxPartSizes(filename: string, archive: DocxArchive): string {
  const { entries, names, oversized } = archive;
  const bound = (path: string) => {
    if (oversized.has(path)) {
      throw new Error(`DOCX XML file is too large: ${filename}:${path}`);
    }
  };
  // findPartPath keeps the first target that exists, and every target it discards is one mammoth never opens.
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

/** fflate's own output, so a part lying about its size arrives truncated, not inflated. */
export function repackDocxAttachmentArchive(
  filename: string,
  bytes: Uint8Array,
): Uint8Array {
  const archive = unpackDocxEntries(filename, bytes);
  assertDocxPartSizes(filename, archive);
  return zipSync(archive.entries, { level: 0 });
}

type DocxPartSelect = (keep: (name: string, size: number) => boolean) => Record<string, Uint8Array>;

function archiveParts(archive: Uint8Array): DocxPartSelect {
  return (keep) => unzipSync(archive, { filter: (entry) => keep(entry.name, entry.originalSize) });
}

function rezipDocx(archive: Uint8Array, rewritten: Record<string, Uint8Array> | null): Uint8Array {
  return rewritten ? zipSync({ ...unzipSync(archive), ...rewritten }, { level: 0 }) : archive;
}

// fflate takes the 4 bytes 20 before the end record as a zip64 locator; its own output puts the last offset or name there.
const ZIP64_LOCATOR = "PK\u0006\u0007";
const ZIP64_LOCATOR_OFFSET_FLOOR = 0x06000000;

/** The entries when `unzipSync(zipSync(entries))` returns them unchanged, else null. */
function repackedDocxParts(entries: Unzipped): Record<string, Uint8Array> | null {
  if (Object.getPrototypeOf(entries) !== Object.prototype) return null;
  const names = Object.keys(entries);
  if (names.length >= 65535) return null;
  let offset = 0;
  for (const name of names) {
    const encoded = strToU8(name);
    offset += 30 + encoded.length + entries[name].length;
    if (
      encoded.length > 65535 ||
      strFromU8(encoded) !== name ||
      name.includes(ZIP64_LOCATOR) ||
      offset >= ZIP64_LOCATOR_OFFSET_FLOOR
    ) {
      return null;
    }
  }
  return entries;
}

const WORDPROCESSINGML_NAMESPACES = new Set([
  "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
  "http://purl.oclc.org/ooxml/wordprocessingml/main",
]);
const DOCX_NOTE_BREAKS = new Set(["p", "tab", "br", "cr"]);
const DOCX_NOTE_SKIP = new Set(["del", "moveFrom", "rt", "Fallback"]);

function childElements(node: Node, ns: string, name: string): Element[] {
  return Array.from(node.childNodes).filter(
    (child): child is Element =>
      child.nodeType === 1 &&
      (child as Element).localName === name &&
      (child as Element).namespaceURI === ns,
  );
}

/** An unfilled content control holds Word's prompt, not a value. */
function isDocxPlaceholder(element: Element, ns: string): boolean {
  const flag = childElements(element, ns, "sdtPr").flatMap((pr) =>
    childElements(pr, ns, "showingPlcHdr"),
  )[0];
  return (
    flag !== undefined &&
    !["0", "false", "off"].includes(flag.getAttributeNS(ns, "val") ?? "")
  );
}

function docxNoteText(node: Node, ns: string): string {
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

const OMML_NAMESPACES = new Set([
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
function docxMathText(element: Element, w: string): string {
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

/** Each equation becomes a plain run where it sits; extractRawText drops OMML. */
export function linearizeDocxMath(archive: Uint8Array): Uint8Array {
  return rezipDocx(archive, linearizeDocxMathParts(archiveParts(archive)));
}

function linearizeDocxMathParts(select: DocxPartSelect): Record<string, Uint8Array> | null {
  const rewritten: Record<string, Uint8Array> = {};
  const parts = select((name) => name.endsWith(".xml"));
  for (const [name, bytes] of Object.entries(parts)) {
    const xml = strFromU8(bytes);
    if (!xml.includes("oMath")) continue;
    const doc = new DOMParser().parseFromString(xml, "application/xml");
    const root = doc.documentElement;
    const w = root?.namespaceURI ?? "";
    // Chromium keeps the root of malformed XML and drops everything after the error.
    if (!WORDPROCESSINGML_NAMESPACES.has(w) || doc.getElementsByTagName("parsererror").length) continue;
    const tag = (local: string) => (root.prefix ? `${root.prefix}:${local}` : local);
    let found = false;
    const visit = (node: Node) => {
      for (const child of Array.from(node.childNodes)) {
        if (child.nodeType !== 1) continue;
        const element = child as Element;
        if (
          !OMML_NAMESPACES.has(element.namespaceURI ?? "") ||
          (element.localName !== "oMath" && element.localName !== "oMathPara")
        ) {
          visit(element);
          continue;
        }
        const run = doc.createElementNS(w, tag("r"));
        const text = doc.createElementNS(w, tag("t"));
        text.setAttributeNS("http://www.w3.org/XML/1998/namespace", "xml:space", "preserve");
        text.appendChild(doc.createTextNode(docxMathText(element, w)));
        run.appendChild(text);
        node.replaceChild(run, element);
        found = true;
      }
    };
    visit(doc);
    if (found) rewritten[name] = strToU8(new XMLSerializer().serializeToString(doc));
  }
  return Object.keys(rewritten).length ? rewritten : null;
}

const DOCX_RUN_TEXT = new Map([["tab", "\t"], ["br", "\n"], ["cr", "\n"], ["noBreakHyphen", "-"]]);
const MC_NAMESPACE = "http://schemas.openxmlformats.org/markup-compatibility/2006";
const pieceText = (piece: Element) =>
  piece.localName === "t" ? (piece.textContent ?? "") : (DOCX_RUN_TEXT.get(piece.localName) ?? "");

export function writeDocxSuperscripts(archive: Uint8Array): Uint8Array {
  return rezipDocx(archive, writeDocxSuperscriptParts(archiveParts(archive)));
}

function writeDocxSuperscriptParts(select: DocxPartSelect): Record<string, Uint8Array> | null {
  const rewritten: Record<string, Uint8Array> = {};
  const parts = select((name) => name.endsWith(".xml"));
  for (const [name, bytes] of Object.entries(parts)) {
    const xml = strFromU8(bytes);
    if (!xml.includes("superscript")) continue;
    const doc = new DOMParser().parseFromString(xml, "application/xml");
    const root = doc.documentElement;
    const w = root?.namespaceURI ?? "";
    if (!WORDPROCESSINGML_NAMESPACES.has(w) || doc.getElementsByTagName("parsererror").length) continue;
    // runs a reader may drop (tracked deletions and moves, ruby text, placeholders, one of two
    // compatibility branches: the body reads mc:Fallback, notes mc:Choice) neither raise nor serve as a base
    const visibleIn = (run: Element, p: Element) => {
      for (let node = run.parentNode as Element | null; node; node = node.parentNode as Element | null) {
        if (node.namespaceURI === MC_NAMESPACE) return false;
        if (node.namespaceURI !== w) continue;
        if (node.localName === "p") return node === p;
        if (DOCX_NOTE_SKIP.has(node.localName) || (node.localName === "sdt" && isDocxPlaceholder(node, w))) return false;
      }
      return false;
    };
    const isSuperscript = (run: Element) =>
      childElements(run, w, "rPr").some((pr) =>
        childElements(pr, w, "vertAlign").some((align) => align.getAttributeNS(w, "val") === "superscript"),
      );
    let found = false;
    for (const p of Array.from(doc.getElementsByTagNameNS(w, "p"))) {
      let before = "";
      let raised: Element[] = [];
      const raise = () => {
        const text = raised.map(pieceText).join("");
        // Word whitespace is content, not layout: a group opening with a space, tab or break is no exponent
        const result = /^\s/.test(text) ? text : raiseSuperscript(before, text);
        if (result !== text) {
          const first = raised.find((piece) => piece.localName === "t");
          for (const piece of raised) {
            if (piece === first) continue;
            if (piece.localName === "t") while (piece.firstChild) piece.removeChild(piece.firstChild);
            else piece.parentNode?.removeChild(piece);
          }
          if (first) {
            while (first.firstChild) first.removeChild(first.firstChild);
            first.appendChild(doc.createTextNode(result));
          }
          found = true;
        }
        before = (before + result).slice(-SUPERSCRIPT_BASE_CHARS);
        raised = [];
      };
      for (const run of Array.from(p.getElementsByTagNameNS(w, "r"))) {
        if (!visibleIn(run, p)) continue;
        const pieces = Array.from(run.childNodes).filter((child): child is Element => child.nodeType === 1 && (child as Element).namespaceURI === w);
        // a note reference gets its marker later: it ends the exponent and is no base, as in the backend reader
        if (childElements(run, w, "footnoteReference").length || childElements(run, w, "endnoteReference").length) {
          if (raised.length) raise();
          before = "";
          continue;
        }
        const text = pieces.map(pieceText).join("");
        if (!text) continue;
        if (isSuperscript(run)) {
          // breaks and tabs stay in the exponent text, so a value never joins across them
          raised.push(...pieces.filter((child) => child.localName === "t" || DOCX_RUN_TEXT.has(child.localName)));
          continue;
        }
        if (raised.length) raise();
        before = (before + text).slice(-SUPERSCRIPT_BASE_CHARS);
      }
      if (raised.length) raise();
    }
    if (found) rewritten[name] = strToU8(new XMLSerializer().serializeToString(doc));
  }
  return Object.keys(rewritten).length ? rewritten : null;
}

// mammoth drops these wrappers with the runs inside them; a ruby keeps only its base text.
const DOCX_RUN_WRAPPERS = ["moveTo", "fldSimple", "ruby", "dir", "bdo", "customXml"];
const DOCX_RUN_WRAPPER_RE = /<(?:[\w.-]+:)?(?:moveTo|fldSimple|ruby|dir|bdo|customXml|vanish)[\s/>]/;
// Hidden (w:vanish) runs lose their text like the RAG parser's; fldChar stays so mammoth's field state balances.
const DOCX_HIDDEN_RUN_TEXT = new Set(["t", "tab", "br", "cr", "noBreakHyphen", "ptab", "sym"]);

export function unwrapDocxRuns(archive: Uint8Array): Uint8Array {
  return rezipDocx(archive, unwrapDocxRunParts(archiveParts(archive)));
}

function isHiddenDocxRun(run: Element, w: string): boolean {
  const vanish = childElements(run, w, "rPr").flatMap((pr) => childElements(pr, w, "vanish"))[0];
  return vanish !== undefined && ["1", "true", "on"].includes(vanish.getAttributeNS(w, "val") || "true");
}

function unwrapDocxRunParts(select: DocxPartSelect): Record<string, Uint8Array> | null {
  const rewritten: Record<string, Uint8Array> = {};
  const parts = select((name) => name.endsWith(".xml"));
  for (const [name, bytes] of Object.entries(parts)) {
    const xml = strFromU8(bytes);
    if (!DOCX_RUN_WRAPPER_RE.test(xml)) continue;
    const doc = new DOMParser().parseFromString(xml, "application/xml");
    const w = doc.documentElement?.namespaceURI ?? "";
    if (!WORDPROCESSINGML_NAMESPACES.has(w) || doc.getElementsByTagName("parsererror").length) continue;
    const wrappers = DOCX_RUN_WRAPPERS.flatMap((local) => Array.from(doc.getElementsByTagNameNS(w, local)));
    for (const wrapper of wrappers) {
      const content = wrapper.localName === "ruby" ? childElements(wrapper, w, "rubyBase")[0] : wrapper;
      for (const child of Array.from(content?.childNodes ?? [])) wrapper.parentNode?.insertBefore(child, wrapper);
      wrapper.parentNode?.removeChild(wrapper);
    }
    let hidden = 0;
    for (const run of Array.from(doc.getElementsByTagNameNS(w, "r"))) {
      if (!isHiddenDocxRun(run, w)) continue;
      for (const child of Array.from(run.childNodes)) {
        const el = child as Element;
        if (el.namespaceURI !== w) continue;
        if (DOCX_HIDDEN_RUN_TEXT.has(el.localName)) {
          run.removeChild(child);
          hidden++;
        } else if (el.localName === "fldChar") {
          // A checkbox here would get its glyph written later.
          for (const data of childElements(el, w, "ffData")) el.removeChild(data);
          hidden++;
        } else if (el.localName === "footnoteReference" || el.localName === "endnoteReference") {
          // Inside w:del, mammoth drops the note marker, so the note goes as one cited only from deleted text.
          const del = doc.createElementNS(w, el.tagName.replace(/[^:]+$/, "del"));
          const holder = doc.createElementNS(w, run.tagName);
          holder.appendChild(child);
          del.appendChild(holder);
          run.parentNode?.insertBefore(del, run);
          hidden++;
        }
      }
    }
    // A content-control checkbox whose glyph runs are all hidden would get a fresh glyph later.
    for (const box of Array.from(doc.getElementsByTagNameNS(W14_NAMESPACE, "checkbox"))) {
      const content = childElements(box.parentNode?.parentNode ?? doc, w, "sdtContent")[0];
      const runs = content ? Array.from(content.getElementsByTagNameNS(w, "r")) : [];
      if (runs.length && runs.every((run) => isHiddenDocxRun(run, w))) {
        box.parentNode?.removeChild(box);
        hidden++;
      }
    }
    if (wrappers.length || hidden) rewritten[name] = strToU8(new XMLSerializer().serializeToString(doc));
  }
  return Object.keys(rewritten).length ? rewritten : null;
}

const W14_NAMESPACE = "http://schemas.microsoft.com/office/word/2010/wordml";
const DOCX_BREAK_OR_CHECKBOX_RE = /<(?:[\w.-]+:)?(?:br|cr|checkbox|checkBox)[\s/>]/;

export function writeDocxBreaksAndCheckboxes(archive: Uint8Array): Uint8Array {
  return rezipDocx(archive, writeDocxBreakAndCheckboxParts(archiveParts(archive)));
}

function writeDocxBreakAndCheckboxParts(select: DocxPartSelect): Record<string, Uint8Array> | null {
  const rewritten: Record<string, Uint8Array> = {};
  const parts = select((name) => name.endsWith(".xml"));
  for (const [name, bytes] of Object.entries(parts)) {
    const xml = strFromU8(bytes);
    if (!DOCX_BREAK_OR_CHECKBOX_RE.test(xml)) continue;
    const doc = new DOMParser().parseFromString(xml, "application/xml");
    const root = doc.documentElement;
    const w = root?.namespaceURI ?? "";
    if (!WORDPROCESSINGML_NAMESPACES.has(w) || doc.getElementsByTagName("parsererror").length) continue;
    const tag = (local: string) => (root.prefix ? `${root.prefix}:${local}` : local);
    const text = (value: string) => {
      const t = doc.createElementNS(w, tag("t"));
      t.setAttributeNS("http://www.w3.org/XML/1998/namespace", "xml:space", "preserve");
      t.appendChild(doc.createTextNode(value));
      return t;
    };
    const isOn = (flag: Element | undefined, ns: string) =>
      flag !== undefined && !["0", "false", "off"].includes(flag.getAttributeNS(ns, "val") ?? "");
    // [anchor, checked, inRun]: a legacy field's glyph goes inside its run, before the fldChar.
    const boxes: [Element, boolean, boolean][] = [];
    for (const box of Array.from(doc.getElementsByTagNameNS(W14_NAMESPACE, "checkbox"))) {
      const sdt = box.parentNode?.parentNode as Element | null;
      if ((box.parentNode as Element).localName === "sdtPr" && sdt?.localName === "sdt") {
        boxes.push([sdt, isOn(childElements(box, W14_NAMESPACE, "checked")[0], W14_NAMESPACE), false]);
      }
    }
    for (const box of Array.from(doc.getElementsByTagNameNS(w, "checkBox"))) {
      const fldChar = box.parentNode?.parentNode as Element | null;
      if (fldChar?.localName === "fldChar" && fldChar.parentNode) {
        const flag = childElements(box, w, "checked")[0] ?? childElements(box, w, "default")[0];
        boxes.push([fldChar, isOn(flag, w), true]);
      }
    }
    for (const [anchor, checked, inRun] of boxes) {
      const glyph = text(checked ? "☒" : "☐");
      const node = inRun ? glyph : doc.createElementNS(w, tag("r"));
      if (!inRun) node.appendChild(glyph);
      anchor.parentNode?.insertBefore(node, anchor);
    }
    // mammoth drops page and column breaks, which would join surrounding words.
    const breaks = [
      ...Array.from(doc.getElementsByTagNameNS(w, "br")),
      ...Array.from(doc.getElementsByTagNameNS(w, "cr")),
    ];
    for (const br of breaks) br.parentNode?.replaceChild(text("\n"), br);
    if (boxes.length || breaks.length) rewritten[name] = strToU8(new XMLSerializer().serializeToString(doc));
  }
  return Object.keys(rewritten).length ? rewritten : null;
}

const DOCX_TABLE_RE = /<(?:[\w.-]+:)?tbl[\s>]/;

export function writeDocxTableRows(archive: Uint8Array): Uint8Array {
  return rezipDocx(archive, writeDocxTableRowParts(archiveParts(archive)));
}

function writeDocxTableRowParts(select: DocxPartSelect): Record<string, Uint8Array> | null {
  const rewritten: Record<string, Uint8Array> = {};
  const parts = select((name) => name.endsWith(".xml"));
  for (const [name, bytes] of Object.entries(parts)) {
    const xml = strFromU8(bytes);
    if (!DOCX_TABLE_RE.test(xml)) continue;
    const doc = new DOMParser().parseFromString(xml, "application/xml");
    const root = doc.documentElement;
    const w = root?.namespaceURI ?? "";
    if (!WORDPROCESSINGML_NAMESPACES.has(w) || doc.getElementsByTagName("parsererror").length) continue;
    const tag = (local: string) => (root.prefix ? `${root.prefix}:${local}` : local);
    const run = (child: Element) => {
      const r = doc.createElementNS(w, tag("r"));
      r.appendChild(child);
      return r;
    };
    const space = () => {
      const t = doc.createElementNS(w, tag("t"));
      t.setAttributeNS("http://www.w3.org/XML/1998/namespace", "xml:space", "preserve");
      t.appendChild(doc.createTextNode(" "));
      return t;
    };
    const tab = () => run(doc.createElementNS(w, tag("tab")));
    const grid = (node: Element, pr: string, name: string) =>
      Math.min(Number(childElements(node, w, pr).flatMap((e) => childElements(e, w, name))[0]?.getAttributeNS(w, "val")) || 0, 1000);
    const outermost = (p: Element, cell: Element) => {
      for (let node = p.parentNode; node && node !== cell; node = node.parentNode) {
        if ((node as Element).localName === "p") return false;
      }
      return true;
    };
    // flatten nested tables before joining their paragraphs into the cell.
    for (const table of Array.from(doc.getElementsByTagNameNS(w, "tbl")).reverse()) {
      for (const row of Array.from(table.getElementsByTagNameNS(w, "tr"))) {
        const cells = Array.from(row.getElementsByTagNameNS(w, "tc"));
        const before = grid(row, "trPr", "gridBefore");
        const after = grid(row, "trPr", "gridAfter");
        if (cells.length + before + after < 2) {
          for (const cell of cells) {
            for (const child of Array.from(cell.childNodes)) {
              if ((child as Element).localName !== "tcPr") table.parentNode?.insertBefore(child, table);
            }
          }
          continue;
        }
        const line = doc.createElementNS(w, tag("p"));
        for (let i = 0; i < before; i++) line.appendChild(tab());
        cells.forEach((cell, index) => {
          if (index) line.appendChild(tab());
          // cell tabs and line breaks, including those in nested tables, would look like column or row separators.
          for (const local of ["tab", "br", "cr"]) {
            for (const mark of Array.from(cell.getElementsByTagNameNS(w, local))) {
              if ((mark.parentNode as Element | null)?.localName === "r") mark.parentNode?.replaceChild(space(), mark);
            }
          }
          for (const t of Array.from(cell.getElementsByTagNameNS(w, "t"))) {
            for (const text of Array.from(t.childNodes)) {
              if (text.nodeValue?.includes("\n")) t.replaceChild(doc.createTextNode(text.nodeValue.replace(/\n/g, " ")), text);
            }
          }
          Array.from(cell.getElementsByTagNameNS(w, "p"))
            .filter((p) => outermost(p, cell))
            .forEach((p, i) => {
              if (i) line.appendChild(run(space()));
              for (const child of Array.from(p.childNodes)) {
                if ((child as Element).localName !== "pPr") line.appendChild(child);
              }
            });
          for (let i = 1; i < (grid(cell, "tcPr", "gridSpan") || 1); i++) line.appendChild(tab());
        });
        for (let i = 0; i < after; i++) line.appendChild(tab());
        table.parentNode?.insertBefore(line, table);
      }
      table.parentNode?.removeChild(table);
    }
    rewritten[name] = strToU8(new XMLSerializer().serializeToString(doc));
  }
  return Object.keys(rewritten).length ? rewritten : null;
}

function listNumber(n: number, format: string | undefined): string {
  if (format === "none") return "";
  if (format === "ordinal" && Number.isSafeInteger(n) && n >= 1) {
    const suffix = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
    return `${n}${suffix}`;
  }
  const lower = format?.startsWith("lower");
  // Out-of-range counters read as decimals, like CSS (roman stops at 3999); this also bounds the loops below.
  const limit = format?.endsWith("Roman") ? 3999 : format?.endsWith("Alpha") ? Number.MAX_SAFE_INTEGER : 26 * 256;
  if (n < 1 || n > limit || !Number.isInteger(n) || !(lower || format?.startsWith("upper"))) {
    return format === "decimalZero" && n >= 0 && n < 10 ? `0${n}` : String(n);
  }
  let text = "";
  if (format!.endsWith("Roman")) text = romanNumeral(n);
  // CSS lower-alpha is bijective (z, aa, ab); Word's lowerLetter repeats the letter (z, aa, bb).
  else if (format!.endsWith("Alpha")) for (let k = n; k > 0; k = Math.floor((k - 1) / 26)) text = String.fromCharCode(97 + ((k - 1) % 26)) + text;
  else text = String.fromCharCode(97 + ((n - 1) % 26)).repeat(Math.ceil(n / 26));
  return lower ? text : text.toUpperCase();
}

function wordValue(node: Element | undefined, name: string): string | undefined {
  const ns = node?.namespaceURI ?? "";
  return (node && childElements(node, ns, name)[0]?.getAttributeNS(ns, "val")) || undefined;
}

// Labels are an extra: a numbering part this cannot read leaves the text as Mammoth reads it.
export function writeDocxListNumbers(archive: Uint8Array): Uint8Array {
  try {
    return rezipDocx(archive, injectDocxListNumbers(archiveParts(archive)));
  } catch {
    return archive;
  }
}

function writeDocxListNumberParts(select: DocxPartSelect): Record<string, Uint8Array> | null {
  try {
    return injectDocxListNumbers(select);
  } catch {
    return null;
  }
}

function injectDocxListNumbers(select: DocxPartSelect): Record<string, Uint8Array> | null {
  const parts = select((name) => /\.(?:xml|rels)$/.test(name));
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
  // numId and ilvl inherit through basedOn independently, like any other paragraph property.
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
  // A list defined through a numbering style (numStyleLink) takes its levels from that style's list.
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
          // isLgl (legal numbering) shows every level's number in Arabic digits: "Section 1.01" under "Article I".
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
  // Mammoth folds an item whose paragraph mark is tracked-deleted into the next one, so the number goes before both.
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
    // A heading style's numPr often names only the list; the level linked to its style supplies ilvl.
    let linked: number | undefined;
    for (let style = styleId, depth = 0; style !== undefined && linked === undefined && depth <= 20; depth++) {
      linked = byStyle.get(style);
      style = wordValue(styleById.get(style), "basedOn");
    }
    const ilvl = Math.min(8, Math.max(0, Math.trunc(Number(wordValue(direct, "ilvl") ?? styleNum(styleId, "ilvl") ?? linked ?? 0) || 0)));
    const { lvl, format, legal, text } = levels[ilvl];
    if (!lvl) return;
    // Word shares counters across instances of one abstract; a startOverride restarts them once.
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
    // A deeper level restarts after any shallower one unless lvlRestart (1-based, 0 = never) says otherwise.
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
  // Mammoth reads only mc:Fallback, so paragraphs under mc:Choice must not count twice.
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

const DOCX_NOTE_REFERENCE_RE =
  /<(?:([\w.-]+):)?(footnote|endnote)Reference\b([^>]*?)(\/?)>(\s*<\/(?:[\w.-]+:)?\2Reference\s*>)?/g;
const DOCX_NOTE_ID_RE = /(?:^|\s)(?:[\w.-]+:)?id\s*=\s*["']([^"']*)["']/;

function romanNumeral(n: number): string {
  let out = "";
  for (const [value, digits] of [
    [1000, "m"],
    [900, "cm"],
    [500, "d"],
    [400, "cd"],
    [100, "c"],
    [90, "xc"],
    [50, "l"],
    [40, "xl"],
    [10, "x"],
    [9, "ix"],
    [5, "v"],
    [4, "iv"],
    [1, "i"],
  ] as const) {
    for (; n >= value; n -= value) out += digits;
  }
  return out;
}


/** Sentinels after note references; `label` numbers those extractRawText kept (1, 2 / i, ii) and appends the notes. */
export function markDocxNotes(archive: Uint8Array): {
  archive: Uint8Array;
  label: (text: string) => string;
} {
  const { rewritten, label } = markDocxNoteParts(archiveParts(archive));
  if (!rewritten) return { archive, label };
  const entries: Record<string, Uint8Array> = unzipSync(archive);
  for (const [name, bytes] of Object.entries(rewritten)) entries[name] = bytes;
  return { archive: zipSync(entries, { level: 0 }), label };
}

function markDocxNoteParts(select: DocxPartSelect): {
  rewritten: Record<string, Uint8Array> | null;
  label: (text: string) => string;
} {
  const names = new Set<string>();
  const read = (name: string) =>
    select((entry) => {
      names.add(entry);
      return entry === name;
    })[name];
  const targetsOf = (path: string) =>
    readDocxXmlTargets(
      read(docxRelationshipsPath(path)),
      path.slice(0, Math.max(0, path.lastIndexOf("/"))),
    );
  const resolve = (targets: string[] | undefined, fallback: string) =>
    targets?.find((path) => names.has(path)) ?? fallback;
  const main = resolve(
    targetsOf("").get(DOCX_MAIN_DOCUMENT_TYPE),
    DOCX_MAIN_DOCUMENT_FALLBACK,
  );
  const mainTargets = targetsOf(main);
  const notesOf = (heading: string, label: (n: number) => string) => ({
    heading,
    label,
    ns: "",
    bodies: new Map<string, string>(),
    referenced: new Set<string>(),
  });
  const kinds = {
    footnote: notesOf("Footnotes", String),
    endnote: notesOf("Endnotes", romanNumeral),
  };
  for (const [kind, notes] of Object.entries(kinds)) {
    const xml = read(
      resolve(
        mainTargets.get(`${DOCX_RELATIONSHIP_NAMESPACE}${kind}s`),
        `word/${kind}s.xml`,
      ),
    );
    if (!xml) continue;
    const doc = new DOMParser().parseFromString(
      strFromU8(xml),
      "application/xml",
    );
    const ns = doc.documentElement?.namespaceURI ?? "";
    if (!WORDPROCESSINGML_NAMESPACES.has(ns)) continue;
    notes.ns = ns;
    for (const note of Array.from(doc.getElementsByTagNameNS(ns, kind))) {
      const type = note.getAttributeNS(ns, "type");
      if (type && type !== "normal") continue;
      notes.bodies.set(
        note.getAttributeNS(ns, "id") ?? "",
        docxNoteText(note, ns).replace(/\s+/g, " ").trim(),
      );
    }
  }
  if (!kinds.footnote.bodies.size && !kinds.endnote.bodies.size) {
    return { rewritten: null, label: (text) => text };
  }

  const refs: { kind: keyof typeof kinds; id: string }[] = [];
  // Nonce: document text shaped like a sentinel stays as written.
  const nonce = Math.random().toString(36).slice(2, 10);
  const sentinel = new RegExp(`\\uE000${nonce}\\.(\\d+)\\uE001`, "g");
  const mainXml = read(main);
  const markedXml = mainXml
    ? strFromU8(mainXml).replace(
        DOCX_NOTE_REFERENCE_RE,
        (
          reference,
          _prefix: string | undefined,
          kind: keyof typeof kinds,
          attributes: string,
          selfClosing: string,
          endTag: string | undefined,
        ) => {
          const id = DOCX_NOTE_ID_RE.exec(attributes)?.[1];
          const notes = kinds[kind];
          // Never write inside a reference whose end tag is not right after its start.
          if (!selfClosing && !endTag) return reference;
          if (id === undefined || !notes.bodies.has(id)) return reference;
          notes.referenced.add(id);
          refs.push({ kind, id });
          const marker = `\uE000${nonce}.${refs.length - 1}\uE001`;
          // Own xmlns: the reference's prefix may be declared on the reference alone.
          return `${reference}<t xmlns="${notes.ns}">${marker}</t>`;
        },
      )
    : "";
  const label = (text: string) => {
    const numbers = {
      footnote: new Map<string, number>(),
      endnote: new Map<string, number>(),
    };
    const body = text.replace(sentinel, (match, index: string) => {
      const ref = refs[Number(index)];
      if (!ref) return match;
      const { kind, id } = ref;
      const seen = numbers[kind];
      if (!seen.has(id)) seen.set(id, seen.size + 1);
      return `[${kinds[kind].label(seen.get(id)!)}]`;
    });
    const sections: string[] = [];
    for (const [kind, notes] of Object.entries(kinds)) {
      const seen = numbers[kind as keyof typeof kinds];
      // Unreferenced notes stay; ones referenced only from deleted or moved text go.
      for (const id of notes.bodies.keys()) {
        if (!notes.referenced.has(id) && !seen.has(id)) {
          seen.set(id, seen.size + 1);
        }
      }
      const lines = [...seen]
        .sort((a, b) => a[1] - b[1])
        .filter(([id]) => notes.bodies.get(id))
        .map(
          ([id, number]) => `[${notes.label(number)}] ${notes.bodies.get(id)}`,
        );
      if (lines.length) sections.push([notes.heading, ...lines].join("\n"));
    }
    return body + sections.join("\n\n");
  };
  if (!refs.length) return { rewritten: null, label };
  return { rewritten: { [main]: strToU8(markedXml) }, label };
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
  const archive = unpackDocxEntries(filename, bytes, true, keptImagesOnly);
  const mainDocument = assertDocxPartSizes(filename, archive);
  const main = archive.entries[mainDocument];
  const cut = main ? cutDocxParagraphs(strFromU8(main), maxParagraphs) : null;
  if (cut !== null) archive.entries[mainDocument] = strToU8(cut);
  if (keptImagesOnly && main) {
    addKeptDocxImages(bytes, archive, mainDocument, cut ?? strFromU8(main));
  }
  const numbers = writeDocxListNumberParts(() => archive.entries);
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

// Element tags only, skipping any ">" inside an attribute value.
const XML_ELEMENT_TAG_RE = /<[^\s/>!?](?:"[^"]*"|'[^']*'|[^"'>])*>/g;
// Relationship id attributes, whatever their prefix.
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

/** Each element tag's local name and attributes; comments, CDATA and text are skipped. */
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

/** Inflates only the images the kept body, and the notes it refers to, reference. */
function addKeptDocxImages(bytes: Uint8Array, archive: DocxArchive, mainDocument: string, body: string): void {
  const dirname = (path: string) => path.slice(0, Math.max(0, path.lastIndexOf("/")));
  const wanted = new Set<string>();
  const addImages = (relationships: DocxRelationship[], ids: Set<string>) => {
    for (const rel of relationships) {
      // Images only: an oversized altChunk or OLE part the first pass left out stays out.
      if (ids.has(rel.id) && DOCX_IMAGE_RELATIONSHIP_TYPE_RE.test(rel.type)) wanted.add(rel.path);
    }
  };
  const mainRels = docxRelationships(archive.entries[docxRelationshipsPath(mainDocument)], dirname(mainDocument));
  addImages(mainRels, relationshipIdsIn(body));
  // Notes the kept body refers to, by element name ("footnote") and id.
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
    // Just the referenced notes' elements, not the whole part.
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
  // One budget with the parts already unpacked.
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

/** jszip looks for the end-of-directory at the buffer's tail, so a partial view reads as corrupt. */
function toArrayBuffer(view: Uint8Array): ArrayBuffer {
  const spansBuffer =
    view.byteOffset === 0 && view.byteLength === view.buffer.byteLength;
  return (
    spansBuffer
      ? view.buffer
      : view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength)
  ) as ArrayBuffer;
}

function isDocxSizeError(error: unknown): boolean {
  return (
    error instanceof Error &&
    (error.message.startsWith("DOCX file is too large:") ||
      error.message.startsWith("DOCX XML file is too large:"))
  );
}

/** Before the attachment exists: the composer clears the message before awaiting send(). */
export async function getDocxAttachmentError(
  file: File,
): Promise<string | null> {
  const sizeError = getDocumentAttachmentSizeError(file, "DOCX");
  if (sizeError) {
    return sizeError;
  }
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    assertDocxPartSizes(file.name, unpackDocxEntries(file.name, bytes));
  } catch (error) {
    return isDocxSizeError(error)
      ? (error as Error).message
      : `DOCX file could not be read: ${file.name}`;
  }
  return null;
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

const PDF_HIDDEN = 2;
const PDF_NOTE_SKIP = new Set(["Popup", "Link", "Widget"]);

function pdfNoteLines(
  annotations: {
    subtype?: string;
    contentsObj?: { str?: string };
    titleObj?: { str?: string };
    overlaidText?: string;
    annotationFlags?: number;
  }[],
  page: number,
): string[] {
  const oneLine = (value: string | undefined) => (value ?? "").replace(/\s+/g, " ").trim();
  return annotations.flatMap(({ subtype, contentsObj, titleObj, overlaidText, annotationFlags = 0 }) => {
    const note = oneLine(contentsObj?.str);
    if (!note || annotationFlags & PDF_HIDDEN || PDF_NOTE_SKIP.has(subtype ?? "")) return [];
    return [commentLine(`Note on page ${page}`, oneLine(titleObj?.str), oneLine(overlaidText), note)];
  });
}

const PDF_NOTE_TYPES = new Set(Array.from({ length: 26 }, (_, index) => index + 1).filter((type) => ![2, 16, 20].includes(type)));

async function pdfNotePages(
  pdf: { getAnnotationsByType?: (types: Set<number>, skip: Set<number>) => Promise<object[]> },
  count: number,
): Promise<number[]> {
  const every = Array.from({ length: count }, (_, index) => index);
  try {
    const found = (await pdf.getAnnotationsByType!(PDF_NOTE_TYPES, new Set())) as { pageIndex?: number }[];
    if (found.some(({ pageIndex }) => pageIndex === undefined)) return every;
    return [...new Set(found.map(({ pageIndex }) => pageIndex!))].sort((a, b) => a - b);
  } catch {
    return every;
  }
}

const MAX_COMMENTED_CHARS = 200;

function commentLine(kind: string, author: string, on: string, text: string): string {
  const quote = on.length > MAX_COMMENTED_CHARS ? `${on.slice(0, MAX_COMMENTED_CHARS)}…` : on;
  return `[${kind}${author && ` by ${author}`}${quote && ` on "${quote}"`}: ${text}]`;
}

function pdfFormFieldLines(
  annotations: {
    fieldType?: string;
    fieldName?: string;
    fieldValue?: unknown;
    alternativeText?: string;
    radioButton?: boolean;
    hidden?: boolean;
    password?: boolean;
    options?: { exportValue?: unknown; displayValue?: unknown }[];
  }[],
): string[] {
  const fields = new Map<string, string>();
  for (const {
    fieldType,
    fieldName,
    fieldValue,
    alternativeText,
    radioButton,
    hidden,
    password,
    options,
  } of annotations) {
    const value = [fieldValue]
      .flat()
      .filter((part) => typeof part === "string")
      .map((part) => {
        const shown = options?.find((option) => option.exportValue === part);
        return typeof shown?.displayValue === "string"
          ? shown.displayValue
          : part;
      })
      .join(", ");
    const unchecked = fieldType === "Btn" && value === "Off";
    if (!fieldName || !value.trim() || unchecked || hidden || password) {
      continue;
    }
    // A radio widget's /TU tooltip names one option, not the group's selected value.
    const tooltip = radioButton ? "" : alternativeText;
    const label = tooltip?.replace(/\s+/g, " ").trim() || fieldName;
    fields.set(fieldName, `${label}: ${value}`);
  }
  return [...fields.values()];
}

// The server's OCR_MIN_CHARS: a page number or Bates stamp does not make a scanned page readable.
const SCANNED_PAGE_MAX_CHARS = 16;

type Matrix = [number, number, number, number, number, number];
const multiply = (m: Matrix, n: Matrix): Matrix => [
  m[0] * n[0] + m[2] * n[1],
  m[1] * n[0] + m[3] * n[1],
  m[0] * n[2] + m[2] * n[3],
  m[1] * n[2] + m[3] * n[3],
  m[0] * n[4] + m[2] * n[5] + m[4],
  m[1] * n[4] + m[3] * n[5] + m[5],
];

const compose = (m: Matrix, n: unknown): Matrix =>
  (n as ArrayLike<number> | null | undefined)?.length === 6
    ? multiply(m, Array.from(n as ArrayLike<number>) as Matrix)
    : m;

function* withMatrix(
  OPS: Record<string, number>,
  fnArray: number[],
  argsArray: unknown[][],
): Generator<[fn: number, args: unknown[] | undefined, ctm: Matrix]> {
  const stack: Matrix[] = [];
  let ctm: Matrix = [1, 0, 0, 1, 0, 0];
  for (const [i, fn] of fnArray.entries()) {
    const args = argsArray[i];
    if (fn === OPS.save) stack.push(ctm);
    else if (fn === OPS.restore || fn === OPS.paintFormXObjectEnd) ctm = stack.pop() ?? ctm;
    else if (fn === OPS.transform) ctm = multiply(ctm, args as Matrix);
    else if (fn === OPS.paintFormXObjectBegin) {
      stack.push(ctm);
      ctm = compose(ctm, args?.[0]);
    } else if (fn === OPS.beginAnnotation) {
      // From the page's own space: its rect transform, then its /Matrix. Annotations come last.
      ctm = compose(compose([1, 0, 0, 1, 0, 0], args?.[2]), args?.[3]);
    } else yield [fn, args, ctm];
  }
}

// As the server: a page with text is a scan only under an image covering half of it, not a logo.
function paintsPageImage(
  OPS: Record<string, number>,
  fnArray: number[],
  argsArray: unknown[][],
  [left, bottom, right, top]: number[],
  share: number,
): boolean {
  const images = new Set([OPS.paintImageXObject, OPS.paintInlineImageXObject, OPS.paintImageMaskXObject]);
  for (const [fn, , ctm] of withMatrix(OPS, fnArray, argsArray)) {
    if (!images.has(fn)) continue;
    if (share === 0) return true;
    const xs = [ctm[4], ctm[0] + ctm[4], ctm[2] + ctm[4], ctm[0] + ctm[2] + ctm[4]];
    const ys = [ctm[5], ctm[1] + ctm[5], ctm[3] + ctm[5], ctm[1] + ctm[3] + ctm[5]];
    const width = Math.min(right, Math.max(...xs)) - Math.max(left, Math.min(...xs));
    const height = Math.min(top, Math.max(...ys)) - Math.max(bottom, Math.min(...ys));
    if (width > 0 && height > 0 && width * height >= (right - left) * (top - bottom) * share) return true;
  }
  return false;
}

// An upright rule at x = `at` running from y = `from` to `to`, or a flat one at y = `at` from x = `from` to `to`.
type PdfRule = { at: number; from: number; to: number };
type PdfRules = { upright: PdfRule[]; flat: PdfRule[] };
type PdfRow = { bounds: number[]; bottom: number; top: number; cells: string[]; line: number };

// Stands for one table row while the text around it is normalized.
const PDF_ROW_MARK = "\u0000";
// Edges this close are one border: a thick or doubled rule, or two cells' sides. A wider filled shape is a background.
const PDF_RULE_NEAR = 3;

const nearPdfRules = (a: number[], b: number[]) =>
  a.length === b.length && a.every((x, i) => Math.abs(x - b[i]!) <= PDF_RULE_NEAR);

/** The rules a page draws: the straight edges of stroked paths, and filled bars, sorted by `at`. */
function pdfRules(OPS: Record<string, number>, fnArray: number[], argsArray: unknown[][]): PdfRules {
  const upright: PdfRule[] = [];
  const flat: PdfRule[] = [];
  const strokes = new Set([
    OPS.stroke,
    OPS.closeStroke,
    OPS.fillStroke,
    OPS.eoFillStroke,
    OPS.closeFillStroke,
    OPS.closeEOFillStroke,
  ]);
  const rule = (left: number, bottom: number, right: number, top: number, within: number) => {
    if (right - left <= within) upright.push({ at: (left + right) / 2, from: bottom, to: top });
    if (top - bottom <= within) flat.push({ at: (bottom + top) / 2, from: left, to: right });
  };
  for (const [fn, args, m] of withMatrix(OPS, fnArray, argsArray)) {
    // pdf.js 5 lists a path as [the operator that paints it, [draw codes and points], bounds].
    const paint = fn === OPS.constructPath ? (args?.[0] as number) : undefined;
    const stroked = strokes.has(paint!);
    const painted = stroked || paint === OPS.fill || paint === OPS.eoFill;
    const path = painted ? (args?.[1] as ArrayLike<number>[] | null)?.[0] : null;
    if (!path) continue;
    const edge = (a: number[], b: number[]) =>
      rule(Math.min(a[0]!, b[0]!), Math.min(a[1]!, b[1]!), Math.max(a[0]!, b[0]!), Math.max(a[1]!, b[1]!), 0.5);
    let start = [0, 0];
    let at = start;
    // The shape being drawn, as left, bottom, right, top.
    let shape: number[] | null = null;
    const fill = () => {
      if (shape && !stroked) rule(shape[0]!, shape[1]!, shape[2]!, shape[3]!, PDF_RULE_NEAR);
      shape = null;
    };
    for (let i = 0; i < path.length; ) {
      // 0 moves, 1 draws a line, 2 and 3 draw curves past two and one control points, 4 closes the shape.
      const code = path[i++];
      if (code === 4) {
        if (stroked) edge(at, start);
        at = start;
        continue;
      }
      if (code !== 0 && code !== 1 && code !== 2 && code !== 3) break;
      if (code === 0) fill();
      let to = at;
      for (let points = code === 2 ? 3 : code === 3 ? 2 : 1; points > 0; points--, i += 2) {
        to = [m[0] * path[i]! + m[2] * path[i + 1]! + m[4], m[1] * path[i]! + m[3] * path[i + 1]! + m[5]];
        const [left, bottom, right, top]: number[] = shape ?? [to[0]!, to[1]!, to[0]!, to[1]!];
        shape = [Math.min(left!, to[0]!), Math.min(bottom!, to[1]!), Math.max(right!, to[0]!), Math.max(top!, to[1]!)];
      }
      if (code === 1 && stroked) edge(at, to);
      else if (code === 0) start = to;
      at = to;
    }
    fill();
  }
  // Chrome paints dashed borders as subpaths and dotted borders as separate fills.
  const joinDashes = (rules: PdfRule[]): PdfRule[] => {
    const joined: PdfRule[] = [];
    for (const rule of rules.sort((a, b) => a.at - b.at || a.from - b.from)) {
      if (rule.to <= rule.from) continue;
      const prev = joined.at(-1);
      if (prev && prev.at === rule.at && rule.from <= prev.to + PDF_RULE_NEAR) {
        prev.to = Math.max(prev.to, rule.to);
      } else {
        joined.push(rule);
      }
    }
    return joined;
  };
  return { upright: joinDashes(upright), flat: joinDashes(flat) };
}

type PdfTextItem = { str: string; font: string; x: number; y: number; width: number; height: number; dir: string; hasEOL: boolean; forward: boolean };

// The letters and vowel marks of right-to-left scripts.
const RTL_TEXT = /(?=[\p{L}\p{M}])[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufeff\u{10800}-\u{10fff}\u{1e800}-\u{1efff}]/gu;
const LETTER = /\p{L}/gu;
// The characters that right-to-left text leaves in place beside digits: bidi classes ES, CS and ET.
const NUMBER = /[-+\u2212±∓#\p{Sc}]?\p{N}+(?:[-+\u2212⁺⁻₊₋±.,:/\u2044°′″\u00a0\u066b\u066c]+\p{N}+)*[%٪‰‱°′″‴\p{Sc}]*/u;
const WHOLE_NUMBER = new RegExp(`^${NUMBER.source}$`, "u");
const NUMBER_OR_CHAR = new RegExp(`${NUMBER.source}|[^]`, "gu");
const MIRRORED = "()[]{}<>«»‹›≤≥≦≧⩽⩾≪≫";

type PdfPiece = PdfTextItem & { kind: "rtl" | "ltr" | "number" | "mark" | "other" };

function pdfPiece(item: PdfTextItem): PdfPiece {
  const has = (pattern: RegExp) => item.str.search(pattern) >= 0;
  const kind = has(/^\s*[\p{M}\0]+\s*$/u) ? "mark" : has(RTL_TEXT) ? "rtl" : has(LETTER) ? "ltr" : has(NUMBER) ? "number" : "other";
  return { ...item, kind, hasEOL: false };
}

/** Whether `next` is drawn after `piece`, on its line and to its right, within `reach` times the type's height. */
function drawnAfter(piece: PdfPiece, next: PdfPiece, reach: number): boolean {
  const em = Math.max(piece.height, next.height);
  const gap = next.x - piece.x - piece.width;
  const rise = Math.abs(next.y - piece.y);
  if (!next.forward || gap > em * reach) return false;
  // A vowel mark has no width: it hangs over its letter, which is drawn after it.
  return piece.width && next.width ? next.x > piece.x && rise < em * 0.7 : gap > -em && rise < em;
}

/** Pieces that stand from left to right, in the order a right-to-left line is read. A left-to-right phrase and a
 *  number in it keep their own order. `turn`: a bracket is listed as it looks, which faces the other way. */
function rightToLeft(pieces: PdfPiece[], turn: boolean): PdfPiece[] {
  const is = (index: number, ...kinds: PdfPiece["kind"][]) => index < pieces.length && kinds.includes(pieces[index]!.kind);
  const words: PdfPiece[][] = [];
  // Where the next right-to-left piece stands, and whether a left-to-right word comes before it.
  let stop = 0;
  let phrase = false;
  // In the font of its digits, a sign in a piece of its own is one that right-to-left order has moved.
  const isSign = (sign: number, digits: number, signs: RegExp) =>
    Math.max(sign, digits) < stop &&
    signs.test(pieces[sign]!.str) &&
    WHOLE_NUMBER.test(pieces[digits]!.str) &&
    pieces[sign]!.font !== pieces[digits]!.font;
  for (let start = 0, end = 0; start < pieces.length; start = end) {
    if (start >= stop) {
      phrase = false;
      for (stop = start; is(stop, "ltr", "number", "other"); stop++) phrase ||= is(stop, "ltr");
    }
    const piece = pieces[start]!;
    end = start + 1;
    if (phrase && !is(start, "other")) for (end = stop; is(end - 1, "other"); ) end--;
    else {
      const first = isSign(start, end, /^[\u2212±∓#\p{Sc}]$/u) ? end : start;
      if (is(first, "number")) {
        // One number can be drawn in several pieces.
        for (let next = (end = first + 1); next < stop; end = ++next) {
          if (/^[.,:/\u2044\u066b\u066c]$/.test(pieces[next]!.str) || isSign(next, next - 1, /^[\u2212⁺⁻₊₋°′″]$/)) next++;
          if (!is(next, "number")) break;
        }
        if (isSign(end, end - 1, /^[%٪‰‱°′″‴\p{Sc}]$/u)) end++;
      }
    }
    if (end === start + 1 && (is(start, "other") || (is(start, "number") && piece.dir === "ltr"))) {
      const parts = piece.str.match(NUMBER_OR_CHAR) ?? [];
      const str = parts.map((part) => (turn && MIRRORED[MIRRORED.indexOf(part) ^ 1]) || part).reverse().join("");
      words.push([{ ...piece, str }]);
    } else words.push(pieces.slice(start, end));
  }
  return words.reverse().flat();
}

/** Chrome, InDesign and others draw a right-to-left line from left to right, piece by piece. pdf.js turns the
 *  letters inside each piece around but lists the pieces as they are drawn. */
function pdfReadingOrder(page: PdfTextItem[]): PdfTextItem[] {
  const all = page.map(({ str }) => str).join("");
  const letters = all.match(RTL_TEXT)?.length ?? 0;
  if (!letters) return page;
  const rtlPage = letters * 2 > (all.match(LETTER)?.length ?? 0);
  // Justified words can stand as far apart as the columns of a table, which a line without right-to-left words gives away.
  // Words further apart than that are no row: a page number and a date in two corners.
  const lines: PdfPiece[][] = [[]];
  for (const item of page) {
    if (item.str.trim()) lines.at(-1)!.push(pdfPiece(item));
    if (item.hasEOL) lines.push([]);
  }
  const isColumn = (word: PdfPiece, next?: PdfPiece) => next && !drawnAfter(word, next, 0.75) && drawnAfter(word, next, 12);
  const table = lines.some((line) => line.every(({ kind }) => kind !== "rtl") && line.some((word, i) => isColumn(word, line[i + 1])));
  const reach = rtlPage && !table ? 4 : 0.75;
  // Runs drawn from left to right, each from its first word to its last, and between them the gaps and line ends.
  const runs: PdfPiece[][] = [];
  // Cells of a left-to-right row: a number at the right end of one is the next cell, not the start of its text.
  const cells = new Set<PdfPiece[]>();
  let last: PdfPiece | undefined;
  let before: PdfPiece | undefined;
  let gap: PdfPiece[] = [];
  for (const item of page) {
    const piece = pdfPiece(item);
    if (item.str.trim()) {
      if (!rtlPage && last) {
        // Right-to-left text has the space before its comma as drawn, so this comma parts two items of a list.
        if (last.kind === "other" && /[,;]\s+$/.test([last, ...gap].map(({ str }) => str).join(""))) last.kind = "ltr";
        // Words drawn from right to left: the last one is not beside what stands past the one before it.
        if (before && last.x + last.width < before.x + last.height * 0.1 && before.x < piece.x) last = undefined;
      }
      const run = last && drawnAfter(last, piece, reach) ? runs.at(-1)! : [];
      if (!run.length) {
        before = last;
        if (!rtlPage && last?.kind === "ltr") cells.add(run);
      }
      const mark = run.at(-1);
      if (!run.length) runs.push(gap, run);
      else if (mark?.kind !== "mark" || piece.kind === "mark") run.push(...gap);
      // A gap between a mark and its letter is a space only if the mark is listed with one. It comes before both.
      else if (mark.str !== mark.str.trim()) run.splice(-1, 1, ...gap, { ...mark, str: mark.str.trim() });
      run.push(piece);
      gap = [];
      if (piece.kind !== "mark" || !last || last.kind === "mark") last = piece;
    } else gap.push(piece);
    if (item.hasEOL) {
      gap.push({ ...piece, str: "", hasEOL: true });
      last = before = undefined;
    }
  }
  runs.push(gap);
  const edges = runs.flatMap((run) => (run[0]?.str.trim() ? [[run[0].x, run.at(-1)!.x + run.at(-1)!.width] as const] : []));
  const left = Math.min(...edges.map(([start]) => start));
  const right = Math.max(...edges.map(([, end]) => end));
  // A left-to-right line on a right-to-left page has mostly left-to-right letters and starts where others start.
  const isLtrLine = (run: PdfPiece[]) => {
    const line = run.map(({ str }) => str).join("");
    if ((line.match(RTL_TEXT)?.length ?? 0) * 2 >= (line.match(LETTER)?.length ?? 0)) return false;
    const start = run[0]!.x;
    const end = run.at(-1)!.x + run.at(-1)!.width;
    const starts = edges.filter(([x]) => Math.abs(x - start) < 1).length;
    const ends = edges.filter(([, x]) => Math.abs(x - end) < 1).length;
    return starts === ends ? start - left + run[0]!.height < right - end : starts > ends;
  };
  const read = (turn: boolean) =>
    runs.flatMap((run) => {
      const whole = (!cells.has(run) && run.every((piece) => piece.kind !== "ltr")) || (rtlPage && !isLtrLine(run));
      const pieces: PdfPiece[] = [];
      for (let start = 0, end = 0; start < run.length; start = end) {
        end = whole ? run.length : start + 1;
        for (let i = end; run[start]!.kind === "rtl" && i < run.length && run[i]!.kind !== "ltr"; i++) {
          if (run[i]!.kind === "rtl") end = i + 1;
        }
        const part = run.slice(start, end);
        const words = part.filter(({ str, kind }) => str.trim() && kind !== "mark");
        const turned = words.length > 1 && words.some(({ kind }) => kind === "rtl");
        pieces.push(...(turned ? rightToLeft(part, turn) : part));
      }
      return pieces;
    });
  // Some files list a bracket as it looks on the page, others as it was typed. It faces the words it holds.
  const facing = (pieces: PdfPiece[]) =>
    pieces
      .map(({ str, hasEOL }) => str + (hasEOL ? "\n" : ""))
      .join("")
      .match(/(?<![\p{L}\p{N}])[([{<«‹]\S|\S[)\]}>»›](?![\p{L}\p{N}])/gu)?.length ?? 0;
  const [plain, turned] = [read(false), read(true)];
  return facing(plain) > facing(turned) ? plain : turned;
}

/** A printed line as a row of a ruled table: each piece of its text in the cell whose four rules enclose it.
 *  Null unless every piece sits in such a cell and the cells share one rule above and one below. */
function pdfTableRow(line: PdfTextItem[], { upright, flat }: PdfRules): Omit<PdfRow, "line"> | null {
  const words = line.filter((item) => item.str.trim());
  const em = Math.max(0, ...words.map((item) => item.height));
  if (!em || words.some((item) => item.dir !== "ltr" || !item.forward)) return null;
  const y = words[0]!.y;
  const bounds: number[] = [];
  // A rule shorter than the type is a glyph's stem or a tick mark, not the side of a cell.
  for (const { at } of upright.filter((rule) => rule.from <= y && y <= rule.to && rule.to - rule.from >= em)) {
    if (!bounds.length || at - bounds.at(-1)! > PDF_RULE_NEAR) bounds.push(at);
  }
  const cells = bounds.slice(1).map(() => "");
  let last = -1;
  let between = "";
  for (const item of line) {
    if (!item.str.trim()) {
      between += item.str;
      continue;
    }
    // Placed before neighbours are joined: in a tight table the gap across a rule is no wider than a space.
    const slot = bounds.filter((x) => x <= item.x).length - 1;
    if (slot < 0 || slot >= cells.length || item.x + item.width > bounds[slot + 1]!) return null;
    cells[slot] += (slot === last ? between : " ") + item.str;
    last = slot;
    between = "";
  }
  const below = flat.findIndex((rule) => rule.at >= y);
  const above = flat.findIndex((rule) => rule.at > y);
  const enclosure = (i: number): [number, number] => {
    const across = (rule: PdfRule) =>
      rule.from <= bounds[i]! + PDF_RULE_NEAR && rule.to >= bounds[i + 1]! - PDF_RULE_NEAR;
    // Walk out from the line to the nearest rule across the cell: a whole-page scan per cell freezes a dense sheet.
    let down = (below < 0 ? flat.length : below) - 1;
    while (down >= 0 && !across(flat[down]!)) down--;
    let up = above < 0 ? flat.length : above;
    while (up < flat.length && !across(flat[up]!)) up++;
    return [flat[down]?.at ?? -Infinity, flat[up]?.at ?? Infinity];
  };
  let first = cells.findIndex(Boolean);
  if (first < 0) return null;
  let end = first + 1;
  const [bottom, top] = enclosure(first);
  if (!Number.isFinite(bottom + top)) return null;
  // Walk from the text to the table sides, not to unrelated uprights elsewhere on the page.
  for (const step of [-1, 1]) {
    for (let i = step < 0 ? first - 1 : end; i >= 0 && i < cells.length; i += step) {
      const [under, over] = enclosure(i);
      if (under === -Infinity && over === Infinity) break;
      // A partially enclosed cell or one spanning rows makes the row ambiguous.
      if (Math.abs(under - bottom) > PDF_RULE_NEAR || Math.abs(over - top) > PDF_RULE_NEAR) return null;
      if (step < 0) first = i;
      else end = i + 1;
    }
  }
  if (end - first < 2 || cells.slice(end).some(Boolean)) return null;
  return {
    bounds: bounds.slice(first, end + 1),
    bottom,
    top,
    cells: cells.slice(first, end).map((text) => text.replace(/\s+/g, " ").trim()),
  };
}

/** The plain join of a page's items, except that each row of a ruled table with an empty cell, which the join
 *  would drop, becomes PDF_ROW_MARK and goes to `rows` with a tab per column. A table is rows stacked between the
 *  same upright rules, one with every cell filled. `listRules` runs only for a page with a line in two pieces. */
async function pdfPageText(
  page: PdfTextItem[],
  rows: string[],
  listRules: () => Promise<PdfRules | null>,
): Promise<string> {
  const lines: PdfTextItem[][] = [[]];
  for (const item of page) {
    lines.at(-1)!.push(item);
    if (item.hasEOL) lines.push([]);
  }
  const text = lines.map((line) => line.map(({ str, hasEOL }) => str + (hasEOL ? "\n" : "")).join(""));
  const words = lines.map((line) => line.filter((item) => item.str.trim()));
  const rules = words.some((line) => line.length > 1) ? await listRules() : null;
  if (!rules) return text.join("");
  const grid = lines
    .flatMap((line, index): PdfRow[] => {
      const row = pdfTableRow(line, rules);
      return row ? [{ ...row, line: index }] : [];
    })
    .sort((a, b) => b.top - a.top);
  const tabbed = new Map<number, string>();
  while (grid.length) {
    const table = [grid.shift()!];
    for (let i = 0; i < grid.length; i++) {
      const under = table.at(-1)!;
      if (nearPdfRules([...grid[i]!.bounds, grid[i]!.top], [...under.bounds, under.bottom])) {
        table.push(...grid.splice(i--, 1));
      }
    }
    const { bounds, top } = table[0]!;
    const { bottom } = table.at(-1)!;
    const held = new Set(table.map((row) => row.line));
    // Other text inside the outline leaves the rows uncertain: a merged cell's, or a second printed line between
    // the same rules, which may be a wrapped cell or another row with no rule over it.
    const stray = words.some(
      (line, index) =>
        !held.has(index) &&
        line.some(
          (item) => item.y > bottom && item.y < top && item.x < bounds.at(-1)! && item.x + item.width > bounds[0]!,
        ),
    );
    const full = table.filter((row) => row.cells.every(Boolean)).length;
    if (stray || !full || full === table.length) continue;
    for (const row of table) {
      text[row.line] = PDF_ROW_MARK + (lines[row.line]!.at(-1)?.hasEOL ? "\n" : "");
      tabbed.set(row.line, row.cells.join("\t"));
    }
  }
  // Each mark takes the row at the same place in `rows`, so rows go in the order their marks stand in the text.
  for (const line of [...tabbed.keys()].sort((a, b) => a - b)) rows.push(tabbed.get(line)!);
  return text.join("");
}

const withPageNumbers = (pages: string[]): string =>
  pages
    .map((text, index) => (text.trim() ? `## Page ${index + 1}\n\n${text}` : text))
    .join("\n\n");

const UNREAD_SCANS_NOTE = "[Some scanned pages could not be read, so their text is missing here.]";

export async function extractPdfAttachmentText(
  file: File,
  { password, onUnread }: { password?: string; onUnread?: (reason: string) => void } = {},
): Promise<string> {
  assertDocumentAttachmentSize(file, "PDF");
  const [{ getDocumentProxy, getResolvedPDFJS }, buffer] = await Promise.all([
    import("unpdf"),
    file.arrayBuffer().then((bytes) => new Uint8Array(bytes)),
  ]);
  const { cMapUrl, cMapPacked } = pdfDataOptions();
  const pdf = await getDocumentProxy(buffer, { cMapUrl, cMapPacked, ...(password ? { password } : {}) });
  let pages: string[];
  let tabled: string[] = [];
  const rows: string[] = [];
  let notes: string[] = [];
  let hasScannedPage = false;
  try {
    // Keep the text matrix: a 180° baseline still has dir="ltr", but its columns run toward decreasing x.
    const items = await Promise.all(Array.from({ length: pdf.numPages }, async (_, index) => {
      const page = await pdf.getPage(index + 1);
      const content = await page.getTextContent();
      return pdfReadingOrder(content.items.flatMap((item): PdfTextItem[] => {
        if (!("str" in item)) return [];
        const { str, fontName: font, width, height, dir, hasEOL, transform } = item;
        return [{ str, font, width, height, dir, hasEOL, x: transform[4]!, y: transform[5]!, forward: transform[0]! > 0 }];
      }));
    }));
    const text = items.map((page) =>
      page.map(({ str, hasEOL }) => str + (hasEOL ? "\n" : "")).join(""),
    );
    // getAnnotations re-reads the text under each link, so only forms call it
    const hasFields = await pdf.getFieldObjects().then(Boolean, () => false);
    const fields = await Promise.all(
      text.map(async (_, index) => {
        const annotations = hasFields
          ? await pdf
              .getPage(index + 1)
              .then((page) => page.getAnnotations())
              .catch(() => [])
          : [];
        return pdfFormFieldLines(annotations);
      }),
    );
    const withFields = (source: string[]) =>
      source.map((pageText, index) => [pageText, ...fields[index]!].filter(Boolean).join("\n"));
    pages = withFields(text);
    // A scan's header or footer sits in the top or bottom tenth; any body text, even a slide title, means typed.
    const candidates = await Promise.all(
      items.map(async (page, index) => {
        const { view, rotate } = await pdf.getPage(index + 1);
        // On a /Rotate 90 or 270 page the visual top and bottom are the x edges.
        const sideways = rotate % 180 === 90;
        const [low, high] = sideways ? [view[0]!, view[2]!] : [view[1]!, view[3]!];
        const margin = (high - low) * 0.1;
        const hasBody = page.some(
          (item) =>
            (sideways ? item.x : item.y) > low + margin &&
            (sideways ? item.x : item.y) < high - margin &&
            item.str.trim(),
        );
        return text[index]!.trim().length < SCANNED_PAGE_MAX_CHARS || !hasBody ? [index] : [];
      }),
    ).then((indexes) => indexes.flat());
    if (candidates.length) {
      const { OPS } = await getResolvedPDFJS();
      // Sequential, stopping at the first: listing a page's operators decodes its images.
      for (const index of candidates) {
        const page = await pdf.getPage(index + 1);
        hasScannedPage = await page
          .getOperatorList()
          .then(
            ({ fnArray, argsArray }) =>
              paintsPageImage(OPS, fnArray, argsArray, page.view, text[index]!.trim() ? 0.5 : 0),
            () => false,
          );
        if (hasScannedPage) break;
      }
    }
    // A scan goes to the server reader whole, so its tables are not looked for.
    if (!hasScannedPage) {
      const marked: string[] = [];
      // One page at a time: listing a page's operators decodes its images.
      for (const [index, page] of items.entries()) {
        const listRules = async () => {
          const [{ OPS }, proxy] = await Promise.all([getResolvedPDFJS(), pdf.getPage(index + 1)]);
          const { fnArray, argsArray } = await proxy.getOperatorList();
          // Else the page holds its decoded images until the document closes.
          proxy.cleanup();
          return pdfRules(OPS, fnArray, argsArray);
        };
        marked.push(await pdfPageText(page, rows, () => listRules().catch(() => null)));
      }
      tabled = withFields(marked);
    }
    notes = (
      await Promise.all(
        (await pdfNotePages(pdf, items.length)).map((index) =>
          pdf
            .getPage(index + 1)
            .then((page) => page.getAnnotations())
            .then((annotations) => pdfNoteLines(annotations, index + 1))
            .catch(() => []),
        ),
      )
    ).flat();
  } finally {
    await pdf.destroy();
  }
  const withNotes = (body: string) => [body, notes.join("\n")].filter(Boolean).join("\n\n");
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
  const parts = rows.length ? normalizeExtractedText(withPageNumbers(tabled)).split(PDF_ROW_MARK) : [];
  // A NUL of the file's own would shift every row after it, so such a file keeps the plain join.
  const text =
    parts.length === rows.length + 1
      ? parts.map((part, index) => part + (rows[index] ?? "")).join("")
      : normalizeExtractedText(withPageNumbers(pages));
  return withNotes(unreadScans && text ? `${text}\n\n${UNREAD_SCANS_NOTE}` : text);
}

// A text attachment's limit, in UTF-8 bytes. Cells are not capped, so the total must be.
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
): Promise<string> {
  assertDocumentAttachmentSize(file, label);
  const [{ MAX_SHEET_COLUMNS, MAX_SHEET_ROWS, readPptx, readXlsx }, buffer] = await Promise.all([
    import("@/components/file-viewer/office"),
    file.arrayBuffer(),
  ]);
  const bytes = new Uint8Array(buffer);
  const budget = textBudget(MAX_OFFICE_TEXT_BYTES);
  const parts: string[] = [];
  if (label === "PPTX") {
    const deck = readPptx(bytes, { images: false, notes: true, keepHidden: true });
    for (const slide of deck.slides) {
      if (budget.cut) break;
      const lines = [budget.take(`Slide ${slide.number}`)];
      for (const box of slide.boxes) {
        for (const p of box.paragraphs ?? []) lines.push(budget.take(p.text));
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
    for (const sheet of readXlsx(bytes, undefined, { keepHidden: true })) {
      if (budget.cut) break;
      const lines = [budget.take(`Sheet: ${sheet.name}`)];
      for (const row of sheet.rows) {
        if (!row || budget.cut) continue;
        const line = Array.from(row, (cell) => budget.take(cell?.text ?? "")).join("\t").trimEnd();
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

const DOCX_COMMENT_EDGE_RE = /<(?:[\w.-]+:)?commentRange(Start|End)\b[^>]*?\bid\s*=\s*["'](\d+)["'][^>]*>/g;
const DOCX_TEXT_RE = /<(?:[\w.-]+:)?t(?:\s[^>]*)?>([^<]*)<|<\/(?:[\w.-]+:)?p>/g;

function docxCommentLines(entries: Record<string, Uint8Array>): string[] {
  const comments = entries["word/comments.xml"];
  if (!comments) return [];
  const doc = new DOMParser().parseFromString(strFromU8(comments), "application/xml");
  const ns = doc.documentElement?.namespaceURI ?? "";
  if (!WORDPROCESSINGML_NAMESPACES.has(ns)) return [];
  const main = entries[DOCX_MAIN_DOCUMENT_FALLBACK];
  const xml = main ? strFromU8(main) : "";
  const ranges = new Map<string, { from: number; to: number }>();
  for (const edge of xml.matchAll(DOCX_COMMENT_EDGE_RE)) {
    const [tag, side, id] = edge as unknown as [string, string, string];
    if (side === "Start") ranges.set(id, { from: edge.index + tag.length, to: 0 });
    else if (ranges.has(id)) ranges.get(id)!.to = edge.index;
  }
  return Array.from(doc.getElementsByTagNameNS(ns, "comment")).flatMap((comment) => {
    const text = docxNoteText(comment, ns).replace(/\s+/g, " ").trim();
    if (!text) return [];
    const { from, to } = ranges.get(comment.getAttributeNS(ns, "id") ?? "") ?? { from: 0, to: 0 };
    let on = "";
    for (const [, words] of xml.slice(from, Math.max(from, to)).matchAll(DOCX_TEXT_RE)) {
      on += words ?? " ";
      if (on.length > MAX_COMMENTED_CHARS) break;
    }
    const quote = decodeXmlEntities(on).replace(/\s+/g, " ").trim();
    return [commentLine("Comment", comment.getAttributeNS(ns, "author")?.trim() ?? "", quote, text)];
  });
}

export async function extractDocxAttachmentText(file: File): Promise<string> {
  assertDocumentAttachmentSize(file, "DOCX");
  const [{ mammoth, writeDocxSymbolParts, writeDocxSymbols }, buffer] = await Promise.all([
    import("./docx-reader"),
    file.arrayBuffer(),
  ]);
  const unpacked = unpackDocxEntries(file.name, new Uint8Array(buffer));
  assertDocxPartSizes(file.name, unpacked);
  const comments = docxCommentLines(unpacked.entries);
  const withComments = (text: string) =>
    comments.length > 0 ? `${text.trimEnd()}\n\nComments\n${comments.join("\n")}` : text;
  let parts: Record<string, Uint8Array> | null = repackedDocxParts(unpacked.entries);
  if (!parts) {
    const repacked = zipSync(unpacked.entries, { level: 0 });
    const marked = markDocxNotes(writeDocxSuperscripts(linearizeDocxMath(unwrapDocxRuns(writeDocxSymbols(repacked, MAX_OPEN_DOCUMENT_XML_BYTES)))));
    const { value } = await mammoth.extractRawText({
      arrayBuffer: toArrayBuffer(writeDocxTableRows(writeDocxBreaksAndCheckboxes(writeDocxListNumbers(marked.archive)))),
    });
    return withComments(marked.label(value));
  }
  // Each rewrite reads the parts the one before it left, as it would from the rezipped archive.
  const select: DocxPartSelect = (keep) => {
    const picked: Record<string, Uint8Array> = {};
    for (const [name, bytes] of Object.entries(parts!)) {
      if (keep(name, bytes.length)) picked[name] = bytes;
    }
    return picked;
  };
  const apply = (rewritten: Record<string, Uint8Array> | null) => {
    if (rewritten) parts = { ...parts, ...rewritten };
  };
  apply(writeDocxSymbolParts(select, MAX_OPEN_DOCUMENT_XML_BYTES));
  apply(unwrapDocxRunParts(select));
  apply(linearizeDocxMathParts(select));
  apply(writeDocxSuperscriptParts(select));
  const marked = markDocxNoteParts(select);
  apply(marked.rewritten);
  apply(writeDocxListNumberParts(select));
  apply(writeDocxBreakAndCheckboxParts(select));
  apply(writeDocxTableRowParts(select));
  const { value } = await mammoth.extractRawText({
    arrayBuffer: toArrayBuffer(zipSync(parts, { level: 0 })),
  });
  return withComments(marked.label(value));
}

const HTML_PRESCAN_BYTES = 1024;
// Comment or whole tag, quotes included; an unterminated tag ends the scan, as in browsers.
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
  // Stale meta after a UTF-8 re-save; short CJK can be valid in both, and ISO-2022-JP is 7-bit.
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

export function extractHtmlAttachmentText(html: string): string {
  const doc = new DOMParser().parseFromString(html, "text/html");
  for (const el of doc.querySelectorAll("script, style, noscript, template")) {
    el.remove();
  }
  const preformatted: string[] = [];
  return normalizeExtractedText(collectHtmlBlockText(doc.body, preformatted))
    .split("\u0000")
    .map((text, index) => text + (preformatted[index] ?? ""))
    .join("");
}

/** preserves breaks because `textContent` omits block and `<br>` boundaries. */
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
    // preformatted code keeps its line breaks on the fallback path.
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

/** collapses extractor spacing while keeping source line breaks. */
function normalizeExtractedText(text: string): string {
  return text
    .replace(/[^\S\n]+/g, " ")
    .replace(/ ?\n ?/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

// reads what the matching adapter would send, except html, which previews as raw markup
export async function readAttachmentText(
  file: File,
  name: string,
  contentType: string | undefined,
): Promise<AttachmentText> {
  // Before text, which claims a .mht sent as message/rfc822; a large .odt/.ods reuses its server read.
  if (
    isServerDocumentAttachmentName(name) ||
    (file.size > MAX_OPEN_DOCUMENT_ARCHIVE_BYTES && isOpenDocumentAttachment(name, contentType)) ||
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
      text: await extractPdfAttachmentText(file),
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
  // raw markup, not the extraction; kept before opendocument to match the adapters
  if (isHtmlAttachment(name, contentType)) {
    return { label: null, ...(await readBoundedHtml(file)) };
  }
  if (isOpenDocumentAttachment(name, contentType)) {
    const { label, text } = await readOpenDocumentAttachmentContent(
      file,
      name,
      contentType ?? "",
    );
    return { label, text, truncated: false };
  }
  if (isRtfAttachment(name, contentType)) {
    const { label, text } = await readRtfAttachmentContent(file, name);
    return { label, text, truncated: false };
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

// Formats that declare their encoding beyond the first bytes (gettext, mail, vCard).
const DECLARES_ITS_CHARSET_RE = /\.(?:po|pot|eml|mbox|vcf)$/i;

async function readBoundedText(
  file: File,
): Promise<{ text: string; truncated: boolean }> {
  const truncated = file.size > MAX_PREVIEW_TEXT_BYTES;
  const slice = truncated ? file.slice(0, MAX_PREVIEW_TEXT_BYTES) : file;
  // Strict decoding only for files the text adapter owns; a preview may not be stricter than the
  // adapter that accepted the file.
  if (!isTextAttachmentName(file.name)) {
    return { text: await slice.text(), truncated };
  }
  const bytes = new Uint8Array(await slice.arrayBuffer());
  // The declaration can sit past the preview slice, so only these formats pay for a full read.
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

// A sent attachment keeps only the text its adapter produced, so the preview unwraps the
// adapter's header rather than showing it. The stored payload has no size limit, so the
// wrapper is matched on a prefix and only the capped body is copied out.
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

/** The shiki language a plain-text attachment previews as, or null for prose. Only the
 *  filename decides; text pulled out of a PDF or DOCX is prose whatever the document was
 *  called, so callers pass the extracted label instead. */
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
