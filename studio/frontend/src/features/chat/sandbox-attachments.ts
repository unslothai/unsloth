// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { attachmentOriginal } from "./attachment-originals";
import { isToolOnlyAttachmentName } from "./open-document-accept";
import { isTextAttachmentName } from "./text-attachment-accept";
import { parseAnnotationsContent } from "./utils/document-annotations";
import { isPlacedIn, type ProjectPlace, splitProjectPath } from "./utils/project-files";

const NAME_BYTES = 80;
const encoder = new TextEncoder();
const utf8Length = (text: string) => encoder.encode(text).length;

/** Must match sandbox_attachment_path in core/inference/tools.py. */
export function sandboxAttachmentPath(sha256: string, name: string): string {
  let base =
    name
      // eslint-disable-next-line no-control-regex
      .replace(/[\x00-\x1f\x7f/\\:*?"<>|]/g, "_")
      .replace(/^[ .]+|[ .]+$/g, "") || "attachment";
  if (utf8Length(base) > NAME_BYTES) {
    const dot = base.lastIndexOf(".");
    const stem = dot > 0 ? base.slice(0, dot) : base;
    let ext = dot > 0 ? base.slice(dot) : "";
    if (utf8Length(ext) > 16) ext = "";
    let room = NAME_BYTES - utf8Length(ext);
    let kept = "";
    for (const char of stem) {
      room -= utf8Length(char);
      if (room < 0) break;
      kept += char;
    }
    base = (kept.replace(/[ .]+$/, "") || "attachment") + ext;
  }
  if (/^(?:CON|PRN|AUX|NUL|COM\d|LPT\d)$/i.test(base.split(".", 1)[0].trimEnd())) {
    base = `_${base}`;
  }
  return `.unsloth_attachments/${sha256.slice(0, 12)}/${base}`;
}

const MAX_SANDBOX_ATTACHMENTS = 64;

type Attachment = { name?: string; content?: readonly unknown[]; projectPlace?: ProjectPlace };

export function toolOnlyPlaceholder(name: string): string {
  return `[${name}: only the python tool can read this file]`;
}

function isToolOnlyPlaceholder(content: readonly unknown[], name: string): boolean {
  return content.some((part) => (part as { text?: unknown } | null)?.text === toolOnlyPlaceholder(name));
}

export function lacksPythonCopy(attachment: { name: string; content: readonly unknown[] }, pythonEnabled: boolean, temporary: boolean): boolean {
  return isToolOnlyPlaceholder(attachment.content, attachment.name) && (!pythonEnabled || (!temporary && !attachmentOriginal(attachment)));
}

function hasInlineText(content: readonly unknown[]): boolean {
  return content.some((part) => {
    const text = (part as { text?: unknown } | null)?.text;
    return typeof text === "string" && text.startsWith("<attachment name=");
  });
}

function sandboxCopy(attachment: unknown): { sha256: string; path: string } | null {
  const original = attachmentOriginal(attachment);
  if (!original || !/^[0-9a-f]{64}$/.test(original.sha256)) return null;
  const name = (attachment as Attachment).name ?? "";
  return { sha256: original.sha256, path: sandboxAttachmentPath(original.sha256, name) };
}

/** `above`: for marks, whose requests stand above the note. */
function editHint({ sessionId, file, edits }: ProjectPlace, above = false): string {
  // Told to "edit" a .docx, small models write plain text over it. Told only how to change it, they also save a new version over it.
  const verb = isTextAttachmentName(file) || /\.x?html?$/i.test(file) ? "edit" : "save your change to";
  const change = `${verb} ${JSON.stringify(file)}${sessionId.startsWith("project-") ? " in the project" : ""}`;
  if (!edits && !above) return `; only when the user asks to change this file, ${change}; a new version gets its own file`;
  // Small models take "Edit <file>: <question>" for a change.
  const label = edits ? `; ${JSON.stringify(edits.trim())} only says which file is meant` : "";
  const [question, order] = above
    ? ["a question or a wish for ideas above", "a request above tells you to change something"]
    : ["a question or a wish for ideas", "the user tells you to change this file"];
  return `${label}; answer ${question}, such as "how about ...?", "what if ...?", "how would this sound ...?", "could this be shorter?" or "suggest ...", with a suggestion and without changing the file; only when ${order}, such as "shorten this", "translate this" or "can you make this ...?", ${change}; when in doubt, as with "could this be shorter", only answer; a second version gets its own file${above ? '; now handle each "request" above' : ""}`;
}

function savedNote(name: string, file: string, edit: string): string {
  const reader = sandboxReader(file);
  return `[${name} is saved at ${file} in the python tool's working directory${reader ? `; open it with ${reader}, where path = ${JSON.stringify(file)}` : ""}${edit}]`;
}

function withMarkedFile(attachment: unknown, sessionId?: string): unknown {
  const { content = [], projectPlace } = attachment as Attachment;
  if (!projectPlace || !isPlacedIn(projectPlace, sessionId)) return attachment;
  const marks = parseAnnotationsContent((content[0] as { text?: string } | undefined)?.text);
  if (!marks) return attachment;
  // Above the marks, small models often only sum up what is asked.
  const note = { type: "text", text: savedNote(marks.file, projectPlace.file, editHint(projectPlace, true)) };
  return { ...(attachment as object), content: [...content, note], projectPlace: undefined };
}

// Small models change whichever file has the path they read. Only what Studio wrote is changed: the user can mean this folder.
function withNames(text: string, places: readonly ProjectPlace[]): string {
  // The last pick first, so the others keep their position.
  for (const { file, at = -1 } of [...places].sort((a, b) => (b.at ?? -1) - (a.at ?? -1))) {
    const after = text.slice(at + file.length);
    if (at >= 0 && text.startsWith(file, at) && !/^\.?[\w/\\-]/.test(after)) text = text.slice(0, at) + splitProjectPath(file).name + after;
  }
  for (const { file, edits = "" } of places) {
    const prompt = edits.trim();
    if (!prompt) continue;
    const label = prompt.replace(file, () => splitProjectPath(file).name);
    text = text.replaceAll(prompt, (match, at: number) =>
      at === 0 || text.slice(at - 2, at) === "\n\n" ? label : match,
    );
  }
  return text;
}

function withoutPathsElsewhere(content: readonly unknown[], attachments: readonly unknown[], sessionId?: string): unknown[] | null {
  const places = attachments.flatMap((attachment) => (attachment as Attachment).projectPlace ?? []);
  if (!places.length) return null;
  const here = new Set(places.filter((place) => isPlacedIn(place, sessionId)).map(({ file }) => file));
  const elsewhere = places.filter(({ file }) => !here.has(file));
  if (elsewhere.length === 0) return null;
  return content.map((part) => {
    const { text } = part as { text?: unknown };
    return typeof text === "string" ? { ...(part as object), text: withNames(text, elsewhere) } : part;
  });
}

export function withSandboxAttachmentPaths<
  M extends { attachments?: readonly unknown[]; content?: readonly unknown[] },
>(messages: readonly M[], sessionId?: string) {
  const latest = new Map<string, string>();
  for (const message of messages) {
    for (const attachment of message.attachments ?? []) {
      const copy = sandboxCopy(attachment);
      if (!copy) continue;
      latest.delete(copy.path);
      latest.set(copy.path, copy.sha256);
    }
  }
  const carried = new Map([...latest].slice(-MAX_SANDBOX_ATTACHMENTS));
  const sandboxAttachments = [...carried].map(([path, sha256]) => ({
    sha256,
    name: path.slice(path.lastIndexOf("/") + 1),
  }));
  const annotated = messages.map((message) => {
    if (!message.attachments?.length) return message;
    let changed = false;
    const attachments = message.attachments.map((given) => {
      const attachment = withMarkedFile(given, sessionId);
      if (attachment !== given) changed = true;
      const copy = sandboxCopy(attachment);
      if (!copy || !carried.has(copy.path)) return attachment;
      changed = true;
      const { name = "", content = [], projectPlace } = attachment as Attachment;
      const own = projectPlace && isPlacedIn(projectPlace, sessionId) ? projectPlace : null;
      const edit = own ? editHint(own) : "";
      // The sandbox copy misses the last change, so read the file being changed.
      const file = own?.file ?? copy.path;
      const reader = sandboxReader(file);
      const path = JSON.stringify(file);
      const textless =
        isToolOnlyPlaceholder(content, name) || (isToolOnlyAttachmentName(name) && !hasInlineText(content));
      const note = textless
        ? savedNote(name, file, edit)
        : `[${name}: its text is below, so answer from it. For calculations, the python tool has the file at path = ${path}${reader ? `; ${reader}` : ""}${edit}]`;
      return {
        ...(attachment as object),
        content: [{ type: "text", text: note }, ...content],
      };
    });
    const content = withoutPathsElsewhere(message.content ?? [], message.attachments, sessionId);
    return changed || content ? ({ ...message, attachments, ...(content && { content }) } as M) : message;
  });
  return { messages: annotated, sandboxAttachments };
}

const READERS: ReadonlyArray<readonly [string, string]> = [
  [".csv", "pandas.read_csv(path)"],
  [".tsv", 'pandas.read_csv(path, sep="\\t")'],
  [".jsonl,.ndjson", "pandas.read_json(path, lines=True)"],
  [".json", "json.load(open(path))"],
  [".docx", "docx.Document(path)"],
  [
    ".pdf,.pptx,.pptm,.ppsx,.potx,.potm,.ppsm,.docm,.dotx,.dotm,.epub,.mobi,.fb2,.cbz,.xps,.oxps",
    "fitz.open(path)",
  ],
  [".odp,.odg", 'zipfile.ZipFile(path).read("content.xml")'],
  [".zip,.jar,.whl,.apk,.kmz,.3mf,.vsdx", "zipfile.ZipFile(path)"],
  [".tar,.tar.gz,.tgz,.tar.bz2,.tbz2,.tbz,.tar.xz,.txz", "tarfile.open(path)"],
  [".gz", "gzip.open(path)"],
  [".bz2", "bz2.open(path)"],
  [".xz,.lzma", "lzma.open(path)"],
  [".parquet", "pandas.read_parquet(path)"],
  [".feather", "pandas.read_feather(path)"],
  [".arrow", "pyarrow.ipc.open_file(path).read_all()"],
  [".orc", "pyarrow.orc.read_table(path)"],
  // `path` stays a variable: the sandbox scanner treats a literal in .connect() as a host.
  [".sqlite,.sqlite3,.db,.gpkg,.mbtiles", "sqlite3.connect(path)"],
  [".duckdb", "duckdb.connect(path, read_only=True)"],
  [".npy,.npz", "numpy.load(path)"],
  [".dta", "pandas.read_stata(path)"],
  [".sas7bdat", "pandas.read_sas(path)"],
  [".xpt", 'pandas.read_sas(path, format="xport")'],
  [".mat", "scipy.io.loadmat(path)"],
  [".safetensors", 'safetensors.safe_open(path, framework="numpy")'],
  [".stl,.ply,.glb", 'open(path, "rb").read()'],
  [".ttf,.otf,.woff", "fontTools.ttLib.TTFont(path)"],
  [".ttc", "fontTools.ttLib.TTCollection(path)"],
  [
    ".psd,.ico,.icns,.cur,.tga,.dds,.pcx,.ppm,.pgm,.pbm,.pnm,.qoi,.jp2,.j2k,.xbm,.xpm,.sgi,.fits",
    "PIL.Image.open(path)",
  ],
];

export function sandboxReader(name: string): string | null {
  const lower = name.toLowerCase();
  const reader = READERS.find(([extensions]) =>
    extensions.split(",").some((extension) => lower.endsWith(extension)),
  );
  return reader ? reader[1] : null;
}
