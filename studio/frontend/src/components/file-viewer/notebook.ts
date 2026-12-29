// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type NotebookOutput =
  | { kind: "text"; text: string; error?: boolean }
  | { kind: "markdown"; text: string }
  | { kind: "image"; src: string }
  | { kind: "html"; html: string; text: string };

export type NotebookCell = {
  kind: "code" | "markdown" | "raw";
  source: string;
  pictures?: Record<string, string>;
  count?: number;
  outputs: NotebookOutput[];
};

export type Notebook = { language: string; cells: NotebookCell[]; truncated: boolean };

const MAX_CELLS = 2_000;
const MAX_TEXT = 200_000;
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/gif", "image/webp"];

type Json = Record<string, unknown>;

const object = (value: unknown): Json =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Json) : {};
const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

function joined(value: unknown): string {
  if (typeof value === "string") return value;
  return list(value).filter((line) => typeof line === "string").join("");
}

export const cut = (text: string) => (text.length > MAX_TEXT ? `${text.slice(0, MAX_TEXT)}…` : text);

// biome-ignore lint/suspicious/noControlCharactersInRegex: terminal colour and cursor codes
const TERMINAL_CODES = /\u001b\[[0-9;?]*[ -/]*[@-~]|\u001b\][^\u0007\u001b]*(?:\u0007|\u001b\\)/g;

export function terminalText(value: string): string {
  return value
    .replace(TERMINAL_CODES, "")
    .replace(/\r+\n/g, "\n")
    .replace(/^.*\r(?!\n)(?=.)/gm, "");
}

function picture(type: string, value: unknown): NotebookOutput | null {
  const body = joined(value).trim();
  if (!body) return null;
  if (type === "image/svg+xml") return { kind: "image", src: `data:${type};charset=utf-8,${encodeURIComponent(body)}` };
  const base64 = body.replace(/\s+/g, "");
  return /^[A-Za-z0-9+/]+=*$/.test(base64) ? { kind: "image", src: `data:${type};base64,${base64}` } : null;
}

function showsWithoutScripts(html: string): boolean {
  const still = html.replace(/<(script|style|noscript)\b[\s\S]*?(<\/\1\s*>|$)|<!--[\s\S]*?-->/gi, "");
  return /<(img|svg|video|audio|table|hr)\b/i.test(still) || still.replace(/<[^>]*>|&nbsp;|\s+/g, "") !== "";
}

function result(data: Json): NotebookOutput | null {
  for (const type of [...IMAGE_TYPES, "image/svg+xml"]) {
    const shown = picture(type, data[type]);
    if (shown) return shown;
  }
  const text = cut(terminalText(joined(data["text/plain"])));
  const html = joined(data["text/html"]);
  if (html && showsWithoutScripts(html)) return { kind: "html", html, text };
  const markdown = joined(data["text/markdown"]) || joined(data["text/latex"]);
  if (markdown) return { kind: "markdown", text: cut(markdown) };
  if (text) return { kind: "text", text };
  const json = data["application/json"];
  return json === undefined ? null : { kind: "text", text: cut(JSON.stringify(json, null, 2)) };
}

const OLD_FORMS: Record<string, string> = {
  png: "image/png",
  jpeg: "image/jpeg",
  svg: "image/svg+xml",
  html: "text/html",
  latex: "text/latex",
  text: "text/plain",
};

function readOutputs(value: unknown): NotebookOutput[] {
  const outputs: NotebookOutput[] = [];
  let stream = "";
  for (const entry of list(value)) {
    const output = object(entry);
    const type = output.output_type;
    if (type === "stream") {
      const name = String(output.name ?? output.stream ?? "stdout");
      const last = outputs[outputs.length - 1];
      const text = joined(output.text);
      if (stream === name && last?.kind === "text") last.text += text;
      else outputs.push({ kind: "text", text });
      stream = name;
      continue;
    }
    stream = "";
    if (type === "error" || type === "pyerr") {
      const trace = terminalText(list(output.traceback).filter((line) => typeof line === "string").join("\n"));
      const text = trace.trim() || [output.ename, output.evalue].filter(Boolean).join(": ");
      outputs.push({ kind: "text", text: cut(text), error: true });
      continue;
    }
    const forms = output.data
      ? object(output.data)
      : Object.fromEntries(Object.entries(OLD_FORMS).flatMap(([key, form]) => (output[key] ? [[form, output[key]]] : [])));
    const shown = result(forms);
    if (shown) outputs.push(shown);
  }
  return outputs.flatMap((output) => {
    if (output.kind !== "text" || output.error) return [output];
    const text = cut(terminalText(output.text)).replace(/\n+$/, "");
    return text ? [{ ...output, text }] : [];
  });
}

const PICTURE_URL = "/notebook-picture/";

function withAttachments(source: string, attachments: Json): Pick<NotebookCell, "source" | "pictures"> {
  const pictures: Record<string, string> = {};
  const urlOf = (name: string): string | null => {
    let key = name;
    try {
      key = decodeURIComponent(name);
    } catch {
      key = name;
    }
    const forms = object(attachments[key] ?? attachments[name]);
    for (const type of IMAGE_TYPES) {
      const shown = picture(type, forms[type]);
      if (shown?.kind !== "image") continue;
      const url = `${PICTURE_URL}${encodeURIComponent(key).replace(/[()']/g, (char) => `%${char.charCodeAt(0).toString(16)}`)}`;
      pictures[url] = shown.src;
      return url;
    }
    return null;
  };
  let inline = 0;
  const shown = source
    .replace(/(\]\(|\ssrc\s*=\s*["'])data:(image\/(?:png|jpeg|gif|webp));base64,([A-Za-z0-9+/=\s]+?)(?=[)"'\s])/gi, (whole, before: string, type: string, body: string) => {
      const saved = picture(type.toLowerCase(), body);
      if (saved?.kind !== "image") return whole;
      const url = `${PICTURE_URL}inline-${++inline}`;
      pictures[url] = saved.src;
      return `${before}${url}`;
    })
    .replace(/\]\(attachment:([^)\s]+)/g, (whole, name: string) => {
      const url = urlOf(name);
      return url ? `](${url}` : whole;
    })
    .replace(/(<img\b[^>]*?\ssrc\s*=\s*)(["'])attachment:([^"']+)\2/gi, (whole, before: string, quote: string, name: string) => {
      const url = urlOf(name);
      return url ? `${before}${quote}${url}${quote}` : whole;
    });
  return { source: shown, ...(Object.keys(pictures).length > 0 && { pictures }) };
}

export function readNotebook(text: string): Notebook {
  const root = object(JSON.parse(text));
  const metadata = object(root.metadata);
  const cells = Array.isArray(root.cells)
    ? root.cells
    : list(root.worksheets).flatMap((sheet) => list(object(sheet).cells));
  if (!Array.isArray(root.cells) && !Array.isArray(root.worksheets)) throw new Error("Not a notebook");
  const language = [object(metadata.language_info).name, object(metadata.kernelspec).language].find(
    (name) => typeof name === "string" && name !== "",
  );
  return {
    language: typeof language === "string" ? language.toLowerCase() : "python",
    truncated: cells.length > MAX_CELLS,
    cells: cells.slice(0, MAX_CELLS).map((entry): NotebookCell => {
      const cell = object(entry);
      const source = joined(cell.source ?? cell.input);
      if (cell.cell_type === "code") {
        const count = cell.execution_count ?? cell.prompt_number;
        return {
          kind: "code",
          source,
          count: typeof count === "number" ? count : undefined,
          outputs: readOutputs(cell.outputs),
        };
      }
      if (cell.cell_type === "markdown") {
        return { kind: "markdown", ...withAttachments(source, object(cell.attachments)), outputs: [] };
      }
      if (cell.cell_type === "heading") {
        const level = Math.min(6, Math.max(1, Number(cell.level) || 1));
        return { kind: "markdown", source: `${"#".repeat(level)} ${source}`, outputs: [] };
      }
      return { kind: "raw", source, outputs: [] };
    }),
  };
}

const OUTPUT_TEXT = 20_000;
const OBJECT_NAME = /^\s*(?:<[^\n]*(?: object| at 0x[\da-f]+)>\s*)?$/i;
const PLAYER = /<(audio|video)\b[\s\S]*?(?:<\/\1\s*>|$)/gi;

export function notebookText(text: string, htmlText: (html: string) => string): string {
  const { cells, language, truncated } = readNotebook(text);
  const blocks = cells.flatMap(({ kind, source, count, outputs }) => {
    if (kind !== "code") return source.trim() ? [source.replace(/\/notebook-picture\/[^)\s"']*/g, "")] : [];
    const shown = outputs.map((output) => {
      if (output.kind === "image") return "[picture]";
      const named = output.kind === "html" && OBJECT_NAME.test(output.text);
      const printed = (named && htmlText(output.html.replace(PLAYER, ""))) || output.text;
      return printed.length > OUTPUT_TEXT ? `${printed.slice(0, OUTPUT_TEXT)}\n[Output cut here.]` : printed;
    });
    return [
      `Code cell${count === undefined ? "" : ` [${count}]`}:\n\`\`\`${language}\n${source}\n\`\`\``,
      ...(shown.length > 0 ? [`Output:\n${shown.join("\n")}`] : []),
    ];
  });
  if (truncated) blocks.push(`[Truncated: only the first ${MAX_CELLS} cells are included.]`);
  return blocks.join("\n\n");
}

const FRAME_POLICY =
  '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; media-src data:; font-src data:; style-src \'unsafe-inline\'">';

export type FrameLook = { dark: boolean; color: string; border: string };

export function outputDocument(html: string, { dark, color, border }: FrameLook): string {
  const style = `:root{color-scheme:${dark ? "dark" : "light"}}body{margin:0;color:${color};font:13px/1.5 system-ui,sans-serif;overflow-wrap:anywhere}table{border-collapse:collapse;border:0}th,td{border:0;border-bottom:1px solid ${border};padding:4px 12px 4px 0;text-align:start;overflow-wrap:normal}img,svg,video{max-width:100%}a{color:inherit}pre{white-space:pre-wrap}::highlight(unsloth-find){background-color:#ffd84d;color:#1a1a1a}::highlight(unsloth-find-active){background-color:#ff8c1a;color:#1a1a1a}`;
  return `<!doctype html><html><head><meta charset="utf-8">${FRAME_POLICY}<style>${style}</style></head><body>${html}</body></html>`;
}
