// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Data exports' `conversations.json` records, in the `{title, created_at, messages}` shape the JSON importer reads. */

import {
  isSafeNavigableSourceUrl,
  webLinkMarkdown,
} from "./document-citation-source.ts";
import { FENCED_CODE } from "./fenced-code.ts";

type Json = Record<string, unknown>;

export interface OpenAIStyleRecord {
  title: string;
  created_at?: number;
  messages: Json[];
}

// Symbol-keyed so a time key in imported JSON cannot set it.
export const SOURCE_TIME = Symbol("sourceTime");
export const SOURCE_ID = Symbol("sourceId");

const MAX_EPOCH_MS = 8.64e15;

function sentBy(id: unknown): { [SOURCE_ID]?: string } {
  return typeof id === "string" ? { [SOURCE_ID]: id } : {};
}

function sentAt(time: unknown): { [SOURCE_TIME]?: number } {
  const ms =
    typeof time === "number"
      ? time * 1000
      : typeof time === "string"
        ? Date.parse(time)
        : Number.NaN;
  return ms > 0 && ms <= MAX_EPOCH_MS
    ? { [SOURCE_TIME]: Math.round(ms) }
    : {};
}

const isObject = (value: unknown): value is Json =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const objects = (value: unknown): Json[] =>
  Array.isArray(value) ? value.filter(isObject) : [];

const fileName = (name: unknown): string =>
  typeof name === "string" && name.trim() ? name : "Attachment";

// ChatGPT marks citations and entities inline between private-use delimiters.
const INLINE_MARKERS = /\ue200[^\ue201]*\ue201/g;
const NAME_MARKERS =
  /\ue200(?:product_)?entity\ue202([^\ue200\ue201]*)\ue201/g;
// A label can hold a name marker of its own.
const URL_MARKERS =
  /\ue200url\ue202((?:\ue200[^\ue201]*\ue201|[^\ue200-\ue202])*)(?:\ue202([^\ue201]*))?\ue201/g;

const CONTAINER_PREFIX = /^(?:[ \t]*(?:>|(?:[-*+]|\d{1,9}[.)])(?=[ \t])))*[ \t]*/;

// Not brackets: the page reads \[ as the start of a formula.
const plainMarkdown = (text: string): string =>
  text.replace(/[\\*`<|$]/g, "\\$&");

function markerJson(payload: string): unknown {
  try {
    return JSON.parse(payload);
  } catch {
    return null;
  }
}

// The payload is like ["city","Lisbon","Portugal"].
function markerName(payload: string): string {
  const fields = markerJson(payload);
  const name = Array.isArray(fields) ? fields[1] : null;
  return typeof name === "string" ? name : "";
}

const withNames = (text: string): string =>
  text.replace(NAME_MARKERS, (_, payload: string) => markerName(payload));

// LaTeX often comes unescaped in this JSON, where \frac would read as a form feed and \nu as a new line.
const LATEX_AFTER_N =
  "(?:abla|atural|cong|e|earrow|eg|eg(?:med|thick|thin)space|eq|ewcommand|ewline|exists|(?:geq|leq)(?:q|slant)?|gtr|i|less|(?:left|right|leftright|Left|Right|Leftright)arrow|mid|obreak(?:space)?|olimits|onumber|ormalsize|ot|otag|ot(?:in|ni)|parallel|(?:prec|succ)(?:eq)?|short(?:mid|parallel)|sim|su[bp]seteqq?|triangle(?:left|right)(?:eq)?|u|[Vv][Dd]ash|warrow)(?![A-Za-z])";
const READ_AS_CONTROL = /[\b\f\r\t](?=[A-Za-z])/;
const READ_AS_NEW_LINE = new RegExp(`\\n${LATEX_AFTER_N}`);
const RAW_BACKSLASH = new RegExp(`\\\\\\\\|\\\\"|\\\\n(?!${LATEX_AFTER_N})|\\\\t(?![A-Za-z])|\\\\`, "g");

function markerFormula(payload: string): string {
  const strict = markerJson(payload);
  const read = formulaIn(strict);
  const escaped =
    strict !== null &&
    !READ_AS_CONTROL.test(read) &&
    (!READ_AS_NEW_LINE.test(read) || /\\\\[A-Za-z]/.test(payload));
  const raw = () =>
    markerJson(payload.replace(RAW_BACKSLASH, (found) => (/^\\+$/.test(found) ? found + found : found)));
  const formula = (escaped ? read : formulaIn(raw())).trim();
  return formula && `\n$$\n${formula}\n$$\n`;
}

function formulaIn(widgets: unknown): string {
  const block = isObject(widgets)
    ? Object.entries(widgets).find(([name]) => name.startsWith("math_block"))
    : undefined;
  const formula = isObject(block?.[1]) ? block[1].content : null;
  return typeof formula === "string" ? formula : "";
}

function withoutMarkers(text: string, references: unknown): string {
  const read = text
    .replace(URL_MARKERS, (_, value: string, address?: string) => {
      const label = plainMarkdown(withNames(value));
      return webLinkMarkdown(address, label) || label;
    })
    .replace(NAME_MARKERS, (_, payload: string) =>
      plainMarkdown(markerName(payload)),
    )
    .replace(INLINE_MARKERS, (marker, at: number, whole: string) => {
      const [kind, value = ""] = marker.slice(1, -1).split("\ue202");
      if (kind.startsWith("cite")) return marker;
      if (kind !== "genui") return "";
      const line = whole.slice(whole.lastIndexOf("\n", at) + 1, at);
      // A list item's or quote's later lines start with its indent or bars.
      const inside = (CONTAINER_PREFIX.exec(line)?.[0] ?? "").replace(/[^\s>]/g, " ");
      return markerFormula(value).replaceAll("\n", `\n${inside}`);
    });
  return withSourceLinks(read, references);
}

// A citation names its pages like turn0search1; their addresses stand beside the text.
function citedAddresses(references: unknown): Map<string, unknown> {
  const addresses = new Map<string, unknown>();
  for (const { url, supporting_websites, refs } of objects(references).flatMap(({ items }) => objects(items))) {
    const urls = [url, ...objects(supporting_websites).map((site) => site.url)];
    objects(refs).forEach(({ turn_index, ref_type, ref_index }, at) => {
      if (urls[at]) addresses.set(`turn${turn_index}${ref_type}${ref_index}`, urls[at]);
    });
  }
  return addresses;
}

const CODE_AND_LINKS = `${FENCED_CODE.source}|${/(?<ticks>`+)(?!`)[^\n]*?[^`\n]\k<ticks>(?!`)|\[[^\]\n]*\]\((?:[^()\n]|\([^()\n]*\))*\)/.source}`;
const CITATION = /\ue200cite[^\ue201]*\ue201/.source;
const CITED = new RegExp(`(${CODE_AND_LINKS})|(\\|[ \\t]*)?${CITATION}(?:[ \\t]*${CITATION})*`, "g");
const CITED_FENCE = new RegExp(`^([ \\t>]*)(\`{3,}|~{3,})[ \\t]*(?=${CITATION})`, "gm");
const NEW_BLOCK = /\n[ \t>]*[\n|]/;

function withSourceLinks(text: string, references: unknown): string {
  if (!text.includes("\ue200cite")) return text;
  const addresses = citedAddresses(references);
  // A fence with a mark behind it would not read as closed.
  const read = text.replace(CITED_FENCE, "$1$2\n$1");
  // Some answers cite one page at every point: a paragraph or table row links it once.
  const linked = new Set<string>();
  let from = 0;
  return read.replace(
    CITED,
    (whole: string, code: string | undefined, _fence: unknown, _ticks: unknown, bar = "", at: number) => {
      const kept = whole.replace(new RegExp(CITATION, "g"), "");
      if (kept === whole) return whole;
      const end = at + whole.length;
      if (NEW_BLOCK.test(read.slice(from, end))) linked.clear();
      from = end;
      const links = (whole.match(/turn\d+[a-z]+\d+/g) ?? [])
        .map((page) => webLinkMarkdown(addresses.get(page)))
        .filter((link) => link && !linked.has(link) && linked.add(link));
      if (links.length === 0) return kept;
      const sources = `(${links.join(", ")})`;
      if (code) {
        const fence = /([ \t>]*)(?:```|~~~)$/.exec(kept);
        if (fence) return `${kept}\n${fence[1]}\n${fence[1]}${sources}`;
        // A block that never closes would take the link in.
        return kept.includes("\n") ? kept : `${kept} ${sources}`;
      }
      const line = read.slice(read.lastIndexOf("\n", at - 1) + 1, at);
      // The page drops what follows a row's last bar.
      const closesRow = bar && /^[ \t>]*\|/.test(line) && /^[ \t]*(?:\n|$)/.test(read.slice(end));
      // Text on a closing fence's line would keep the formula open.
      const gap = /^[ \t>]*\$\$[ \t]*$/.test(line + bar)
        ? `\n\n${/^[ \t>]*/.exec(line)?.[0]}`
        : /(?:^|\s)$/.test(closesRow ? line : line + bar) ? "" : " ";
      return closesRow ? `${gap}${sources} ${bar}` : `${bar}${gap}${sources}`;
    },
  );
}

function joinedText(parts: unknown): string {
  if (!Array.isArray(parts)) return "";
  return parts
    .map((part) =>
      typeof part === "string"
        ? part
        : isObject(part) && typeof part.text === "string"
          ? part.text
          : "",
    )
    .filter((text) => text.trim())
    .join("\n\n");
}

export function isChatGPTExportRecord(record: unknown): record is Json {
  return (
    isObject(record) && isObject(record.mapping) && "current_node" in record
  );
}

export function isClaudeExportRecord(record: unknown): record is Json {
  return (
    isObject(record) &&
    Array.isArray(record.chat_messages) &&
    typeof record.uuid === "string"
  );
}

/** The thread the user last saw: from `current_node` up its parents, so edits and regenerations drop. */
function chatGPTBranch(record: Json): Json[] {
  const mapping = record.mapping as Record<string, unknown>;
  const branch: Json[] = [];
  const seen = new Set<string>();
  let id = typeof record.current_node === "string" ? record.current_node : null;
  while (id && !seen.has(id)) {
    seen.add(id);
    const node = mapping[id];
    if (!isObject(node)) break;
    if (isObject(node.message)) branch.push(node.message);
    id = typeof node.parent === "string" ? node.parent : null;
  }
  return branch.reverse();
}

function chatGPTToRecord(record: Json): OpenAIStyleRecord {
  const messages: Json[] = [];
  let reasoning: string[] = [];
  let openCall: string | undefined;
  const reasoningParts = () =>
    reasoning.map((text) => ({ type: "reasoning", text }));
  for (const message of chatGPTBranch(record)) {
    const author = isObject(message.author) ? message.author : {};
    const role = author.role;
    const metadata = isObject(message.metadata) ? message.metadata : {};
    const content = isObject(message.content) ? message.content : {};
    const kind = content.content_type;
    const sent = { ...sentAt(message.create_time), ...sentBy(message.id) };
    if (
      role === "system" ||
      metadata.is_visually_hidden_from_conversation === true ||
      kind === "user_editable_context" ||
      kind === "model_editable_context"
    ) {
      continue;
    }
    if (kind === "thoughts") {
      for (const thought of Array.isArray(content.thoughts)
        ? content.thoughts
        : []) {
        if (
          isObject(thought) &&
          typeof thought.content === "string" &&
          thought.content.trim()
        ) {
          reasoning.push(thought.content);
        }
      }
      continue;
    }
    if (kind === "reasoning_recap") continue;
    const written =
      typeof content.text === "string"
        ? content.text
        : joinedText(content.parts);
    // A tool's input and output are not markdown: an escape would break a call's JSON.
    const forTool =
      role === "tool" ||
      (typeof message.recipient === "string" && message.recipient !== "all");
    const text = (
      forTool ? written.replace(INLINE_MARKERS, "") : withoutMarkers(written, metadata.content_references)
    ).trim();

    if (role === "user") {
      const files = objects(metadata.attachments).map((file) =>
        fileName(file.name),
      );
      if (
        files.length === 0 &&
        objects(content.parts).some(
          (part) => part.content_type === "image_asset_pointer",
        )
      ) {
        files.push("Image");
      }
      const body = [...(text ? [text] : []), ...files].join("\n\n");
      if (body) messages.push({ role: "user", content: body, ...sent });
      continue;
    }
    if (role === "assistant") {
      const recipient =
        typeof message.recipient === "string" ? message.recipient : "all";
      if (recipient !== "all") {
        // Addressed to a tool (python, web, canvas): a call whose result is the next tool message.
        openCall =
          typeof message.id === "string" ? message.id : crypto.randomUUID();
        let args: unknown = kind === "code" ? { code: text } : { input: text };
        if (kind !== "code") {
          try {
            args = JSON.parse(text);
          } catch {
            // Plain text input stays wrapped.
          }
        }
        messages.push({
          role: "assistant",
          content: reasoningParts(),
          tool_calls: [
            {
              id: openCall,
              function: { name: recipient, arguments: JSON.stringify(args) },
            },
          ],
          ...sent,
        });
        reasoning = [];
        continue;
      }
      if (!text && reasoning.length === 0) continue;
      messages.push({
        role: "assistant",
        content: [
          ...reasoningParts(),
          ...(text ? [{ type: "text", text }] : []),
        ],
        ...sent,
      });
      reasoning = [];
      continue;
    }
    if (role === "tool" && openCall !== undefined) {
      messages.push({ role: "tool", tool_call_id: openCall, content: text });
      openCall = undefined;
    }
  }
  const created =
    typeof record.create_time === "number" ? record.create_time : undefined;
  return {
    title:
      typeof record.title === "string" && record.title.trim()
        ? record.title
        : "ChatGPT chat",
    ...(created !== undefined ? { created_at: created * 1000 } : {}),
    messages,
  };
}

/** Exports that keep edits and retries link messages by parent; take the branch ending last. */
function claudeBranch(chat: Json[]): Json[] {
  if (!chat.some((message) => typeof message.parent_message_uuid === "string"))
    return chat;
  const byId = new Map(
    chat.flatMap((message) =>
      typeof message.uuid === "string"
        ? [[message.uuid, message] as const]
        : [],
    ),
  );
  const branch: Json[] = [];
  const seen = new Set<string>();
  let message: Json | undefined = chat.at(-1);
  while (
    message &&
    typeof message.uuid === "string" &&
    !seen.has(message.uuid)
  ) {
    seen.add(message.uuid);
    branch.push(message);
    const parent = message.parent_message_uuid;
    message = typeof parent === "string" ? byId.get(parent) : undefined;
  }
  return branch.reverse();
}

const webResultUrl = (part: Json): string =>
  part.type === "knowledge" ? isSafeNavigableSourceUrl(part.url) : "";

// The form Studio's own search returns, which its card reads.
function webResultsText(parts: Json[]): string {
  return parts
    .flatMap((part) => {
      const text = typeof part.text === "string" ? part.text.trim() : "";
      const url = webResultUrl(part);
      if (!url) return text ? [text] : [];
      const title =
        typeof part.title === "string"
          ? part.title.replace(/\s+/g, " ").trim()
          : "";
      return [
        `Title: ${title || url}\nURL: ${url}${text && `\nSnippet: ${text}`}`,
      ];
    })
    .join("\n---\n");
}

function toolResultText(content: unknown): string {
  if (typeof content === "string") return content;
  const parts = objects(content);
  if (parts.some(webResultUrl)) return webResultsText(parts);
  const text = joinedText(content);
  return text || (content === undefined ? "" : JSON.stringify(content));
}

// Code, formulas and links, which a link inside would break.
const UNLINKABLE = new RegExp(`${CODE_AND_LINKS}|${/\$\$[\s\S]*?(?:\$\$|$)/.source}`, "g");

function withCitedLinks(text: string, citations: unknown): string {
  if (objects(citations).length === 0) return text;
  // Claude counts an emoji as one character.
  const offsets = [0];
  for (const character of text) offsets.push(offsets[offsets.length - 1] + character.length);
  const ranges = [...text.matchAll(UNLINKABLE)].map(({ index, 0: range }) => [index, index + range.length]);
  const links = new Map<number, Set<string>>();
  for (const { details, end_index: end } of objects(citations)) {
    const link = isObject(details) ? webLinkMarkdown(details.url) : "";
    if (!link) continue;
    let at = offsets[end as number] ?? text.length;
    // Before a closing space or table bar.
    while (at > 0 && /[\s|]/.test(text[at - 1])) at--;
    at = ranges.find(([from, to]) => from < at && at < to)?.[1] ?? at;
    links.set(at, (links.get(at) ?? new Set()).add(link));
  }
  let linked = text;
  for (const [at, cited] of [...links].sort(([a], [b]) => b - a)) {
    const before = linked.slice(0, at);
    // Text on a closing fence's line would keep the block open.
    const gap = /(?:```|~~~|\$\$)$/.test(before) ? "\n\n" : " ";
    linked = `${before}${gap}(${[...cited].join(", ")})${linked.slice(at)}`;
  }
  return linked;
}

function claudeToRecord(record: Json): OpenAIStyleRecord {
  const messages: Json[] = [];
  const chat = (record.chat_messages as unknown[]).filter(isObject);
  for (const message of claudeBranch(chat)) {
    const blocks =
      Array.isArray(message.content) && message.content.length > 0
        ? message.content.filter(isObject)
        : [{ type: "text", text: message.text }];
    if (message.sender === "human") {
      const attached = [
        ...objects(message.attachments),
        ...objects(message.files),
      ];
      const extracted = attached.filter(
        (file) =>
          typeof file.extracted_content === "string" &&
          file.extracted_content.trim(),
      );
      const read = new Set(extracted.map((file) => fileName(file.file_name)));
      const files = [
        ...extracted.map(
          (file) => `${fileName(file.file_name)}:\n\n${file.extracted_content}`,
        ),
        ...new Set(
          attached
            .map((file) => fileName(file.file_name))
            .filter((name) => !read.has(name)),
        ),
      ];
      const text = [
        ...blocks.flatMap((block) =>
          block.type === "text" &&
          typeof block.text === "string" &&
          block.text.trim()
            ? [block.text]
            : [],
        ),
        ...files,
      ].join("\n\n");
      if (text)
        messages.push({
          role: "user",
          content: text,
          ...sentAt(message.created_at),
          ...sentBy(message.uuid),
        });
      continue;
    }
    if (message.sender !== "assistant") continue;
    let parts: Json[] = [];
    let sent = { ...sentAt(message.created_at), ...sentBy(message.uuid) };
    const flush = (toolCalls?: Json[]) => {
      if (parts.length === 0 && !toolCalls) return;
      messages.push({
        role: "assistant",
        content: parts,
        ...(toolCalls ? { tool_calls: toolCalls } : {}),
        ...sent,
      });
      parts = [];
    };
    for (const block of blocks) {
      sent = { ...sent, ...sentAt(block.stop_timestamp) };
      if (
        block.type === "text" &&
        typeof block.text === "string" &&
        block.text.trim()
      ) {
        parts.push({
          type: "text",
          text: withCitedLinks(block.text, block.citations),
        });
      } else if (
        block.type === "thinking" &&
        typeof block.thinking === "string" &&
        block.thinking.trim()
      ) {
        parts.push({ type: "reasoning", text: block.thinking });
      } else if (block.type === "tool_use") {
        flush([
          {
            id: typeof block.id === "string" ? block.id : crypto.randomUUID(),
            function: {
              name: typeof block.name === "string" ? block.name : "tool",
              arguments: JSON.stringify(block.input ?? {}),
            },
          },
        ]);
      } else if (block.type === "tool_result") {
        flush();
        messages.push({
          role: "tool",
          ...(typeof block.tool_use_id === "string"
            ? { tool_call_id: block.tool_use_id }
            : {}),
          ...(typeof block.name === "string" ? { name: block.name } : {}),
          content: toolResultText(block.content),
        });
      }
    }
    flush();
  }
  const created =
    typeof record.created_at === "string"
      ? Date.parse(record.created_at)
      : Number.NaN;
  return {
    title:
      typeof record.name === "string" && record.name.trim()
        ? record.name
        : "Claude chat",
    ...(Number.isNaN(created) ? {} : { created_at: created }),
    messages,
  };
}

export function serviceExportToRecord(
  record: unknown,
): OpenAIStyleRecord | null {
  if (isChatGPTExportRecord(record)) return chatGPTToRecord(record);
  if (isClaudeExportRecord(record)) return claudeToRecord(record);
  return null;
}
