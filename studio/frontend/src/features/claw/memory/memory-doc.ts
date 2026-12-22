// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A memory file cut into what the editor shows; `joinMemory` puts back the exact text. */
export interface MemoryParts {
  /** The "# Title" line and the blank lines after it, not shown. */
  head: string;
  /** The "- Label: value" lines a file opens with. */
  fields: { label: string; value: string }[];
  /** The line breaks between the fields and the body. */
  gap: string;
  body: string;
}

const FIELD = /^- ([^:\n]{1,40}):(?: ([^\n]*))?(?:\n|$)/;

export function splitMemory(text: string, withFields: boolean): MemoryParts {
  const head = /^(?:# [^\n]*(?:\n|$))?(?:[ \t\r]*\n)*/.exec(text)?.[0] ?? "";
  let rest = text.slice(head.length);
  const fields: MemoryParts["fields"] = [];
  let broke = false;
  while (withFields) {
    const match = FIELD.exec(rest);
    // A line this wouldn't write back as it was (a trailing space after a bare label) stays in the body.
    if (!match || match[0].replace(/\n$/, "") !== fieldLine(match[1], match[2] ?? "")) break;
    fields.push({ label: match[1], value: match[2] ?? "" });
    rest = rest.slice(match[0].length);
    broke = match[0].endsWith("\n");
  }
  const gap = fields.length > 0 ? (broke ? "\n" : "") + (/^(?:\r?\n)*/.exec(rest)?.[0] ?? "") : "";
  return { head, fields, gap, body: rest.slice(gap.length - (broke ? 1 : 0)) };
}

const fieldLine = (label: string, value: string) => `- ${label}:${value ? ` ${value}` : ""}`;

export function joinMemory({ head, fields, gap, body }: MemoryParts): string {
  const lines = fields.map((field) => fieldLine(field.label, field.value)).join("\n");
  const start = head && !head.endsWith("\n") && (lines || body) ? `${head}\n\n` : head;
  return start + lines + (lines && body && !gap ? "\n\n" : gap) + body;
}

type Save = (name: string, text: string, etag: string | null) => Promise<{ etag: string }>;

/** One open file: the draft, what the server holds, and one save at a time between them. */
export class MemoryDoc {
  readonly name: string;
  draft: string;
  etag: string;
  private saved: string;
  private readonly save: Save;
  private running: Promise<void> | null = null;

  constructor(name: string, text: string, etag: string, save: Save) {
    this.name = name;
    this.draft = text;
    this.saved = text;
    this.etag = etag;
    this.save = save;
  }

  get dirty(): boolean {
    return this.draft !== this.saved;
  }

  /** Saves until the server has the latest draft; rejects, still dirty, when a save is refused. */
  flush(force = false): Promise<void> {
    this.running ??= this.run(force).finally(() => {
      this.running = null;
    });
    return this.running;
  }

  private async run(force: boolean): Promise<void> {
    let over = force;
    while (this.dirty) {
      const sent = this.draft;
      const { etag } = await this.save(this.name, sent, over ? null : this.etag);
      this.saved = sent;
      this.etag = etag;
      over = false;
    }
  }
}
