// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface TextChunk {
  text: string;
  bytes: number;
}

export interface ImportSource {
  name: string;
  size?: number;
  chunks(): AsyncIterable<TextChunk>;
  bytes?(): AsyncIterable<Uint8Array>;
}

/** `fatal` rejects invalid UTF-8, which the desktop path requires. */
export async function* decodeTextChunks(
  byteChunks: AsyncIterable<Uint8Array>,
  fatal = false,
): AsyncGenerator<TextChunk> {
  const decoder = new TextDecoder("utf-8", { fatal });
  for await (const bytes of byteChunks) {
    if (!bytes.byteLength) continue;
    yield { text: decoder.decode(bytes, { stream: true }), bytes: bytes.byteLength };
  }
  const tail = decoder.decode();
  if (tail) yield { text: tail, bytes: 0 };
}

async function* fileBytes(file: File): AsyncGenerator<Uint8Array> {
  const reader = file.stream().getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) yield value;
    }
  } finally {
    reader.releaseLock();
  }
}

export function fileImportSource(file: File): ImportSource {
  return {
    name: file.name,
    size: file.size,
    chunks: () => decodeTextChunks(fileBytes(file)),
    bytes: () => fileBytes(file),
  };
}

/** The bound is bytes read, not decoded string length. */
export async function readAllText(
  source: ImportSource,
  maxBytes: number,
  format: string,
): Promise<string> {
  let text = "";
  let bytes = 0;
  for await (const chunk of source.chunks()) {
    text += chunk.text;
    bytes += chunk.bytes;
    if (bytes > maxBytes) {
      throw new Error(
        `${source.name} is too large to import as ${format} (maximum ${Math.floor(maxBytes / 1024 / 1024)} MiB).`,
      );
    }
  }
  return text;
}

/** Stream top-level records from a JSON array or JSONL/NDJSON, including records formatted across multiple lines. */
export interface StreamJsonOptions {
  onBytes?: (bytes: number) => void;
  onMalformed?: (text: string) => void;
}

interface Salvage {
  records: unknown[];
  damaged: string[];
}

const NEW_RECORD_LINE = /[^\s:,[{]\s*\n[[{]/;
const SPACE_CHAR = /\s/;

/** Until line framing is proven, only unindented object or array lines are boundaries. */
function salvageLines(region: string, proven: boolean): Salvage {
  const records: unknown[] = [];
  const damaged: string[] = [];
  for (const line of region.split("\n")) {
    const text = line.trim();
    if (!text) continue;
    if (!proven && (/^\s/.test(line) || !/^[[{]/.test(text))) {
      damaged.push(text);
      continue;
    }
    try {
      records.push(JSON.parse(text));
    } catch {
      damaged.push(text);
    }
  }
  return { records, damaged };
}

const QUOTE = 34; // "
const BACKSLASH = 92; // \
const OPEN_BRACE = 123; // {
const CLOSE_BRACE = 125; // }
const OPEN_BRACKET = 91; // [
const CLOSE_BRACKET = 93; // ]
const COMMA = 44;
const COLON = 58;
const SPACE = 32;
const TAB = 9;
const NEWLINE = 10;
const RETURN = 13;

const TOO_LARGE =
  "One chat in this export is too large to read in a single piece. " +
  "Split the export and import the pieces separately.";
const STUDIO_BACKUP_START = /^\s*\{\s*\n\s*"(?:exportedAt|version)"\s*:/;

function isSpace(code: number): boolean {
  return code === SPACE || code === TAB || code === NEWLINE || code === RETURN;
}

async function* replay(
  head: TextChunk[],
  rest: AsyncIterator<TextChunk>,
): AsyncGenerator<TextChunk> {
  try {
    yield* head;
    for (let next = await rest.next(); !next.done; next = await rest.next()) {
      yield next.value;
    }
  } finally {
    // Closing the file's reader is what for-await did before the head was peeked.
    await rest.return?.();
  }
}

// A Studio backup is one object that can outgrow the longest string, so it is parsed member by member.
async function* studioBackupRecords(
  chunks: AsyncIterator<TextChunk>,
  options: StreamJsonOptions,
): AsyncGenerator<unknown> {
  let text = "";
  let at = 0;
  const pull = async () => {
    const next = await chunks.next();
    if (next.done) return false;
    options.onBytes?.(next.value.bytes);
    text = text.slice(at) + next.value.text;
    at = 0;
    return true;
  };
  const peek = async () => {
    for (;;) {
      while (at < text.length && isSpace(text.charCodeAt(at))) at++;
      if (at < text.length) return text.charCodeAt(at);
      if (!(await pull())) return -1;
    }
  };
  const take = async (...expected: number[]) => {
    const code = await peek();
    if (!expected.includes(code)) throw new SyntaxError("The backup is damaged.");
    at++;
    return code;
  };
  const value = async (): Promise<unknown> => {
    await peek();
    const pieces: string[] = [];
    let start = at;
    let depth = 0;
    let inString = false;
    let escaped = false;
    scan: for (;;) {
      for (; at < text.length; at++) {
        const code = text.charCodeAt(at);
        if (inString) {
          if (escaped) escaped = false;
          else if (code === BACKSLASH) escaped = true;
          else if (code === QUOTE) {
            inString = false;
            if (depth === 0) {
              at++;
              break scan;
            }
          }
        } else if (code === QUOTE) inString = true;
        else if (code === OPEN_BRACE || code === OPEN_BRACKET) depth++;
        else if (code === CLOSE_BRACE || code === CLOSE_BRACKET) {
          if (depth === 0) break scan;
          if (--depth === 0) {
            at++;
            break scan;
          }
        } else if (depth === 0 && (code === COMMA || isSpace(code))) break scan;
      }
      pieces.push(text.slice(start));
      at = text.length;
      start = at;
      if (!(await pull())) break;
      start = 0;
    }
    pieces.push(text.slice(start, at));
    return JSON.parse(pieces.join(""));
  };
  const members = async (read: () => Promise<unknown>) => {
    const entries: [string, unknown][] = [];
    if ((await peek()) === CLOSE_BRACE) {
      at++;
      return entries;
    }
    do {
      const key = await value();
      if (typeof key !== "string") throw new SyntaxError("The backup is damaged.");
      await take(COLON);
      entries.push([key, await read()]);
    } while ((await take(COMMA, CLOSE_BRACE)) === COMMA);
    return entries;
  };
  const member = async (): Promise<unknown> => {
    const code = await peek();
    if (code === OPEN_BRACE) {
      at++;
      return Object.fromEntries(await members(value));
    }
    if (code !== OPEN_BRACKET) return value();
    at++;
    const items: unknown[] = [];
    if ((await peek()) === CLOSE_BRACKET) {
      at++;
      return items;
    }
    do items.push(await value());
    while ((await take(COMMA, CLOSE_BRACKET)) === COMMA);
    return items;
  };

  let record: unknown;
  try {
    await take(OPEN_BRACE);
    record = Object.fromEntries(await members(member));
  } catch (error) {
    if (error instanceof RangeError) throw new RangeError(TOO_LARGE);
    if (!(error instanceof SyntaxError)) throw error;
    options.onMalformed?.(text.slice(at).trim());
    return;
  }
  yield record;
  yield* streamJsonRecords(replay([{ text: text.slice(at), bytes: 0 }], chunks), options);
}

export async function* streamJsonRecords(
  chunks: AsyncIterable<TextChunk>,
  options: StreamJsonOptions = {},
): AsyncGenerator<unknown> {
  const source = chunks[Symbol.asyncIterator]();
  const head: TextChunk[] = [];
  let opening = "";
  while (opening.length < 64) {
    const next = await source.next();
    if (next.done) break;
    head.push(next.value);
    opening += next.value.text;
  }
  if (STUDIO_BACKUP_START.test(opening)) {
    const rest = replay(head, source);
    try {
      yield* studioBackupRecords(rest, options);
    } finally {
      await rest.return(undefined);
    }
    return;
  }
  chunks = replay(head, source);

  let buffer = "";
  let scan = 0;
  let start = -1;
  let depth = 0;
  let inString = false;
  let escaped = false;
  let sawArrayStart = false;
  let sawArrayEnd = false;
  let emittedRecord = false;
  let lineFramed = false;
  // Not one concatenated buffer: a whole-file record would be re-copied and re-searched per chunk.
  let src = "";
  let srcOffset = 0;
  let carry = "";
  let carryStart = 0;
  let searched = -1;

  for await (const chunk of chunks) {
    options.onBytes?.(chunk.bytes);
    const consumed = start >= 0 ? start : scan;
    try {
      buffer = consumed > 0 ? buffer.slice(consumed) + chunk.text : buffer + chunk.text;
    } catch (error) {
      // Only a single huge record can hit the engine's max string length; translate the RangeError.
      if (error instanceof RangeError) throw new RangeError(TOO_LARGE);
      throw error;
    }
    scan -= consumed;
    if (start >= 0) {
      start = 0;
      carry += chunk.text;
      carryStart -= consumed;
      if (searched >= 0) searched -= consumed;
    }
    src = chunk.text;
    srcOffset = buffer.length - src.length;

    let rescan = true;
    while (rescan) {
      rescan = false;

      while (scan < buffer.length) {
        const code = src.charCodeAt(scan - srcOffset);

        if (inString) {
          if (escaped) escaped = false;
          else if (code === BACKSLASH) escaped = true;
          else if (code === QUOTE) inString = false;
          scan++;
          continue;
        }

        if (start < 0) {
          if (sawArrayEnd) {
            if (code !== SPACE && code !== TAB && code !== NEWLINE && code !== RETURN) {
              throw new SyntaxError(
                "The export continues after its closing bracket, so it is not one JSON array.",
              );
            }
            scan++;
            continue;
          }
          if (code === OPEN_BRACKET && !sawArrayStart) {
            sawArrayStart = true;
            scan++;
            continue;
          }
          if (code !== OPEN_BRACE && code !== OPEN_BRACKET) {
            if (code === CLOSE_BRACKET && sawArrayStart) sawArrayEnd = true;
            scan++;
            continue;
          }
          start = scan;
          depth = 0;
          carry = src.slice(start - srcOffset);
          carryStart = start;
          searched = -1;
        }

        if (code === QUOTE) inString = true;
        else if (code === OPEN_BRACE || code === OPEN_BRACKET) depth++;
        else if (code === CLOSE_BRACE || code === CLOSE_BRACKET) depth--;
        scan++;

        if (depth === 0) {
          const text = buffer.slice(start, scan);
          start = -1;
          let record: unknown;
          try {
            record = JSON.parse(text);
          } catch {
            options.onMalformed?.(text);
            continue;
          }
          lineFramed = emittedRecord
            ? lineFramed && !text.includes("\n")
            : !text.includes("\n");
          emittedRecord = true;
          yield record;
        }
      }

      // A pending record is damaged once a later line starts a record; independent of chunk boundaries.
      if (!sawArrayStart && start >= 0) {
        // `src` holds every newline not yet searched, so none in it means the same answer as before.
        const inSrc = src.lastIndexOf("\n");
        const lastNewline = inSrc >= 0 ? srcOffset + inSrc : -1;
        let at = -1;
        if (lastNewline > start && lastNewline !== searched) {
          const boundary = NEW_RECORD_LINE.exec(carry.slice(0, lastNewline - carryStart));
          if (boundary) {
            at = carryStart + boundary.index + boundary[0].length - 1;
          } else {
            // No match before lastNewline, so the leftmost match starts at its last non-space char or later.
            const previous = searched;
            searched = lastNewline;
            let resume = lastNewline - 1;
            while (resume > start && SPACE_CHAR.test(carry[resume - carryStart])) {
              if (resume === previous) {
                resume = carryStart;
                break;
              }
              resume--;
            }
            carry = carry.slice(resume - carryStart);
            carryStart = resume;
          }
        }
        if (at >= 0) {
          const damaged = buffer.slice(start, at).trim();
          if (damaged) options.onMalformed?.(damaged);
          buffer = buffer.slice(at);
          src = buffer;
          srcOffset = 0;
          scan = 0;
          start = -1;
          depth = 0;
          inString = false;
          escaped = false;
          rescan = true;
        }
      }
    }
  }

  const tail = start >= 0 ? buffer.slice(start).trim() : "";
  if (tail) {
    if (sawArrayStart) {
      // Report a truncated array record in the same words as the closing-bracket check.
      let record: unknown;
      try {
        record = JSON.parse(tail);
      } catch {
        throw new SyntaxError(
          "The JSON array ends in the middle of a record, so the export is incomplete.",
        );
      }
      yield record;
    } else {
      const salvaged = salvageLines(tail, lineFramed);
      if (salvaged.records.length === 0) {
        options.onMalformed?.(tail);
      } else {
        for (const text of salvaged.damaged) options.onMalformed?.(text);
        yield* salvaged.records;
      }
    }
  }

  // A missing closing bracket is the only sign a download was cut between records.
  if (sawArrayStart && !sawArrayEnd) {
    throw new SyntaxError(
      "The JSON array ends before its closing bracket, so the export is incomplete.",
    );
  }
}
