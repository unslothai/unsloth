// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import type * as OpenModule from "../src/components/assistant-ui/attachment-browser-open.tsx";
import {
  OPEN_DOCUMENT_ATTACHMENT_EXTENSIONS,
  RTF_ATTACHMENT_EXTENSIONS,
  SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS,
  isServerDocumentAttachmentName,
} from "../src/features/chat/open-document-accept.ts";
import { TEXT_ATTACHMENT_EXTENSIONS } from "../src/features/chat/text-attachment-accept.ts";
import {
  RAG_DOCUMENT_UPLOAD_ACCEPT,
  RAG_UPLOAD_ACCEPT,
} from "../src/features/rag/types/rag.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs, type StubElement, stubJsxRuntime } from "./helpers/module-stubs.ts";

registerBundlerResolver();

const split = (list: string) => list.split(",").map((ext) => ext.trim());

test("the composer takes every document type chat with files parses", () => {
  const listedElsewhere = new Set([
    ".xlsx",
    ".xlsm",
    ".pptx",
    ...split(OPEN_DOCUMENT_ATTACHMENT_EXTENSIONS),
    RTF_ATTACHMENT_EXTENSIONS,
    ...TEXT_ATTACHMENT_EXTENSIONS,
  ]);
  const expected = split(RAG_DOCUMENT_UPLOAD_ACCEPT).filter(
    (ext) => !listedElsewhere.has(ext),
  );
  assert.deepEqual(
    [...split(SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS)].sort(),
    expected.sort(),
  );
  // The base RAG types all have browser readers already (.pdf, .docx, .html, text).
  for (const ext of split(RAG_UPLOAD_ACCEPT)) {
    assert.equal(isServerDocumentAttachmentName(`a${ext}`), false, ext);
  }
});

test("no earlier composer adapter claims a server document by extension", () => {
  const text = new Set(TEXT_ATTACHMENT_EXTENSIONS);
  const serverRead = [
    SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS,
    OPEN_DOCUMENT_ATTACHMENT_EXTENSIONS,
    RTF_ATTACHMENT_EXTENSIONS,
  ].flatMap(split);
  for (const ext of serverRead) {
    assert.equal(text.has(ext), false, ext);
  }
  assert.equal(isServerDocumentAttachmentName("Q3 Report.DOC"), true);
  assert.equal(isServerDocumentAttachmentName("notes.docx"), false);
});

test("OpenDocument and RTF previews show the text the server reads", async () => {
  const stub = 'export const extractServerDocumentText = async (file) => "server text of " + file.name;';
  const hook = `export const resolve = (specifier, context, next) =>
    specifier === "./server-document"
      ? { url: ${JSON.stringify(`data:text/javascript,${encodeURIComponent(stub)}`)}, shortCircuit: true }
      : next(specifier, context);`;
  register(`data:text/javascript,${encodeURIComponent(hook)}`);
  const { readAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  for (const name of ["memo.odt", "Sales.ODS", "letter.rtf"]) {
    const file = new File(["{\\rtf1 read in the browser}"], name);
    assert.deepEqual(await readAttachmentText(file, name, ""), {
      label: null,
      text: `server text of ${name}`,
      truncated: false,
    });
  }
});

test("a sent document the server read opens as text, not as the original file", async () => {
  const { attachmentBodyText, isExtractedAttachmentText } = await import("../src/features/chat/attachment-content.ts");
  const { attachmentContentText } = await import("../src/features/chat/utils/pasted-text.ts");
  type Opened = { blob: Blob; name: string; contentType: string; plainText?: boolean };
  const opened: Opened[] = [];
  const mod = loadWithStubs<typeof OpenModule>(
    new URL("../src/components/assistant-ui/attachment-browser-open.tsx", import.meta.url),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: { useCallback: (fn: unknown) => fn, useLayoutEffect: () => {}, useRef: (v: unknown) => ({ current: v }) },
      "@/features/auth": {},
      "@/i18n": {},
      "@/features/chat": {
        attachmentBodyText,
        isExtractedAttachmentText,
        isPastedTextFile: () => false,
        isPastedTextContent: () => false,
      },
      "@/features/browser": { openFileInBrowser: (file: Opened) => opened.push(file) },
      "@/lib/api-base": {},
      "@/lib/native-files": {},
      "@/lib/toast": {},
      "@assistant-ui/react": { useAuiState: () => "id" },
      "radix-ui": { Slot: { Root: "Slot" } },
      "./attachment-browser-open-context": { AttachmentBrowserOpenContext: { Provider: "Provider" } },
      "./link-context-menu": { FileContextMenu: "FileContextMenu" },
    },
  );
  const wrapped = (name: string) => attachmentContentText(name, "Fee is $120", false);
  for (const [name, contentType, text, openedName, openedType] of [
    ["memo.odt", "application/vnd.oasis.opendocument.text", wrapped("memo.odt"), "memo.txt", "text/plain"],
    ["Sales.ODS", "application/vnd.oasis.opendocument.spreadsheet", wrapped("Sales.ODS"), "Sales.txt", "text/plain"],
    ["letter.rtf", "application/rtf", wrapped("letter.rtf"), "letter.txt", "text/plain"],
    ["old.doc", "application/msword", wrapped("old.doc"), "old.txt", "text/plain"],
    // Chats saved before the server read these types keep the labelled form.
    ["memo.odt", "application/vnd.oasis.opendocument.text", "[ODT: memo.odt]\nFee is $120", "memo.txt", "text/plain"],
    ["fee.py", "text/x-python", wrapped("fee.py"), "fee.py", "text/x-python"],
  ]) {
    opened.length = 0;
    const element = mod.AttachmentBrowserOpenProvider({
      source: {
        kind: "text",
        name,
        contentType,
        text,
        file: undefined,
        src: undefined,
        audio: undefined,
        video: undefined,
        hasOriginal: false,
      },
      children: null,
    }) as unknown as StubElement;
    (element.props.open as () => void)();
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual(
      opened.map((file) => [file.name, file.contentType, file.plainText]),
      [[openedName, openedType, openedType === "text/plain"]],
    );
    assert.equal(await opened[0].blob.text(), "Fee is $120");
  }
  // The dialog offers a download only for text that is the file itself.
  assert.match(
    readFileSync(new URL("../src/components/assistant-ui/attachment-preview.tsx", import.meta.url), "utf8"),
    /: ready && sentText !== undefined && !isExtractedAttachmentText\(source\.name, sentText\)\s*\? \(\) =>/,
  );
});

test("a failed read cancels the send, and a textless file with a kept original falls back to the python tool", () => {
  const source = readFileSync(
    new URL("../src/features/chat/runtime-provider.tsx", import.meta.url),
    "utf8",
  );
  const adapter = source.slice(
    source.indexOf("class ServerDocumentAttachmentAdapter"),
    source.indexOf("class LargeDocumentFallbackAdapter"),
  );
  assert.match(adapter, /const text = await pending;/);
  assert.doesNotMatch(adapter, /pending\.catch\(/);
  assert.match(
    adapter,
    /\?\.name === "NoDocumentTextError" &&\s*\(isToolOnlyAttachmentName\(file\.name\) \|\|\s*\(file\.size <= MAX_OPEN_DOCUMENT_ARCHIVE_BYTES &&\s*\(isOpenDocumentAttachmentName\(file\.name\) \|\| isRtfAttachmentName\(file\.name\)\)\)\) &&\s*pythonToolOpensAttachments\(\)/,
  );
  // An oversized scanned PDF is past the PDF originals cap, so it may not fall back to the python tool.
  assert.doesNotMatch(adapter.slice(adapter.indexOf("private read(")), /\\\.pdf\$/);
  // Code can be turned off between attach and send; then the textless file is refused, not sent bare.
  assert.match(adapter, /if \(text === null && !pythonToolOpensAttachments\(\)\) \{[\s\S]*?throw new Error/);
  assert.match(adapter, /toolOnlyPlaceholder\(attachment\.name\)/);
  const preview = readFileSync(
    new URL("../src/components/assistant-ui/attachment-preview.tsx", import.meta.url),
    "utf8",
  );
  const webPage = new RegExp(/const WEB_PAGE_NAME = \/(.+)\/i;/.exec(preview)![1]!, "i");
  assert.ok(webPage.test("page.html"));
  assert.ok(!webPage.test("page.xhtml"), "extracted .xhtml text must not render as markup");
});

test("server documents are routed ahead of text and tool-only adapters", () => {
  const source = readFileSync(
    new URL("../src/features/chat/runtime-provider.tsx", import.meta.url),
    "utf8",
  );
  const order = (marker: string) => {
    const index = source.indexOf(marker, source.indexOf("new CompositeAttachmentAdapter(["));
    assert.notEqual(index, -1, marker);
    return index;
  };
  assert.ok(order("          server,") < order("new OfficeTemplateAdapter(text, server)"));
  // Ahead of text, which also lists .dot/.pot, so a binary template is sniffed before text refuses it.
  assert.ok(order("new OfficeTemplateAdapter(text, server)") < order("          text,"));
  assert.ok(order("          server,") < order("new ToolOnlyAttachmentAdapter(detached)"));
  for (const adapter of ["PDF", "Docx", "Office"]) {
    assert.ok(order(`largeFallback(new ${adapter}AttachmentAdapter())`) > 0);
  }
});

test("Desktop reads the same server-document types the composer does", () => {
  const policy = readFileSync(
    new URL("../../src-tauri/src/native_path_policy.rs", import.meta.url),
    "utf8",
  );
  const rust = [
    ...(policy
      .match(/SERVER_DOCUMENT_ATTACHMENT_EXTS: &\[&str\] = &\[([^\]]+)\]/)?.[1]
      .matchAll(/"([^"]+)"/g) ?? []),
  ].map((match) => `.${match[1]}`);
  assert.deepEqual(rust.sort(), split(SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS).sort());
});

test("an extraction started by one account never settles in another's composer", () => {
  const reader = readFileSync(
    new URL("../src/features/chat/server-document.ts", import.meta.url),
    "utf8",
  );
  assert.match(reader, /const epoch = getAuthSessionEpoch\(\);/);
  // Retries refuse a changed account, and the answer is checked again before its text is used.
  assert.match(reader, /await extractDocumentText\(file, sameAccount, undefined, false, true\);\s*sameAccount\(\);/);
  const api = readFileSync(new URL("../src/features/rag/api/rag-api.ts", import.meta.url), "utf8");
  assert.match(api, /\{ method: "POST", body: form \},\s*\{ beforeRetry \},/);
});
