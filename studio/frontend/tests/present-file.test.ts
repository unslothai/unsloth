// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// present_file: kind labels and envelope parsing are pure logic; the rest is wiring, pinned on source.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, readText } from "./helpers/kit.ts";

const { attachmentKindSubtitle } = await import(
  "../src/features/chat/lib/attachment-file-kind.ts"
);
const {
  SANDBOX_FILE_TOOLS,
  extractCreatedFiles,
} = await import("../src/components/assistant-ui/sandbox-files.ts");
const { presentFileZipName, exceedsDownloadAllLimit } = await import(
  "../src/components/assistant-ui/present-file-zip-name.ts"
);

test("the subtitle is the tab's kind label, plus the extension when it adds information", () => {
  assert.equal(attachmentKindSubtitle("notes.md"), "Text · MD");
  assert.equal(attachmentKindSubtitle("script.py"), "Code · PY");
  assert.equal(attachmentKindSubtitle("app.tsx"), "Code · TSX");
  assert.equal(attachmentKindSubtitle("data.csv"), "Spreadsheet · CSV");
  assert.equal(attachmentKindSubtitle("photo.png"), "Image · PNG");
  assert.equal(attachmentKindSubtitle("clip.mp4"), "Video · MP4");
  assert.equal(attachmentKindSubtitle("song.mp3"), "Audio · MP3");
  assert.equal(attachmentKindSubtitle("bundle.zip"), "Archive · ZIP");
  assert.equal(attachmentKindSubtitle("fix.patch"), "Text · PATCH");
});

test("a label that already is the extension is not repeated", () => {
  assert.equal(attachmentKindSubtitle("report.html"), "HTML");
  assert.equal(attachmentKindSubtitle("report.htm"), "HTML · HTM");
  assert.equal(attachmentKindSubtitle("data.xyz"), "XYZ");
  assert.equal(attachmentKindSubtitle("a/b/c.report.pdf"), "PDF");
});

test("extensionless and unknown files fall back the way the tabs do", () => {
  assert.equal(attachmentKindSubtitle("README"), "File");
  assert.equal(attachmentKindSubtitle("outputs/Makefile"), "Code");
  assert.equal(attachmentKindSubtitle(undefined), "File");
});

test("extractCreatedFiles keeps the present_file title through the envelope", () => {
  const raw =
    'Presented 1 file(s).\n__FILES__:[{"name":"report.md","size":5,"title":"My report"}]';
  const { text, files } = extractCreatedFiles(raw);
  assert.equal(text, "Presented 1 file(s).");
  assert.deepEqual(files, [{ name: "report.md", size: 5, title: "My report" }]);
});

test("present_file is a file-envelope tool, so the wrapper and file menu apply to it", () => {
  assert.ok(SANDBOX_FILE_TOOLS.has("present_file"));
});

test("present_file has a dedicated tool UI registered in thread.tsx", () => {
  const src = readSrc("components/assistant-ui/thread.tsx");
  assert.match(
    src,
    /import \{ PresentFileToolUI \} from "@\/components\/assistant-ui\/tool-ui-present-file"/,
  );
  assert.match(src, /withToolConfirmation\(PresentFileToolUI\)/);
  assert.match(src, /present_file: PresentFileToolUIConfirmable/);
});

test("present_file rides the local code-tool list everywhere it is enumerated", () => {
  const placement = readSrc("features/chat/api/code-tool-placement.ts");
  assert.match(placement, /"python", "terminal", "edit_file", "view_image", "present_file"/);
  // The adapter hardcodes the list twice (token pricing and the request); both must carry it.
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  const lists = adapter.match(/"python", "terminal", "edit_file", "view_image", "present_file"/g) ?? [];
  assert.ok(lists.length >= 2, `expected at least 2 lists, found ${lists.length}`);
});

test("the model's zip name becomes the archive name, sanitized", () => {
  assert.equal(presentFileZipName("installer-fixes"), "installer-fixes.zip");
  assert.equal(presentFileZipName("installer-fixes.zip"), "installer-fixes.zip");
  assert.equal(presentFileZipName("  My Files  "), "My Files.zip");
  // A path the model echoed keeps only its last segment; separators cannot reshape the save.
  assert.equal(presentFileZipName("outputs/bundle"), "bundle.zip");
  assert.equal(presentFileZipName("a<b>c:d"), "a b c d.zip");
  // Missing, empty, or junk falls back to the safe default.
  assert.equal(presentFileZipName(undefined), "presented-files.zip");
  assert.equal(presentFileZipName("   "), "presented-files.zip");
  assert.equal(presentFileZipName(42), "presented-files.zip");
  assert.ok(presentFileZipName("x".repeat(300)).length <= 124);
  // Stripping .zip must not leave a dangling separator or an empty stem.
  assert.equal(presentFileZipName("file .zip"), "file.zip");
  assert.equal(presentFileZipName("file?.zip"), "file.zip");
  assert.equal(presentFileZipName(".zip"), "presented-files.zip");
});

test("the Download all guard bounds the set in bytes, and null sizes never throw", () => {
  const mb = 1024 * 1024;
  assert.ok(!exceedsDownloadAllLimit([{ size: 511 * mb }, { size: 1 * mb }]));
  assert.ok(exceedsDownloadAllLimit([{ size: 512 * mb + 1 }]));
  assert.ok(!exceedsDownloadAllLimit([]));
  // A stale wrapper with unknown sizes counts as zero rather than throwing or blocking.
  assert.ok(!exceedsDownloadAllLimit([{ size: null }, { size: undefined }, {}]));
  assert.ok(exceedsDownloadAllLimit([{ size: null }, { size: 600 * mb }]));
});

test("the handover card names the archive from the call's zip_name arg", () => {
  const toolUi = readSrc("components/assistant-ui/tool-ui-present-file.tsx");
  assert.match(toolUi, /zip_name/);
  assert.match(toolUi, /zipName=/);
  const card = readSrc("features/chat/artifacts/present-file-card.tsx");
  assert.match(card, /presentFileZipName\(zipName\)/);
});

test("the chip row no longer renders the implicit HTML preview cards", () => {
  // present_file replaced the automatic HTML cards: the chip row is chips only, and the modules
  // that rendered the preview cards are gone.
  const view = readSrc("components/assistant-ui/sandbox-files-view.tsx");
  assert.ok(!/SandboxHtmlPreviews/.test(view));
  assert.match(view, /SandboxFileRow/);
  const index = readSrc("features/chat/index.ts");
  assert.ok(!/SandboxHtmlPreviews/.test(index));
});

test("the default-browser HTML cap mirrors the backend's artifact-preview limit", () => {
  const card = readSrc("features/chat/artifacts/present-file-card.tsx");
  const routes = readText("../../backend/routes/inference.py");
  assert.match(routes, /_ARTIFACT_PAGE_MAX_BYTES = 8 \* 1024 \* 1024\b/);
  assert.match(card, /DEFAULT_BROWSER_HTML_MAX_BYTES = 8 \* 1024 \* 1024/);
});

test("the handover card scopes a delayed panel open to the initiating chat", () => {
  // The fetch outlives the click; openTab claims the tab for whichever chat is on screen when it
  // resolves, so the card must re-check the chat after the awaits, like the removed HTML opener's
  // stillWanted guard.
  const card = readSrc("features/chat/artifacts/present-file-card.tsx");
  assert.match(card, /const chatAtClick = useBrowserStore\.getState\(\)\.chat/);
  const rechecks = card.match(/useBrowserStore\.getState\(\)\.chat !== chatAtClick/g) ?? [];
  assert.ok(rechecks.length >= 2, `expected a re-check after each await, found ${rechecks.length}`);
});

test("the Download all limit is enforced against the bytes actually fetched", () => {
  // Persisted sizes go stale when a file was overwritten after the handover; the loop must count
  // fetched bytes against the same limit, not trust files[].size alone.
  const card = readSrc("features/chat/artifacts/present-file-card.tsx");
  assert.match(card, /fetchedBytes \+= blob\.size/);
  assert.match(card, /fetchedBytes > DOWNLOAD_ALL_MAX_BYTES/);
  const helper = readSrc("components/assistant-ui/present-file-zip-name.ts");
  assert.match(helper, /export const DOWNLOAD_ALL_MAX_BYTES/);
});

test("the handover card tolerates a non-string persisted title", () => {
  // An imported backup can carry files: [{name, size, title: 42}]; the persisted-result validator
  // only guarantees name, so the card must type-check before calling string methods.
  const card = readSrc("features/chat/artifacts/present-file-card.tsx");
  assert.match(card, /typeof file\.title === "string"/);
  assert.ok(!/file\.title\?\.trim\(\)/.test(card));
});

test("the handover card never points a tab or frame at the sandbox route", () => {
  // The route serves HTML as an attachment; a tab pointed at it, with or without a token, would be
  // model-written HTML running in Studio's origin. HTML goes through the artifact-preview page.
  const card = readSrc("features/chat/artifacts/present-file-card.tsx");
  assert.ok(!/window\.open/.test(card));
  assert.ok(!/download_token/.test(card));
  assert.ok(!/sandboxFilePath/.test(card));
  assert.match(card, /openInDefaultBrowser/);
});

test("zipBlobs keeps sandbox-relative paths as entry names", async () => {
  const { unzipSync, strFromU8 } = await import("fflate");
  const { zipBlobs } = await import("../src/lib/zip-blobs.ts");
  const zip = await zipBlobs([
    { name: "outputs/report.md", blob: new Blob(["# report"]) },
    { name: "data.csv", blob: new Blob(["a,b\n1,2"]) },
  ]);
  const files = unzipSync(new Uint8Array(await zip.arrayBuffer()));
  assert.deepEqual(Object.keys(files).sort(), ["data.csv", "outputs/report.md"]);
  assert.equal(strFromU8(files["outputs/report.md"]), "# report");
});

test("present_file cards are exempt from tool folding", () => {
  const src = readSrc("components/assistant-ui/tool-fold-exemptions.ts");
  assert.match(src, /part\.toolName === "present_file"/);
});

test("the handover card icons match the browser tab colour coding", () => {
  const src = readSrc("features/chat/artifacts/present-file-card.tsx");
  assert.match(src, /ATTACHMENT_KIND_ICONS/);
  assert.match(src, /ATTACHMENT_KIND_ICON_CLASS/);
  assert.match(src, /attachmentFileKind\(file\.name/);
  // No private icon switch: one mapping, shared with the tabs.
  assert.ok(!/function presentFileIcon/.test(src));
  // The label comes from the same classification, not a private extension table.
  assert.match(src, /attachmentKindSubtitle\(file\.name\)/);
  assert.ok(!/presentFileKind/.test(src));
});

test("the handover card lives in the chat feature and is consumed through its index", () => {
  const index = readSrc("features/chat/index.ts");
  assert.match(index, /export \{ PresentFileCards \} from "\.\/artifacts\/present-file-card"/);
  const toolUi = readSrc("components/assistant-ui/tool-ui-present-file.tsx");
  assert.match(toolUi, /import \{ PresentFileCards \} from "@\/features\/chat"/);
});
