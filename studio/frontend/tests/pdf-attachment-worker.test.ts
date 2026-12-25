// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();

type Reply = (data: unknown) => void;
type Start = "runs" | "fails" | "refused" | "lacks PDF.js" | "never finishes";

// The worker's module talks through `self`: give it one, and keep the handler it installs.
const page = globalThis as unknown as Record<string, unknown>;
let reply: Reply = () => {};
const scope = { location: { href: "http://localhost/assets/worker.js" }, postMessage: (data: unknown) => reply(data) };
page.self = scope;
await import("../src/features/chat/pdf-text.worker.ts");
const { onmessage: onJob } = scope as unknown as { onmessage: (event: { data: unknown }) => Promise<void> };

const { extractPdfAttachmentText } = await import("../src/features/chat/attachment-content.ts");
const { pdfPasswordNeeded } = await import("../src/lib/pdf-passwords.ts");

let made: { url: string; jobs: number; ended: boolean }[] = [];
let last = Promise.resolve();

function installWorker(start: Start): void {
  made = [];
  page.Worker = class {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror: (() => void) | null = null;
    #log = { url: "", jobs: 0, ended: false };
    constructor(url: URL) {
      if (start === "refused") throw new Error("Refused by the content security policy");
      this.#log.url = String(url);
      made.push(this.#log);
      setTimeout(() => (start === "fails" ? this.onerror?.() : this.onmessage?.({ data: { ready: start !== "lacks PDF.js" } })));
    }
    postMessage(data: unknown) {
      this.#log.jobs++;
      if (start === "never finishes") return;
      const job = structuredClone(data);
      // One `self` for every worker, so one job at a time.
      last = last.then(async () => {
        reply = (answer) => this.onmessage?.({ data: structuredClone(answer) });
        await onJob({ data: job });
      });
    }
    terminate() {
      this.#log.ended = true;
    }
  };
}

test.afterEach(() => {
  Reflect.deleteProperty(page, "Worker");
});

const LOCKED = `/Filter /Standard /V 1 /R 2 /P -4 /O <${"41".repeat(32)}> /U <${"42".repeat(32)}>`;

/** One 200 by 200 page with a ruled 2 by 2 table whose last cell is empty. */
function pdf(title: string, encrypt = ""): File {
  const words = [[20, 150, title], [25, 105, "Region"], [105, 105, "Total"], [25, 85, "North"]] as const;
  const content = [
    ...[20, 100, 180].map((x) => `${x} 80 m ${x} 120 l S`),
    ...[80, 100, 120].map((y) => `20 ${y} m 180 ${y} l S`),
    ...words.map(([x, y, text]) => `BT /F1 10 Tf ${x} ${y} Td (${text}) Tj ET`),
  ].join("\n");
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`,
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
  ];
  let body = "%PDF-1.4\n";
  const offsets = objects.map((object, index) => {
    const offset = body.length;
    body += `${index + 1} 0 obj\n${object}\nendobj\n`;
    return offset;
  });
  const xref = body.length;
  body += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  body += offsets.map((offset) => `${String(offset).padStart(10, "0")} 00000 n \n`).join("");
  body += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R ${encrypt && `/ID [<00> <00>] /Encrypt << ${encrypt} >>`} >>\nstartxref\n${xref}\n%%EOF\n`;
  return new File([body], "report.pdf", { type: "application/pdf" });
}

const text = (title: string) => `## Page 1\n\n${title}\nRegion\tTotal\nNorth\t`;

test("a PDF is read in a worker of its own, which ends with it", async () => {
  installWorker("runs");
  const titles = ["Sales", "Costs", "Staff"];
  assert.deepEqual(await Promise.all(titles.map((title) => extractPdfAttachmentText(pdf(title)))), titles.map(text));
  assert.deepEqual(made.map(({ jobs, ended }) => [jobs, ended]), titles.map(() => [1, true]));
  assert.match(made[0]!.url, /pdf-text\.worker\.ts$/);
});

test("a locked PDF read in a worker still asks for its password", async () => {
  installWorker("runs");
  const locked = (password?: string) =>
    extractPdfAttachmentText(pdf("Sales", LOCKED), { password }).then(() => null, pdfPasswordNeeded);
  assert.equal(await locked(), "needed");
  assert.equal(await locked("guess"), "wrong");
  assert.deepEqual(made.map(({ jobs, ended }) => [jobs, ended]), [[1, true], [1, true]]);
});

for (const start of ["fails", "refused", "lacks PDF.js"] as const) {
  test(`PDFs stay readable when the worker ${start}`, async () => {
    installWorker(start);
    assert.equal(await extractPdfAttachmentText(pdf("Sales")), text("Sales"));
    assert.deepEqual(made.map(({ jobs, ended }) => [jobs, ended]), start === "refused" ? [] : [[0, true]]);
  });
}

test("a PDF that is never finished gives its worker to the next one once removed", async () => {
  installWorker("never finishes");
  const removals = [1, 2, 3].map(() => new AbortController());
  const reads = removals.map(({ signal }) => assert.rejects(extractPdfAttachmentText(pdf("Damaged"), { signal }), { name: "AbortError" }));
  await new Promise((done) => setTimeout(done, 20));
  assert.deepEqual(made.map(({ jobs, ended }) => [jobs, ended]), [[1, false], [1, false]]);
  const started = made;
  installWorker("runs");
  removals[2]!.abort();
  const next = extractPdfAttachmentText(pdf("Sales"));
  removals[0]!.abort();
  assert.equal(await next, text("Sales"));
  removals[1]!.abort();
  await Promise.all(reads);
  assert.deepEqual([started.map(({ ended }) => ended), made.length], [[true, true], 1]);
});
