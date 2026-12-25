// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PdfText } from "./pdf-text";

const START_TIMEOUT_MS = 10_000;

type Reply = { ready?: true; read?: PdfText; error?: { name: string; message: string; code?: number } };

function readInWorker(file: Blob, password?: string): Promise<PdfText> {
  return new Promise((resolve, reject) => {
    let worker: Worker | undefined;
    const end = () => {
      clearTimeout(timer);
      worker?.terminate();
    };
    const readHere = () => {
      end();
      import("./pdf-text").then(({ readPdfText }) => readPdfText(file, password)).then(resolve, reject);
    };
    const timer = setTimeout(readHere, START_TIMEOUT_MS);
    try {
      worker = new Worker(new URL("./pdf-text.worker.ts", import.meta.url), { type: "module" });
    } catch {
      readHere();
      return;
    }
    worker.onerror = readHere;
    worker.onmessage = ({ data: { ready, read, error } }: MessageEvent<Reply>) => {
      if (ready) {
        clearTimeout(timer);
        worker!.onerror = null;
        worker!.postMessage({ file, password });
      } else if (read) {
        end();
        resolve(read);
      } else if (error) {
        end();
        reject(Object.assign(new Error(error.message), error));
      }
    };
  });
}

// Every worker holds its own images, so a folder of PDFs is not read all at once.
const MAX_WORKERS = 2;
let reading = 0;
const waiting: (() => void)[] = [];

/** Reads a PDF's text in a worker of its own: on this thread a long one freezes the page, and a damaged one that
 *  PDF.js never finishes freezes it for good. Where no worker starts, it is read here. */
export async function readPdf(file: Blob, password?: string): Promise<PdfText> {
  if (reading < MAX_WORKERS) reading++;
  else await new Promise<void>((next) => waiting.push(next));
  try {
    return await readInWorker(file, password);
  } finally {
    const next = waiting.shift();
    if (next) next();
    else reading--;
  }
}
