// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PdfText } from "./pdf-text";

const START_TIMEOUT_MS = 10_000;

type Reply = { ready?: boolean; read?: PdfText; error?: { name: string; message: string; code?: number } };

function readInWorker(file: Blob, password?: string, signal?: AbortSignal): Promise<PdfText> {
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
    signal?.addEventListener("abort", () => {
      end();
      reject(signal.reason);
    });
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
      } else if (ready === false) {
        readHere();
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

// Each worker holds its own page images.
const MAX_WORKERS = 2;
let reading = 0;
const waiting: (() => void)[] = [];

/** Reads in a worker of its own, since PDF.js never finishes some damaged files; reads here if none starts. */
export async function readPdf(file: Blob, password?: string, signal?: AbortSignal): Promise<PdfText> {
  signal?.throwIfAborted();
  if (reading < MAX_WORKERS) reading++;
  else
    await new Promise<void>((next, stop) => {
      waiting.push(next);
      signal?.addEventListener("abort", () => {
        const at = waiting.indexOf(next);
        if (at < 0) return;
        waiting.splice(at, 1);
        stop(signal.reason);
      });
    });
  try {
    signal?.throwIfAborted();
    return await readInWorker(file, password, signal);
  } finally {
    const next = waiting.shift();
    if (next) next();
    else reading--;
  }
}
