// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** `zipSync` in a worker, so a big export does not freeze the page; on the page if no worker runs. */
export function zipFiles(
  files: Record<string, Uint8Array>,
): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    let worker: Worker | undefined;
    const zipHere = () => {
      worker?.terminate();
      import("fflate")
        .then(({ zipSync }) => zipSync(files))
        .then(resolve, reject);
    };
    try {
      worker = new Worker(new URL("./zip.worker.ts", import.meta.url), {
        type: "module",
      });
      worker.onerror = zipHere;
      worker.onmessageerror = zipHere;
      worker.onmessage = ({ data }: MessageEvent<Uint8Array>) => {
        worker?.terminate();
        resolve(data);
      };
      worker.postMessage(files);
    } catch {
      zipHere();
    }
  });
}
