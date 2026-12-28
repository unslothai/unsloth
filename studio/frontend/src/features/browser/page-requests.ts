// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PageResponse } from "./api";
import type { PageRequest } from "./frame-message";

// Browsers allow 6 HTTP/1.1 connections per host; leave some for Studio.
const MAX_RUNNING = 3;
const MAX_QUEUED = 256;
let running = 0;
const turns = new Set<() => boolean>();

function schedule() {
  for (const startOne of turns) {
    if (running >= MAX_RUNNING) return;
    turns.delete(startOne);
    if (startOne()) turns.add(startOne);
  }
}

type Job = { id: string; request: PageRequest; controller: AbortController };

export function pageRequests(
  send: (page: string, request: PageRequest, signal: AbortSignal) => Promise<PageResponse>,
  reply: (id: string, answer: PageResponse | null) => void,
  pageUrl: () => string | null,
) {
  const open = new Map<string, AbortController>();
  const queue: Job[] = [];
  const startOne = () => {
    while (queue.length) {
      const job = queue.shift() as Job;
      if (job.controller.signal.aborted) continue;
      const page = pageUrl();
      if (!page) {
        open.delete(job.id);
        reply(job.id, null);
        continue;
      }
      running++;
      send(page, job.request, job.controller.signal)
        .catch(() => null)
        .then((answer) => {
          running--;
          if (open.get(job.id) === job.controller) open.delete(job.id);
          if (!job.controller.signal.aborted) reply(job.id, answer);
          schedule();
        });
      break;
    }
    return queue.length > 0;
  };
  return {
    request(id: string, request: PageRequest | null) {
      if (!request || queue.length >= MAX_QUEUED) {
        reply(id, null);
        return;
      }
      const controller = new AbortController();
      open.get(id)?.abort();
      open.set(id, controller);
      queue.push({ id, request, controller });
      turns.add(startOne);
      schedule();
    },
    abort(id: string) {
      const controller = open.get(id);
      controller?.abort();
      open.delete(id);
      // Aborted jobs must not fill the queue.
      const at = queue.findIndex((job) => job.controller === controller);
      if (at >= 0) queue.splice(at, 1);
    },
    stop() {
      for (const controller of open.values()) controller.abort();
      open.clear();
      queue.length = 0;
      turns.delete(startOne);
    },
  };
}
