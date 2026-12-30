// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useState } from "react";

export interface RowDownload {
  /** Still to download; 0 when everything is on this computer. */
  bytes: number;
  /** Already on this computer, with the files that lie in other repositories. */
  here?: number;
  /** The file of a repository with several that the size is for. */
  file?: string;
}

type AskRowDownload = (id: string) => Promise<RowDownload | null>;

const AT_ONCE = 2;

/** Asks for the rows in view only, two at a time, each once until `renew`. */
export class RowDownloadQueue {
  private ask: AskRowDownload | null = null;
  private readonly inView = new Map<string, number>();
  private readonly asked = new Set<string>();
  private readonly publish: (sizes: ReadonlyMap<string, RowDownload>) => void;
  private sizes: ReadonlyMap<string, RowDownload> = new Map();
  private running = 0;
  private round = 0;

  constructor(publish: (sizes: ReadonlyMap<string, RowDownload>) => void) {
    this.publish = publish;
  }

  /** Known sizes stay up while the rows in view are asked again. */
  renew(ask: AskRowDownload | null): void {
    this.ask = ask;
    this.round += 1;
    this.asked.clear();
    this.next();
  }

  show(id: string): void {
    this.inView.set(id, (this.inView.get(id) ?? 0) + 1);
    this.next();
  }

  hide(id: string): void {
    const left = (this.inView.get(id) ?? 0) - 1;
    if (left > 0) this.inView.set(id, left);
    else this.inView.delete(id);
  }

  private next(): void {
    const { ask, round } = this;
    if (!ask) return;
    for (const id of this.inView.keys()) {
      if (this.running >= AT_ONCE) return;
      if (this.asked.has(id)) continue;
      this.asked.add(id);
      this.running += 1;
      ask(id)
        .catch(() => null)
        .then((found) => {
          this.running -= 1;
          if (round === this.round) this.keep(id, found);
          this.next();
        });
    }
  }

  private keep(id: string, found: RowDownload | null): void {
    const known = this.sizes.get(id);
    if (known?.bytes === found?.bytes && known?.here === found?.here && known?.file === found?.file) return;
    const sizes = new Map(this.sizes);
    if (found) sizes.set(id, found);
    else sizes.delete(id);
    this.sizes = sizes;
    this.publish(sizes);
  }
}

const ROW_ATTRIBUTE = "data-download-row";

/** Tells the queue which rows are in view; a row that leaves the list leaves the queue. */
export function watchRows(queue: Pick<RowDownloadQueue, "show" | "hide">) {
  if (typeof IntersectionObserver === "undefined") return null;
  const shown = new Map<Element, string>();
  const hide = (row: Element) => {
    const id = shown.get(row);
    if (id === undefined) return;
    shown.delete(row);
    queue.hide(id);
  };
  const observer = new IntersectionObserver((entries) => {
    for (const { target, isIntersecting } of entries) {
      const id = target.getAttribute(ROW_ATTRIBUTE);
      if (!isIntersecting) hide(target);
      else if (id && !shown.has(target)) {
        shown.set(target, id);
        queue.show(id);
      }
    }
  });
  return {
    watch(row: Element) {
      observer.observe(row);
      return () => {
        observer.unobserve(row);
        hide(row);
      };
    },
  };
}

/** `ask` must keep its identity while its answers stay the same; null asks nothing. */
export function useRowDownloads(ask: AskRowDownload | null) {
  const [sizes, setSizes] = useState<ReadonlyMap<string, RowDownload>>(() => new Map());
  const [queue] = useState(() => new RowDownloadQueue(setSizes));
  const [rows] = useState(() => watchRows(queue));
  useEffect(() => {
    queue.renew(ask);
    return () => queue.renew(null);
  }, [queue, ask]);
  const rowRef = useCallback((row: HTMLElement | null) => (row ? rows?.watch(row) : undefined), [rows]);
  return { sizes, rowRef };
}
