// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Virtualizer } from "@tanstack/react-virtual";
import { type RefObject, useEffect, useLayoutEffect, useRef } from "react";

/** The item at the top (or start) edge of a virtualized list, and how far into it the edge is. */
export type ListPlace = { index: number; into: number };

/** Where a file was left: by page, slide or cell, or by share of one that flows. */
export type FilePlace = { list?: ListPlace; columns?: ListPlace; sheet?: number; share?: number };

const REPORT_MS = 250;

/** Reports the place once scrolling rests, and when the viewer goes. */
export function usePlaceReport(
  scroller: HTMLElement | null,
  read: () => FilePlace | null,
  report: ((place: FilePlace) => void) | undefined,
): void {
  const latest = useRef({ read, report });
  latest.current = { read, report };
  useEffect(() => {
    if (!scroller) return;
    let timer = 0;
    const tell = () => {
      timer = 0;
      const place = latest.current.read();
      if (place) latest.current.report?.(place);
    };
    const onScroll = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(tell, REPORT_MS);
    };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      scroller.removeEventListener("scroll", onScroll);
      if (!timer) return;
      window.clearTimeout(timer);
      tell();
    };
  }, [scroller]);
}

type List = Pick<Virtualizer<HTMLElement, Element>, "getVirtualItemForOffset">;

export function placeAt(list: List, offset: number): ListPlace | null {
  const item = list.getVirtualItemForOffset(offset);
  return item && item.size > 0 ? { index: item.index, into: (offset - item.start) / item.size } : null;
}

/** Where `place` is once items measure `sizeOf`. Negative `into` is the padding above the first item. */
export function offsetOfPlace(place: ListPlace | null, start: number, sizeOf: (index: number) => number): number {
  if (!place) return 0;
  let offset = start;
  for (let index = 0; index < place.index; index++) offset += sizeOf(index);
  return Math.max(0, offset + place.into * sizeOf(place.index));
}

/** Notes the reader's place as they scroll. A zoom remounts these lists, which would otherwise start over. */
export function useListPlace(
  list: List,
  scroller: HTMLElement | null,
  place: RefObject<ListPlace | null>,
  horizontal = false,
): void {
  useEffect(() => {
    if (!scroller) return;
    const note = () => {
      place.current = placeAt(list, horizontal ? scroller.scrollLeft : scroller.scrollTop);
    };
    scroller.addEventListener("scroll", note, { passive: true });
    return () => scroller.removeEventListener("scroll", note);
  }, [list, scroller, place, horizontal]);
}

/** The first child of `flow` that reaches below `edge`. Children are laid out top to bottom. */
export function childAt(flow: Element, edge: number): Element | undefined {
  let low = 0;
  let high = flow.children.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (flow.children[middle]!.getBoundingClientRect().bottom > edge) high = middle;
    else low = middle + 1;
  }
  return flow.children[low];
}

/** Keeps the block at the top edge there when `layout` changes: text that wraps anew moves by no fixed ratio.
 *  The scroller needs overflow-anchor: none, or browsers that anchor scrolling would move it a second time. */
export function useFlowPlace(scroller: HTMLElement | null, flow: HTMLElement | null, layout: string): void {
  const place = useRef<{ block: Element; into: number } | null>(null);
  useEffect(() => {
    if (!scroller || !flow) return;
    const note = () => {
      const edge = scroller.getBoundingClientRect().top;
      const block = scroller.scrollTop > 0 ? childAt(flow, edge) : undefined;
      const box = block?.getBoundingClientRect();
      place.current = block && box?.height ? { block, into: (edge - box.top) / box.height } : null;
    };
    scroller.addEventListener("scroll", note, { passive: true });
    return () => scroller.removeEventListener("scroll", note);
  }, [scroller, flow]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: `layout` is what moved the blocks
  useLayoutEffect(() => {
    if (!scroller || !place.current?.block.isConnected) return;
    const { block, into } = place.current;
    const box = block.getBoundingClientRect();
    scroller.scrollBy(0, box.top + into * box.height - scroller.getBoundingClientRect().top);
  }, [scroller, layout]);
}
