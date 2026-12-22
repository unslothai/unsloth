// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { openLink } from "@/lib/open-link";
import { useEffect, useState } from "react";

type Destination = string | unknown[] | null | undefined;
type Annotation = { subtype?: string; rect?: number[]; url?: string; dest?: Destination };

export type LinkedPdf = {
  getPage(page: number): Promise<{
    getViewport(options: { scale: number }): {
      width: number;
      height: number;
      convertToViewportRectangle(rect: number[]): number[];
    };
    getAnnotations(): Promise<unknown[]>;
  }>;
  getDestination(name: string): Promise<unknown[] | null>;
  getPageIndex(reference: { num: number; gen: number }): Promise<number>;
};

const MAX_LINKS = 2000;

type PageLink = { box: { left: string; top: string; width: string; height: string }; url?: string; dest?: Destination };

const share = (part: number, whole: number) => `${(part / whole) * 100}%`;

async function linksOf(pdf: LinkedPdf, index: number): Promise<PageLink[]> {
  const page = await pdf.getPage(index + 1);
  const viewport = page.getViewport({ scale: 1 });
  return ((await page.getAnnotations()) as Annotation[])
    .filter(({ subtype, rect, url, dest }) => subtype === "Link" && rect?.length === 4 && (dest || /^(https?|mailto):/i.test(url ?? "")))
    .slice(0, MAX_LINKS)
    .map(({ rect, url, dest }) => {
      const [x1 = 0, y1 = 0, x2 = 0, y2 = 0] = viewport.convertToViewportRectangle(rect ?? []);
      return {
        box: {
          left: share(Math.min(x1, x2), viewport.width),
          top: share(Math.min(y1, y2), viewport.height),
          width: share(Math.abs(x2 - x1), viewport.width),
          height: share(Math.abs(y2 - y1), viewport.height),
        },
        url,
        dest,
      };
    });
}

/** The page a destination names, from 1. */
async function pageOf(pdf: LinkedPdf, dest: Destination): Promise<number | null> {
  const explicit = typeof dest === "string" ? await pdf.getDestination(dest) : dest;
  const target = explicit?.[0];
  if (typeof target === "number") return target + 1;
  return target && typeof target === "object" ? (await pdf.getPageIndex(target as { num: number; gen: number })) + 1 : null;
}

/** Links over a page: an address opens as Unsloth's other links do, a place in the file scrolls there. */
export function PdfLinks({ pdf, index, height, onGoTo }: { pdf: LinkedPdf; index: number; height: number; onGoTo: (page: number) => void }) {
  const [found, setFound] = useState<{ index: number; links: PageLink[] } | null>(null);
  useEffect(() => {
    let live = true;
    linksOf(pdf, index).then(
      (links) => live && setFound({ index, links }),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [pdf, index]);
  if (found?.index !== index || found.links.length === 0) return null;
  return (
    <div className="pointer-events-none absolute inset-x-0 top-0 z-[3]" style={{ height }}>
      {found.links.map(({ box, url, dest }, at) => (
        <a
          // biome-ignore lint/suspicious/noArrayIndexKey: a page's links never reorder
          key={at}
          href={url ?? "#"}
          title={url}
          aria-label={url}
          rel="noopener noreferrer"
          draggable={false}
          onClick={(event) => {
            event.preventDefault();
            if (url) openLink(url);
            else
              void pageOf(pdf, dest).then(
                (page) => page && onGoTo(page),
                () => undefined,
              );
          }}
          className="pointer-events-auto absolute rounded-[2px] outline-none hover:bg-primary/10 focus-visible:ring-2 focus-visible:ring-ring in-[.browser-annotating]:pointer-events-none"
          style={box}
        />
      ))}
    </div>
  );
}
