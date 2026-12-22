// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { useEffect, useRef, useState } from "react";

const REST_MS = 1200;

/** "3 / 12" in the corner while the reader moves or points at the PDF; type a page to go there. */
export function PageBox({
  page,
  pages,
  scroller,
  onGoTo,
}: {
  page: number;
  pages: number;
  scroller: HTMLElement | null;
  onGoTo: (page: number) => void;
}) {
  const t = useT();
  const inputRef = useRef<HTMLInputElement>(null);
  const [typed, setTyped] = useState<string | null>(null);
  const [moving, setMoving] = useState(false);
  useEffect(() => {
    if (!scroller) return;
    let timer = 0;
    const onScroll = () => {
      setMoving(true);
      window.clearTimeout(timer);
      timer = window.setTimeout(() => setMoving(false), REST_MS);
    };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.clearTimeout(timer);
      scroller.removeEventListener("scroll", onScroll);
    };
  }, [scroller]);
  return (
    <form
      data-find-skip=""
      data-moving={moving || undefined}
      onSubmit={(event) => {
        event.preventDefault();
        const next = Number.parseInt(typed ?? "", 10);
        if (next > 0) onGoTo(Math.min(next, pages));
        inputRef.current?.blur();
      }}
      className="absolute right-5 bottom-4 z-[5] flex h-8 items-center gap-1 rounded-full border border-border bg-background px-3 text-ui-13 text-muted-foreground tabular-nums opacity-0 shadow-sm transition-opacity duration-150 focus-within:opacity-100 group-hover/pdf:opacity-100 data-moving:opacity-100 in-[.browser-annotating]:hidden"
    >
      <input
        ref={inputRef}
        value={typed ?? String(page)}
        onChange={(event) => setTyped(event.target.value.replace(/\D/g, "").slice(0, 5))}
        onFocus={(event) => event.currentTarget.select()}
        onBlur={() => setTyped(null)}
        onKeyDown={(event) => {
          if (event.key !== "Escape") return;
          event.stopPropagation();
          event.currentTarget.blur();
        }}
        inputMode="numeric"
        aria-label={t("library.preview.goToPage")}
        title={t("library.preview.goToPage")}
        style={{ width: `${Math.max(2, String(pages).length) + 0.5}ch` }}
        className="rounded-sm bg-transparent text-right text-foreground outline-none focus-visible:bg-muted"
      />
      <span>/ {pages}</span>
    </form>
  );
}
