// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { CodeSourceView } from "@/components/code-source-view";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { Spinner } from "@/components/ui/spinner";
import { useTheme } from "@/features/settings/stores/theme-store";
import { useT } from "@/i18n";
import { openLink } from "@/lib/open-link";
import { scheduleIdleTask } from "@/lib/schedule-idle-task";
import { cn } from "@/lib/utils";
import { memo, useEffect, useLayoutEffect, useState } from "react";
import { fileTextChanged } from "./file-text";
import { type FilePlace, type ListPlace, childAt, useFlowPlace, usePlaceReport } from "./list-place";
import { type FrameLook, type Notebook, type NotebookCell, type NotebookOutput, outputDocument, readNotebook } from "./notebook";
import { queueParse } from "./parse-queue";
import { decodeFileText } from "./text-bytes";

const FIRST_CELLS = 30;
const MORE_CELLS = 20;
const THUMBNAIL_CELLS = 6;
const MAX_FRAME_HEIGHT = 512;
const TEXT_OUTPUT = "max-h-[calc(32rem*var(--ui-space-scale,1))] overflow-auto whitespace-pre px-4 font-mono text-xs leading-relaxed select-text";

/** Same-origin only so its height can be read; it runs no scripts. */
function HtmlOutput({ html }: { html: string }) {
  const t = useT();
  const { resolved } = useTheme();
  const [frame, setFrame] = useState<HTMLIFrameElement | null>(null);
  const [look, setLook] = useState<FrameLook | null>(null);
  const [height, setHeight] = useState(0);
  useLayoutEffect(() => {
    if (!frame) return;
    const style = getComputedStyle(frame);
    setLook({ dark: resolved === "dark", color: style.color, border: style.getPropertyValue("--border") });
  }, [frame, resolved]);
  const watch = (loaded: HTMLIFrameElement) => {
    const page = loaded.contentDocument;
    if (!page?.body) return;
    const measure = () => {
      const { scrollWidth, clientWidth } = page.documentElement;
      const bar = scrollWidth > clientWidth ? 16 : 0;
      setHeight(Math.min(MAX_FRAME_HEIGHT, Math.ceil(page.body.getBoundingClientRect().height) + bar));
    };
    measure();
    new ResizeObserver(measure).observe(page.body);
    fileTextChanged();
    page.addEventListener("click", (event) => {
      const href = (event.target as Element | null)?.closest?.("a")?.getAttribute("href");
      if (!href) return;
      event.preventDefault();
      if (/^(https?|mailto):/i.test(href)) openLink(href);
    });
    page.addEventListener("keydown", (event) => {
      if (!loaded.dispatchEvent(new KeyboardEvent("keydown", event))) event.preventDefault();
    });
  };
  return (
    <div className="ps-4">
      <iframe
        ref={setFrame}
        data-find-frame=""
        title={t("library.preview.cellOutput")}
        sandbox="allow-same-origin"
        referrerPolicy="no-referrer"
        srcDoc={look ? outputDocument(html, look) : undefined}
        onLoad={(event) => watch(event.currentTarget)}
        className="block w-full border-0 bg-transparent text-foreground in-[.browser-annotating]:pointer-events-none"
        style={{ height, colorScheme: look?.dark ? "dark" : "light" }}
      />
    </div>
  );
}

const CODE =
  "h-auto px-4 py-3 [&_[data-streamdown=code-block-header]]:hidden [&_[data-streamdown=code-block-body]_code>span]:before:hidden";
const MARKDOWN = "max-h-none select-text overflow-visible rounded-none border-0 bg-transparent p-0 text-ui-15p5";

// A cell is drawn in one go: a longer one would freeze the page.
const MAX_DRAWN = 50_000;

function CellMarkdown({ text, pictures, thumbnail, className }: { text: string; pictures?: Record<string, string>; thumbnail: boolean; className?: string }) {
  const t = useT();
  return (
    <>
      <MarkdownPreview markdown={text.slice(0, MAX_DRAWN)} pictures={pictures} inert={thumbnail} inlineMath={true} className={cn(MARKDOWN, className)} />
      {text.length > MAX_DRAWN ? <p data-file-cut="" className="pt-2 text-ui-12 text-muted-foreground">{t("library.preview.documentTruncated")}</p> : null}
    </>
  );
}

function Output({ output, thumbnail }: { output: NotebookOutput; thumbnail: boolean }) {
  if (output.kind === "image") {
    return <img src={output.src} alt="" decoding="async" className="ms-4 max-h-[calc(40rem*var(--ui-space-scale,1))] self-start max-w-[calc(100%-1rem)] object-contain" />;
  }
  if (output.kind === "markdown") return <CellMarkdown text={output.text} thumbnail={thumbnail} className="px-4" />;
  if (output.kind === "html" && !thumbnail) return <HtmlOutput html={output.html} />;
  return <pre className={cn(TEXT_OUTPUT, output.kind === "text" && output.error && "text-destructive")}>{output.text}</pre>;
}

const Cell = memo(function Cell({ cell, language, thumbnail }: { cell: NotebookCell; language: string; thumbnail: boolean }) {
  if (cell.kind === "markdown") {
    return (
      <div className="ps-14 pe-4">
        {cell.source.trim() ? <CellMarkdown text={cell.source} pictures={cell.pictures} thumbnail={thumbnail} /> : null}
      </div>
    );
  }
  return (
    <div className="flex">
      <span className="w-14 shrink-0 select-none pt-3 pe-3 text-end font-mono text-xs leading-relaxed text-muted-foreground tabular-nums">
        {cell.count === undefined ? null : `[${cell.count}]`}
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-3">
        {cell.kind === "raw" ? (
          <pre className={cn(TEXT_OUTPUT, "whitespace-pre-wrap text-muted-foreground")}>{cell.source}</pre>
        ) : (
          <div className="rounded-xl bg-muted/60">
            <CodeSourceView code={cell.source} language={language} className={CODE} />
          </div>
        )}
        {cell.outputs.map((output, index) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: a saved notebook's outputs never move
          <Output key={index} output={output} thumbnail={thumbnail} />
        ))}
      </div>
    </div>
  );
});

function placeOf(scroller: HTMLElement, flow: HTMLElement): ListPlace | null {
  const edge = scroller.getBoundingClientRect().top;
  const cell = childAt(flow, edge);
  const box = cell?.getBoundingClientRect();
  return cell && box?.height ? { index: [...flow.children].indexOf(cell), into: (edge - box.top) / box.height } : null;
}

function useStartPlace(scroller: HTMLElement | null, flow: HTMLElement | null, place: ListPlace | undefined): void {
  const [start] = useState(place);
  useLayoutEffect(() => {
    if (!scroller || !flow || !start) return;
    const hold = () => {
      const box = flow.children[start.index]?.getBoundingClientRect();
      if (box) scroller.scrollBy(0, box.top + start.into * box.height - scroller.getBoundingClientRect().top);
    };
    hold();
    const observer = new ResizeObserver(hold);
    observer.observe(flow);
    const stop = () => observer.disconnect();
    const inputs = ["wheel", "pointerdown", "keydown", "touchstart"];
    for (const type of inputs) window.addEventListener(type, stop, { once: true, passive: true, capture: true });
    const timer = window.setTimeout(stop, 3000);
    return () => {
      stop();
      window.clearTimeout(timer);
      for (const type of inputs) window.removeEventListener(type, stop, { capture: true });
    };
  }, [scroller, flow, start]);
}

export default function NotebookView({
  file,
  name,
  scale,
  thumbnail = false,
  startAt,
  onPlace,
}: {
  file: Blob;
  name: string;
  scale: number;
  thumbnail?: boolean;
  startAt?: FilePlace;
  onPlace?: (place: FilePlace) => void;
}) {
  const t = useT();
  const [state, setState] = useState<{ file: Blob; notebook?: Notebook } | null>(null);
  const [scroller, setScroller] = useState<HTMLDivElement | null>(null);
  const [flow, setFlow] = useState<HTMLDivElement | null>(null);
  const [shown, setShown] = useState(thumbnail ? THUMBNAIL_CELLS : FIRST_CELLS + (startAt?.list?.index ?? 0));
  useEffect(() => {
    let cancelled = false;
    const run = async () => readNotebook(decodeFileText(new Uint8Array(await file.arrayBuffer()), name));
    (thumbnail ? queueParse(run, () => cancelled) : run()).then(
      (notebook) => !cancelled && notebook && setState({ file, notebook }),
      () => !cancelled && setState({ file }),
    );
    return () => {
      cancelled = true;
    };
  }, [file, name, thumbnail]);
  const current = state?.file === file ? state : null;
  const notebook = current?.notebook;
  const total = notebook?.cells.length ?? 0;
  useEffect(() => {
    if (thumbnail || shown >= total) return;
    return scheduleIdleTask(() => setShown((count) => count + MORE_CELLS));
  }, [thumbnail, shown, total]);
  useStartPlace(scroller, flow, startAt?.list);
  useFlowPlace(scroller, flow, String(scale));
  usePlaceReport(
    scroller,
    () => {
      const list = scroller && flow && placeOf(scroller, flow);
      return list ? { list } : null;
    },
    onPlace,
  );
  if (current && (!notebook || total === 0)) {
    return (
      <p className="m-auto text-sm text-muted-foreground">
        {t(notebook ? "library.preview.emptyDocument" : "library.preview.cannotPreview")}
      </p>
    );
  }
  if (!notebook) return <Spinner className="m-auto size-6" />;
  return (
    <div ref={setScroller} className="size-full overflow-auto [overflow-anchor:none]">
      <div ref={setFlow} className="mx-auto flex max-w-4xl flex-col gap-5 py-5 pe-4" style={{ zoom: scale }}>
        {notebook.cells.slice(0, shown).map((cell, index) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: a saved notebook's cells never move
          <Cell key={index} cell={cell} language={notebook.language} thumbnail={thumbnail} />
        ))}
      </div>
      {notebook.truncated && shown >= total ? (
        <p data-file-cut="" className="pb-4 text-center text-ui-12 text-muted-foreground">{t("library.preview.documentTruncated")}</p>
      ) : null}
    </div>
  );
}
