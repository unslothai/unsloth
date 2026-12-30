// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { type FindTextIndex, indexPieces } from "@/features/find-in-page/lib/find-text-index";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  type RefObject,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Document, Page, pdfjs, usePageContext } from "react-pdf";
import "react-pdf/dist/Page/TextLayer.css";
import { pdfDataOptions } from "@/lib/pdf-data";
import { pdfPassword } from "@/lib/pdf-passwords";
import { type FileText, pause, useFileText } from "./file-text";
import type { PageTarget } from "./kind";
import { type MarkBox, quoteBoxes } from "./pdf-quote";
import { type FilePlace, type ListPlace, offsetOfPlace, useListPlace, usePlaceReport } from "./list-place";
import { queueParse } from "./parse-queue";
import { PageBox } from "./page-box";
import { type LinkedPdf, PdfLinks } from "./pdf-links";
import { PdfPasswordForm } from "./pdf-password-form";
import { usePdfWorker } from "./use-pdf-worker";
import { useWidth } from "./use-width";

pdfjs.GlobalWorkerOptions.workerSrc = new URL(
  "pdfjs-dist/build/pdf.worker.min.mjs",
  import.meta.url,
).toString();

const MAX_PAGE_WIDTH = 880;
const PAGE_GAP = 16;
const EDGE = 24;
const MAX_CANVAS_PIXELS = 32 * 1024 * 1024;
const MAX_CANVAS_SIDE = 16384;
// PDF.js skips larger images before decoding; a 600dpi letter/A4 scan still fits.
const PDF_OPTIONS = { maxImageSize: 64 * 1024 * 1024, ...pdfDataOptions() };
const MIN_PIXEL_RATIO = 0.1;
const MAX_TEXT_ITEMS = 20_000;
const MAX_PAGE_OPERATIONS = 1_000_000;
const MAX_PDF_PAGES = 10_000;
const clampAspect = (aspect: number) => Math.min(Math.max(aspect, 0.05), 20);

type PdfDocument = {
  getPage(page: number): Promise<{
    getViewport(options: { scale: number }): { width: number; height: number };
    streamTextContent(): ReadableStream<{ items: unknown[] }>;
    getTextContent(): Promise<{ items: unknown[] }>;
  }>;
};

const pageTexts = new WeakMap<object, Map<number, Promise<string>>>();

function pageText(pdf: PdfDocument, index: number): Promise<string> {
  const known = pageTexts.get(pdf) ?? new Map<number, Promise<string>>();
  pageTexts.set(pdf, known);
  let text = known.get(index);
  if (!text) {
    text = pdf
      .getPage(index + 1)
      .then((page) => page.getTextContent())
      .then(({ items }) =>
        (items as { str?: string; hasEOL?: boolean }[]).map(({ str = "", hasEOL }) => (hasEOL ? `${str}\n` : str)).join(""),
      )
      .catch(() => "");
    known.set(index, text);
  }
  return text;
}

function indexTextLayer(page: Element): FindTextIndex {
  const layer = page.querySelector(".textLayer");
  if (!layer) return indexPieces([]);
  const pieces: { node: Text | null; data: string }[] = [];
  const walker = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node instanceof Text) pieces.push({ node, data: node.data });
    else if (node.nodeName === "BR") pieces.push({ node: null, data: "\n" });
  }
  return indexPieces(pieces);
}

const overflowed = new WeakMap<object, Set<number>>();

const shapes = new WeakMap<object, Map<number, number>>();
function shapesOf(pdf: object): Map<number, number> {
  const known = shapes.get(pdf) ?? new Map<number, number>();
  shapes.set(pdf, known);
  return known;
}
const PageOverflow = createContext<() => void>(() => {});

function PdfCanvas() {
  const context = usePageContext();
  const onOverflow = useContext(PageOverflow);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const page = context?.page;
  const scale = context?.scale ?? 1;
  const rotate = context?.rotate ?? 0;
  const ratio = context?.devicePixelRatio ?? 1;
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!page || !canvas) return;
    const viewport = page.getViewport({ scale: scale * ratio, rotation: rotate });
    const shown = page.getViewport({ scale, rotation: rotate });
    canvas.width = viewport.width;
    canvas.height = viewport.height;
    canvas.style.width = `${Math.floor(shown.width)}px`;
    canvas.style.height = `${Math.floor(shown.height)}px`;
    let over = false;
    const task = page.render({
      canvas,
      canvasContext: canvas.getContext("2d", { alpha: false })!,
      viewport,
      annotationMode: pdfjs.AnnotationMode.ENABLE,
      operationsFilter: (index) => {
        if (index < MAX_PAGE_OPERATIONS) return true;
        if (!over) {
          over = true;
          queueMicrotask(() => task.cancel());
        }
        return false;
      },
    });
    task.promise.catch(() => {
      if (!over) return;
      page.cleanup();
      onOverflow();
    });
    return () => {
      task.cancel();
      page.cleanup();
      canvas.width = 0;
      canvas.height = 0;
    };
  }, [page, scale, rotate, ratio, onOverflow]);
  return <canvas ref={canvasRef} className="block select-none" />;
}

function PdfPage({
  pdf,
  index,
  width,
  aspect,
  quote,
  onGoTo,
}: {
  pdf: PdfDocument;
  index: number;
  width: number;
  aspect: number;
  quote?: string;
  onGoTo?: (page: number) => void;
}) {
  const t = useT();
  const boxRef = useRef<HTMLDivElement>(null);
  const [marks, setMarks] = useState<MarkBox[]>([]);
  const [layerDrawn, setLayerDrawn] = useState(0);
  const onLayerDrawn = useCallback(() => setLayerDrawn((n) => n + 1), []);
  useEffect(() => {
    const layer = quote && layerDrawn ? boxRef.current?.querySelector(".textLayer") : null;
    setMarks(layer && quote ? quoteBoxes(layer, quote) : []);
  }, [quote, layerDrawn]);
  const firstMark = useCallback((mark: HTMLSpanElement | null) => mark?.scrollIntoView({ block: "center" }), []);
  const [own, setOwn] = useState<{ index: number; aspect: number } | null>(null);
  useEffect(() => {
    let live = true;
    pdf.getPage(index + 1).then(
      (page) => {
        const viewport = page.getViewport({ scale: 1 });
        shapesOf(pdf).set(index, viewport.height / viewport.width);
        if (live) setOwn({ index, aspect: viewport.height / viewport.width });
      },
      () => live && setOwn({ index, aspect: Number.NaN }),
    );
    return () => {
      live = false;
    };
  }, [pdf, index]);
  // A thumbnail's text cannot be selected, and laying out a dense page's text stops the app for seconds.
  const readable = onGoTo !== undefined;
  const [selectable, setSelectable] = useState<number | null>(null);
  useEffect(() => {
    if (!readable) return;
    let live = true;
    let reader: ReadableStreamDefaultReader<{ items: unknown[] }> | undefined;
    // PDF.js requires an Error to mark its worker-side stream as cancelled.
    // A reasonless cancel closes the browser reader but leaves the worker sending chunks.
    const stop = (reason: string) => {
      const current = reader;
      reader = undefined;
      if (current) void current.cancel(new Error(reason)).catch(() => {});
    };
    void (async () => {
      const page = await pdf.getPage(index + 1);
      if (!live) return;
      const current = page.streamTextContent().getReader();
      reader = current;
      try {
        let items = 0;
        while (live) {
          const chunk = await current.read();
          if (!live) return;
          if (chunk.done) {
            setSelectable(index);
            return;
          }
          items += chunk.value.items.length;
          if (items > MAX_TEXT_ITEMS) {
            stop("Page exceeds the text layer limit");
            return;
          }
        }
      } finally {
        reader = undefined;
        current.releaseLock();
      }
    })().catch(() => {
      // The canvas remains usable when a page has no readable text layer.
    });
    return () => {
      live = false;
      stop("Page left the viewer");
    };
  }, [pdf, index, readable]);
  const [tooLong, setTooLong] = useState<number | null>(null);
  const markOverflow = useCallback(() => {
    const pages = overflowed.get(pdf) ?? new Set<number>();
    overflowed.set(pdf, pages.add(index));
    setTooLong(index);
  }, [pdf, index]);
  const pageAspect = own?.index === index ? own.aspect : null;
  if (pageAspect === null) return <div style={{ height: width * aspect }} />;
  const height = width * pageAspect;
  const ratio = Math.min(
    window.devicePixelRatio || 1,
    Math.sqrt(MAX_CANVAS_PIXELS / (width * height)),
    MAX_CANVAS_SIDE / width,
    MAX_CANVAS_SIDE / height,
  );
  if (!(ratio >= MIN_PIXEL_RATIO) || tooLong === index || overflowed.get(pdf)?.has(index)) {
    return (
      <p className="flex items-center justify-center text-sm text-muted-foreground" style={{ height: width * clampAspect(pageAspect) }}>
        {t("library.preview.cannotPreview")}
      </p>
    );
  }
  return (
    <PageOverflow.Provider value={markOverflow}>
      <div ref={boxRef} className="relative">
      <Page
        pageNumber={index + 1}
        width={width}
        devicePixelRatio={ratio}
        renderMode="custom"
        customRenderer={PdfCanvas}
        renderAnnotationLayer={false}
        renderTextLayer={selectable === index}
        onRenderTextLayerSuccess={onLayerDrawn}
        loading={<div style={{ height }} />}
      />
      {marks.map((mark, i) => (
        <span
          key={`${mark.top}:${mark.left}`}
          ref={i === 0 ? firstMark : undefined}
          data-slot="pdf-quote"
          className="pointer-events-none absolute rounded-sm bg-yellow-300/50 mix-blend-multiply"
          style={{
            left: `${mark.left * 100}%`,
            top: `${mark.top * 100}%`,
            width: `${mark.width * 100}%`,
            height: `${mark.height * 100}%`,
          }}
        />
      ))}
      </div>
      {onGoTo ? <PdfLinks pdf={pdf as unknown as LinkedPdf} index={index} height={height} onGoTo={onGoTo} /> : null}
    </PageOverflow.Provider>
  );
}

function PdfPages({
  pdf,
  pages,
  width,
  aspect,
  scrollElement,
  place,
  target,
  marked,
  onApplied,
  onPage,
}: {
  pdf: PdfDocument;
  pages: number;
  width: number;
  aspect: number;
  scrollElement: HTMLElement | null;
  place: RefObject<ListPlace | null>;
  target?: PageTarget;
  marked?: PageTarget;
  onApplied?: (target: PageTarget) => void;
  onPage?: (page: number) => void;
}) {
  const sizeOf = (index: number) => width * Math.max(aspect, shapesOf(pdf).get(index) ?? 0) + PAGE_GAP;
  // eslint-disable-next-line react-hooks/incompatible-library
  const virtualizer = useVirtualizer({
    count: pages,
    getScrollElement: () => scrollElement,
    estimateSize: sizeOf,
    initialOffset: () => offsetOfPlace(place.current, EDGE, sizeOf),
    paddingStart: EDGE,
    paddingEnd: EDGE - PAGE_GAP,
    overscan: 2,
  });
  useListPlace(virtualizer, scrollElement, place);
  useEffect(() => {
    if (!target) return;
    virtualizer.scrollToIndex(Math.max(0, Math.min(target.page, pages) - 1), { align: "start" });
    onApplied?.(target);
  }, [target, pages, virtualizer, onApplied]);
  const goTo = useCallback(
    (page: number) => virtualizer.scrollToIndex(page - 1, { align: "start" }),
    [virtualizer],
  );
  useEffect(() => {
    if (!scrollElement || !onPage) return;
    const tell = () => {
      const at = virtualizer.getVirtualItemForOffset(scrollElement.scrollTop + scrollElement.clientHeight / 3);
      if (at) onPage(at.index + 1);
    };
    tell();
    scrollElement.addEventListener("scroll", tell, { passive: true });
    return () => scrollElement.removeEventListener("scroll", tell);
  }, [scrollElement, virtualizer, onPage]);
  const searched = onPage !== undefined;
  const text = useMemo(
    (): FileText | null =>
      searched
        ? {
            file: pdf,
            container: () => scrollElement,
            read: async (visit, signal) => {
              for (let index = 0; index < pages && !signal.aborted; index++) {
                const page = await pageText(pdf, index);
                if (signal.aborted) return;
                if (page) visit(String(index), page);
                if (index % 20 === 19 && !(await pause(signal))) return;
              }
            },
            drawn: () =>
              [...(scrollElement?.querySelectorAll<HTMLElement>("[data-index]") ?? [])].map((element) => [element.dataset.index ?? "", element]),
            show: (item) => goTo(Number(item) + 1),
            ahead: (item) => Number(item) >= (virtualizer.getVirtualItemForOffset(scrollElement?.scrollTop ?? 0)?.index ?? 0),
            index: indexTextLayer,
          }
        : null,
    [searched, pdf, pages, scrollElement, virtualizer, goTo],
  );
  useFileText(text);
  return (
    <div className="relative mx-auto" style={{ width, height: virtualizer.getTotalSize() }}>
      {virtualizer.getVirtualItems().map((item) => (
        <div
          key={item.key}
          data-index={item.index}
          ref={virtualizer.measureElement}
          className="absolute top-0 left-0 w-full"
          style={{ transform: `translateY(${item.start}px)`, paddingBottom: PAGE_GAP }}
        >
          <div className="relative bg-white shadow-sm ring-1 ring-black/5" style={{ minHeight: width * aspect }}>
            <PdfPage
              pdf={pdf}
              index={item.index}
              width={width}
              aspect={aspect}
              quote={marked && marked.page === item.index + 1 ? marked.quote : undefined}
              onGoTo={searched ? goTo : undefined}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

/** Waits for a shared parse slot and holds it until `release`, so thumbnails load a few at a time. */
function useParseSlot(enabled: boolean, file: Blob): { ready: boolean; release: () => void } {
  const [ready, setReady] = useState<Blob | null>(null);
  const done = useRef<(() => void) | null>(null);
  const release = useCallback(() => {
    done.current?.();
    done.current = null;
  }, []);
  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    void queueParse(
      () =>
        new Promise<void>((resolve) => {
          done.current = resolve;
          setReady(file);
        }),
      () => cancelled,
    );
    return () => {
      cancelled = true;
      release();
    };
  }, [enabled, file, release]);
  return { ready: !enabled || ready === file, release };
}

export default function PdfView({
  file,
  scale,
  firstPageOnly = false,
  pageTarget,
  onPageTargetDone,
  startAt,
  onPlace,
}: {
  file: Blob;
  scale: number;
  firstPageOnly?: boolean;
  pageTarget?: PageTarget;
  /** The reader moved on from the target: its owner can drop it so a remount doesn't replay it. */
  onPageTargetDone?: () => void;
  startAt?: FilePlace;
  onPlace?: (place: FilePlace) => void;
}) {
  const t = useT();
  const [container, setContainer] = useState<HTMLDivElement | null>(null);
  const available = useWidth(container);
  const [pdf, setPdf] = useState<PdfDocument | null>(null);
  const [pages, setPages] = useState(0);
  const [aspect, setAspect] = useState(1.294);
  const [failed, setFailed] = useState<Blob | null>(null);
  const [locked, setLocked] = useState<{ file: Blob; wrong: boolean; answer: (password: string) => void } | null>(null);
  const asking = locked?.file === file ? locked : null;
  const place = useRef<ListPlace | null>(startAt?.list ?? null);
  usePlaceReport(container, () => place.current && { list: place.current }, onPlace);
  const [page, setPage] = useState(1);
  const width = Math.max(200, Math.min(available, MAX_PAGE_WIDTH)) * scale;
  const slot = useParseSlot(firstPageOnly, file);
  const pdfWorker = usePdfWorker(slot.ready && failed !== file);
  const options = useMemo(
    () => (pdfWorker ? { ...PDF_OPTIONS, ...pdfWorker.options, worker: pdfWorker.worker } : null),
    [pdfWorker],
  );
  // Kept until the reader scrolls after it shows, so remounts land on it and input during loading keeps it.
  const [pending, setPending] = useState(pageTarget);
  const applied = useRef<PageTarget | undefined>(undefined);
  const onApplied = useCallback((target: PageTarget) => {
    applied.current = target;
  }, []);
  const [asked, setAsked] = useState(pageTarget);
  const [marked, setMarked] = useState(pageTarget);
  if (pageTarget !== asked) {
    setAsked(pageTarget);
    if (pageTarget) {
      setPending(pageTarget);
      setMarked(pageTarget);
    }
  }
  const goTo = useCallback((next: number) => setPending({ page: next }), []);
  const release = pending
    ? () => {
        if (applied.current !== pending) return;
        setPending(undefined);
        onPageTargetDone?.();
      }
    : undefined;

  if (failed === file) {
    return <p className="m-auto text-sm text-muted-foreground">{t("library.preview.cannotPreview")}</p>;
  }
  if (!slot.ready || !options) return <div className="size-full bg-muted/60" />;
  const view = (
    <div
      ref={setContainer}
      className="size-full overflow-auto bg-muted/60"
      onWheel={release}
      onPointerDown={release}
      onTouchStart={release}
      onKeyDown={release}
    >
      <Document
        file={file}
        options={options}
        onPassword={(answer, reason) => {
          const wrong = reason === pdfjs.PasswordResponses.INCORRECT_PASSWORD;
          void pdfPassword(file).then((password) => {
            if (password && !wrong) answer(password);
            else if (firstPageOnly) {
              slot.release();
              setFailed(file);
            } else setLocked({ file, wrong, answer });
          });
        }}
        onLoadSuccess={(document) => {
          pdfWorker?.loaded.add(document);
          slot.release();
          setPdf(document);
          setPages(document.numPages);
          void document.getPage(1).then((page) => {
            const viewport = page.getViewport({ scale: 1 });
            setAspect(clampAspect(viewport.height / viewport.width));
          });
        }}
        onLoadError={() => {
          slot.release();
          setFailed(file);
        }}
        loading={
          asking ? (
            <PdfPasswordForm
              file={file}
              wrong={asking.wrong}
              onSubmit={() =>
                void pdfPassword(file).then((password) => {
                  setLocked(null);
                  if (password) asking.answer(password);
                })
              }
              className="pt-24"
            />
          ) : (
            <Spinner className="mx-auto mt-24 size-6" />
          )
        }
      >
        {available > 0 && pdf && (
          <PdfPages
            key={`${width}:${aspect}`}
            pdf={pdf}
            pages={firstPageOnly ? Math.min(pages, 1) : Math.min(pages, MAX_PDF_PAGES)}
            width={width}
            aspect={aspect}
            scrollElement={container}
            place={place}
            target={firstPageOnly ? undefined : pending}
            marked={firstPageOnly ? undefined : marked}
            onApplied={onApplied}
            onPage={firstPageOnly ? undefined : setPage}
          />
        )}
        {available > 0 && pdf && !firstPageOnly && pages > MAX_PDF_PAGES && (
          <p className="pb-6 text-center text-ui-12 text-muted-foreground">{t("library.preview.documentTruncated")}</p>
        )}
      </Document>
    </div>
  );
  if (firstPageOnly) return view;
  return (
    <div className="group/pdf relative size-full">
      {view}
      {pdf && pages > 1 ? <PageBox page={page} pages={Math.min(pages, MAX_PDF_PAGES)} scroller={container} onGoTo={goTo} /> : null}
    </div>
  );
}
