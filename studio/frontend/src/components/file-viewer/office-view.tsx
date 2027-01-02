// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Spinner } from "@/components/ui/spinner";
import { repackDocxPreviewArchive } from "@/features/chat";
import { useT } from "@/i18n";
import { openLink } from "@/lib/open-link";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { cn } from "@/lib/utils";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  type CSSProperties,
  type MouseEvent,
  type RefObject,
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { BLOCK_SEPARATOR } from "@/features/find-in-page/lib/find-text-index";
import { type FileText, pause, useFileText } from "./file-text";
import { type DocumentKind, sheetDelimiter } from "./kind";
import {
  type FilePlace,
  type ListPlace,
  offsetOfPlace,
  useFlowPlace,
  useListPlace,
  usePlaceReport,
} from "./list-place";
import { queueParse } from "./parse-queue";
import { decodeFileText } from "./text-bytes";
import { useWidth } from "./use-width";
import {
  DEFAULT_COLUMN_WIDTH,
  type Deck,
  type Sheet,
  type SheetCell,
  type SheetLimits,
  type Slide,
  type SlideBox,
  columnIndex,
  cellsText,
  columnName,
  picturePixels,
  readDelimited,
  readPptx,
  readXlsx,
  withDelimiter,
} from "./office";

type Parsed =
  | { kind: "docx"; html: string; numbered: boolean; truncated: boolean; header: string; footer: string }
  | { kind: "sheet"; sheets: Sheet[] }
  | { kind: "slides"; deck: Deck };

async function parse(
  file: Blob,
  kind: DocumentKind,
  name: string,
  contentType: string,
  signal: AbortSignal,
  thumbnail = false,
): Promise<Parsed> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (kind === "docx") {
    const { default: mammoth } = await import("mammoth");
    const repacked = thumbnail
      ? repackDocxPreviewArchive(name, bytes, THUMBNAIL_DOCX_PARAGRAPHS, { keptImagesOnly: true })
      : repackDocxPreviewArchive(name, bytes, MAX_DOCX_PARAGRAPHS);
    let dropped = false;
    let pixelsLeft = MAX_DOCX_PIXELS;
    const convertImage = mammoth.images.imgElement(async (image) => {
      const pixels = picturePixels(new Uint8Array(await image.readAsArrayBuffer()));
      if (pixels !== undefined && pixels <= pixelsLeft) {
        pixelsLeft -= pixels;
        return { src: `data:${image.contentType};base64,${await image.readAsBase64String()}` };
      }
      dropped = true;
      return { src: "" };
    });
    const { value } = await mammoth.convertToHtml({ arrayBuffer: repacked.archive.buffer as ArrayBuffer }, { convertImage, idPrefix: "docx-", styleMap: DOCX_STYLES });
    const { html, truncated } = thumbnail
      ? sanitizeDocxHtml(value, THUMBNAIL_DOCX_ELEMENTS, { links: false })
      : sanitizeDocxHtml(value, MAX_DOCX_ELEMENTS);
    const { numbered, header, footer } = repacked;
    return { kind, html, numbered, header, footer, truncated: truncated || repacked.truncated || dropped };
  }
  if (kind === "slides") {
    if (!thumbnail) return { kind, deck: await readPptx(bytes, { signal }) };
    return { kind, deck: { ...(await readPptx(bytes, { maxSlides: 1, signal })), truncated: false } };
  }
  // A card shows the top-left of the first sheet; later tabs keep their names only.
  const limits = thumbnail ? THUMBNAIL_SHEET_LIMITS : undefined;
  const named = sheetDelimiter(name, contentType);
  if (named) {
    const cut = thumbnail && bytes.length > THUMBNAIL_TEXT_BYTES;
    const text = decodeFileText(cut ? bytes.subarray(0, THUMBNAIL_TEXT_BYTES) : bytes, name, cut);
    const cells = named === "," ? withDelimiter(text) : { text, delimiter: named };
    return { kind: "sheet", sheets: [untruncated(readDelimited(cells.text, cells.delimiter, name, limits), thumbnail)] };
  }
  return { kind: "sheet", sheets: (await readXlsx(bytes, limits, { signal })).map((sheet) => untruncated(sheet, thumbnail)) };
}

const DOCX_STYLES = ["p[style-name='Title'] => h1:fresh", "p[style-name='Subtitle'] => h3:fresh"];

const DOCX_TAGS = new Set(
  "p h1 h2 h3 h4 h5 h6 strong b em i u s sup sub a img br ul ol li table thead tbody tr td th blockquote pre code span div hr".split(" "),
);
const DOCX_ATTRIBUTES = new Set(["href", "src", "alt", "id", "colspan", "rowspan"]);

const MAX_DOCX_PARAGRAPHS = 20_000;
const MAX_DOCX_ELEMENTS = 50_000;
const MAX_DOCX_PIXELS = 128 * 1024 * 1024;
const THUMBNAIL_DOCX_PARAGRAPHS = 60;
const THUMBNAIL_DOCX_ELEMENTS = 2_000;
const THUMBNAIL_SHEET_LIMITS: SheetLimits = { sheets: 1, rows: 60, columns: 30, extraNames: 8 };
const THUMBNAIL_TEXT_BYTES = 256 * 1024;

// A thumbnail cut is expected, so it shows no truncation note.
function untruncated(sheet: Sheet, thumbnail: boolean): Sheet {
  return thumbnail ? { ...sheet, truncated: false } : sheet;
}

// A thumbnail sits inside a button, so it drops links: interactive content cannot nest there.
function sanitizeDocxHtml(
  html: string,
  maxElements: number,
  { links = true } = {},
): { html: string; truncated: boolean } {
  // Cut before parsing: mammoth escapes each < in text, so every one left is a tag.
  const opening = /<[a-z]/gi;
  let cut = -1;
  for (let count = 0; opening.exec(html); count++) {
    if (count === maxElements) {
      cut = opening.lastIndex - 2;
      break;
    }
  }
  const kept = cut === -1 ? html : html.slice(0, cut);
  const doc = new DOMParser().parseFromString(`<body>${kept}</body>`, "text/html");
  for (const element of Array.from(doc.body.querySelectorAll("*"))) {
    if (element.localName === "input") {
      element.replaceWith(element.hasAttribute("checked") ? "☒" : "☐");
      continue;
    }
    if (!DOCX_TAGS.has(element.localName)) {
      element.replaceWith(...Array.from(element.childNodes));
      continue;
    }
    for (const attr of Array.from(element.attributes)) {
      const value = attr.value.trim().toLowerCase();
      const unsafe =
        !DOCX_ATTRIBUTES.has(attr.name) ||
        (attr.name === "href" && (!links || !/^(https?:|mailto:|#)/.test(value))) ||
        (attr.name === "src" && !value.startsWith("data:image/"));
      if (unsafe) element.removeAttribute(attr.name);
    }
  }
  return { html: doc.body.innerHTML, truncated: cut !== -1 };
}

const DOCX_PAGE_WIDTH = 816;

type Placed = { startAt?: FilePlace; onPlace?: (place: FilePlace) => void };

const DOCX_MARGIN = "whitespace-pre-line text-ui-13 text-neutral-500";

function DocxView({
  html,
  numbered,
  header,
  footer,
  truncated,
  scale,
  startAt,
  onPlace,
}: Omit<Extract<Parsed, { kind: "docx" }>, "kind"> & { scale: number } & Placed) {
  const t = useT();
  const [container, setContainer] = useState<HTMLDivElement | null>(null);
  const available = useWidth(container);
  const pageWidth = Math.max(200, Math.min(available, DOCX_PAGE_WIDTH * useUiSpaceScale()));
  usePlaceReport(container, () => container && { share: container.scrollTop / container.scrollHeight }, onPlace);
  const share = useRef(startAt?.share);
  useLayoutEffect(() => {
    if (!container || !available || !share.current) return;
    container.scrollTop = share.current * container.scrollHeight;
    share.current = undefined;
  }, [container, available]);
  const [page, setPage] = useState<HTMLElement | null>(null);
  const markup = useMemo(() => ({ __html: html }), [html]);
  useFlowPlace(container, page, `${pageWidth}:${scale}`);
  const onClick = (event: MouseEvent<HTMLDivElement>) => {
    const link = (event.target as Element).closest("a");
    const href = link?.getAttribute("href");
    if (!href) return;
    event.preventDefault();
    if (href.startsWith("#")) {
      event.currentTarget.querySelector(`[id="${CSS.escape(href.slice(1))}"]`)?.scrollIntoView();
    } else {
      openLink(href);
    }
  };
  return (
    <div ref={setContainer} className="size-full overflow-auto bg-muted/60 py-6 [overflow-anchor:none]">
      <article
        onClick={onClick}
        style={{ zoom: scale, width: pageWidth }}
        className="mx-auto min-h-full select-text bg-white px-[clamp(24px,8%,80px)] py-16 text-ui-15 leading-relaxed text-neutral-900 shadow-sm ring-1 ring-black/5 [&_a]:text-blue-700 [&_a]:underline [&_h1]:mb-3 [&_h1]:text-2xl [&_h1]:font-semibold [&_h2]:mt-5 [&_h2]:mb-2 [&_h2]:text-xl [&_h2]:font-semibold [&_h3]:mt-4 [&_h3]:mb-2 [&_h3]:text-lg [&_h3]:font-semibold [&_img]:inline-block [&_img]:max-w-full [&_li]:my-1 [&_ol]:mb-3 [&_ol]:list-decimal [&_ol]:pl-7 [&_p]:mb-2.5 [&_table]:my-3 [&_table]:border-collapse [&_td]:border [&_td]:border-neutral-300 [&_td]:px-2 [&_td]:py-1 [&_td]:align-top [&_th]:border [&_th]:border-neutral-300 [&_th]:px-2 [&_th]:py-1 [&_ul]:mb-3 [&_ul]:list-disc [&_ul]:pl-7"
      >
        {header ? <header className={cn(DOCX_MARGIN, "mb-8")}>{header}</header> : null}
        <div
          ref={setPage}
          className={numbered ? "[&_ol>li:not([id],li[id]_li)]:list-none" : undefined}
          dangerouslySetInnerHTML={markup}
        />
        {footer ? <footer className={cn(DOCX_MARGIN, "mt-10 border-t border-neutral-200 pt-3")}>{footer}</footer> : null}
      </article>
      {truncated && (
        <p data-file-cut="" className="mt-4 text-center text-ui-12 text-muted-foreground">{t("library.preview.documentTruncated")}</p>
      )}
    </div>
  );
}

const ROW_HEIGHT = 28;
const ROW_HEADER_WIDTH = 48;

const CELL = "h-7 border-r border-b border-border px-2 whitespace-nowrap overflow-hidden text-ellipsis";
const HEADER = `${CELL} sticky bg-muted font-normal text-muted-foreground text-center`;

const SheetRow = memo(function SheetRow({
  r,
  row,
  columns,
  start,
  end,
  left,
  right,
}: {
  r: number;
  row: (SheetCell | undefined)[] | undefined;
  columns: number[];
  start: number;
  end: number;
  left: boolean;
  right: boolean;
}) {
  const cells = [];
  for (let i = start; i < end; i++) {
    const index = columns[i]!;
    const value = row?.[index];
    let className = CELL;
    if (value?.numeric) className += " text-right";
    if (value?.bold) className += " font-semibold";
    if (value?.italic) className += " italic";
    cells.push(
      <td key={index} title={value && value.text.length > 12 ? value.text : undefined} className={className}>
        {value?.text}
      </td>,
    );
  }
  return (
    <tr>
      <th className={`${HEADER} left-0 z-10`}>{r + 1}</th>
      {left && <td className="p-0" />}
      {cells}
      {right && <td className="p-0" />}
    </tr>
  );
});

type SheetPlace = { rows: RefObject<ListPlace | null>; columns: RefObject<ListPlace | null> };
type SheetSpot = { sheet: number; row: number; column: number };
type DrawnGrid = { scroller: HTMLElement; firstRow: number; cells: () => [row: number, column: number, cell: Element][] };

function SheetGrid({
  sheet,
  named,
  scale,
  uiScale,
  place,
  target,
  onTargetShown,
  drawn,
  onRest,
}: {
  sheet: Sheet;
  named: boolean;
  scale: number;
  uiScale: number;
  place: SheetPlace;
  target?: SheetSpot;
  onTargetShown: () => void;
  drawn: RefObject<DrawnGrid | null>;
  onRest: () => void;
}) {
  const [scroller, setScroller] = useState<HTMLDivElement | null>(null);
  usePlaceReport(scroller, () => ({}), onRest);
  const rowHeight = ROW_HEIGHT * uiScale * scale;
  const headerWidth = ROW_HEADER_WIDTH * uiScale;
  const { visibleColumns, visibleRows, widths, rowCount } = useMemo(() => {
    const columns = Math.max(
      1,
      sheet.rows.reduce((max, row) => Math.max(max, row?.length ?? 0), sheet.widths.length),
    );
    const rowCount = Math.max(sheet.rows.length, 1);
    const visibleColumns = Array.from({ length: columns }, (_, index) => index).filter(
      (index) => !sheet.hidden?.columns.has(index),
    );
    const visibleRows = sheet.hidden?.rows.size
      ? Array.from({ length: rowCount }, (_, index) => index).filter((index) => !sheet.hidden!.rows.has(index))
      : null;
    const widths = visibleColumns.map((index) => (sheet.widths[index] ?? DEFAULT_COLUMN_WIDTH) * uiScale);
    return { visibleColumns, visibleRows, widths, rowCount };
  }, [sheet, uiScale]);
  const tableWidth = useMemo(() => widths.reduce((sum, width) => sum + width, headerWidth), [widths, headerWidth]);
  // eslint-disable-next-line react-hooks/incompatible-library
  const virtualizer = useVirtualizer({
    count: visibleRows?.length ?? rowCount,
    getScrollElement: () => scroller,
    estimateSize: () => rowHeight,
    initialOffset: () => offsetOfPlace(place.rows.current, rowHeight, () => rowHeight),
    paddingStart: rowHeight,
    overscan: 6,
  });
  const columnVirtualizer = useVirtualizer({
    horizontal: true,
    count: visibleColumns.length,
    getScrollElement: () => scroller,
    estimateSize: (index) => widths[index]! * scale,
    initialOffset: () =>
      offsetOfPlace(place.columns.current, headerWidth * scale, (index) => (widths[index] ?? 0) * scale),
    paddingStart: headerWidth * scale,
    overscan: 4,
  });
  useListPlace(virtualizer, scroller, place.rows);
  useListPlace(columnVirtualizer, scroller, place.columns, true);
  const items = virtualizer.getVirtualItems();
  const before = ((items[0]?.start ?? 0) - rowHeight) / scale;
  const after = (virtualizer.getTotalSize() - (items.at(-1)?.end ?? 0)) / scale;
  const columnItems = columnVirtualizer.getVirtualItems();
  const left = ((columnItems[0]?.start ?? headerWidth * scale) - headerWidth * scale) / scale;
  const right = (columnVirtualizer.getTotalSize() - (columnItems.at(-1)?.end ?? headerWidth * scale)) / scale;
  const start = columnItems[0]?.index ?? 0;
  const end = (columnItems.at(-1)?.index ?? -1) + 1;
  useEffect(() => {
    if (!target || !scroller) return;
    const row = visibleRows ? visibleRows.indexOf(target.row) : target.row;
    const column = visibleColumns.indexOf(target.column);
    if (row >= 0) virtualizer.scrollToIndex(row, { align: "center" });
    if (column >= 0) columnVirtualizer.scrollToIndex(column, { align: "auto" });
    onTargetShown();
  }, [target, onTargetShown, scroller, visibleRows, visibleColumns, virtualizer, columnVirtualizer]);
  useEffect(() => {
    if (!scroller) return;
    const at = virtualizer.getVirtualItemForOffset(scroller.scrollTop + rowHeight)?.index ?? 0;
    drawn.current = {
      scroller,
      firstRow: visibleRows?.[at] ?? at,
      cells: () =>
        [...scroller.querySelectorAll<HTMLTableRowElement>("tbody > tr")].flatMap((element) => {
          const row = Number.parseInt(element.cells[0]?.textContent ?? "", 10) - 1;
          if (!(row >= 0)) return [];
          const cells = [...element.cells].slice(left > 0 ? 2 : 1, (left > 0 ? 2 : 1) + end - start);
          return cells.map((cell, index): [number, number, Element] => [row, visibleColumns[start + index]!, cell]);
        }),
    };
    return () => {
      drawn.current = null;
    };
  });
  return (
    <div ref={setScroller} data-sheet={named ? sheet.name : undefined} className="min-h-0 flex-1 overflow-auto">
      <table
        className="border-separate border-spacing-0 text-ui-13 tabular-nums"
        style={{ zoom: scale, tableLayout: "fixed", width: tableWidth } as CSSProperties}
      >
        <colgroup>
          <col style={{ width: headerWidth }} />
          {left > 0 && <col style={{ width: left }} />}
          {columnItems.map((item) => (
            <col key={item.index} style={{ width: widths[item.index] }} />
          ))}
          {right > 0 && <col style={{ width: right }} />}
        </colgroup>
        <thead>
          <tr>
            <th className={`${HEADER} top-0 left-0 z-20`} />
            {left > 0 && <th className="p-0" />}
            {columnItems.map((item) => {
              const index = visibleColumns[item.index]!;
              return (
                <th key={index} className={`${HEADER} top-0 z-10`}>
                  {columnName(index)}
                </th>
              );
            })}
            {right > 0 && <th className="p-0" />}
          </tr>
        </thead>
        <tbody>
          {before > 0 && <tr style={{ height: before }} />}
          {items.map((item) => {
            const r = visibleRows?.[item.index] ?? item.index;
            return (
              <SheetRow
                key={r}
                r={r}
                row={sheet.rows[r]}
                columns={visibleColumns}
                start={start}
                end={end}
                left={left > 0}
                right={right > 0}
              />
            );
          })}
          {after > 0 && <tr style={{ height: after }} />}
        </tbody>
      </table>
    </div>
  );
}

const CELLS_PER_PAUSE = 20_000;

async function readCells(sheets: Sheet[], visit: (item: string, text: string) => void, signal: AbortSignal): Promise<void> {
  let cells = 0;
  for (const [at, { rows, hidden }] of sheets.entries()) {
    for (const [r, row] of rows.entries()) {
      if (!row || hidden?.rows.has(r)) continue;
      for (const [c, cell] of row.entries()) if (cell?.text && !hidden?.columns.has(c)) visit(`${at}:${r}:${c}`, cell.text);
      cells += row.length;
      if (cells < CELLS_PER_PAUSE) continue;
      cells = 0;
      if (!(await pause(signal))) return;
    }
  }
}

const spotOf = (item: string): SheetSpot => {
  const [sheet = 0, row = 0, column = 0] = item.split(":").map(Number);
  return { sheet, row, column };
};

function SheetView({
  sheets,
  tabs,
  scale,
  thumbnail = false,
  startAt,
  onPlace,
}: {
  sheets: Sheet[];
  tabs: boolean;
  scale: number;
  /** Tabs as labels: a thumbnail sits inside a button. */
  thumbnail?: boolean;
} & Placed) {
  const t = useT();
  const uiScale = useUiSpaceScale();
  const [active, setActive] = useState(() => (startAt?.sheet && startAt.sheet < sheets.length ? startAt.sheet : 0));
  const [target, setTarget] = useState<SheetSpot | undefined>(undefined);
  const onTargetShown = useCallback(() => setTarget(undefined), []);
  const drawn = useRef<DrawnGrid | null>(null);
  const activeRef = useRef(active);
  activeRef.current = active;
  const text = useMemo(
    (): FileText | null =>
      thumbnail
        ? null
        : {
            file: sheets,
            container: () => drawn.current?.scroller ?? null,
            read: (visit, signal) => readCells(sheets, visit, signal),
            drawn: () => (drawn.current?.cells() ?? []).map(([row, column, cell]) => [`${activeRef.current}:${row}:${column}`, cell]),
            show: (item) => {
              const spot = spotOf(item);
              setActive(spot.sheet);
              setTarget(spot);
            },
            cell: (name, row, column) => {
              const sheet = Math.max(0, sheets.findIndex((sheet) => sheet.name === name));
              return [sheet, row === null ? (drawn.current?.firstRow ?? 0) : row - 1, column === null ? -1 : columnIndex(column)].join(":");
            },
            cellsText: (name, rows, columns) => {
              const sheet = sheets.find((sheet) => sheet.name === name) ?? sheets[activeRef.current];
              return sheet ? cellsText(sheet, rows, columns) : "";
            },
            cut: sheets.some((sheet) => sheet.truncated),
            ahead: (item) => {
              const { sheet, row } = spotOf(item);
              return sheet > activeRef.current || (sheet === activeRef.current && row >= (drawn.current?.firstRow ?? 0));
            },
          },
    [sheets, thumbnail],
  );
  useFileText(text);
  const places = useMemo(
    () =>
      sheets.map((_, index): SheetPlace => {
        const left = index === (startAt?.sheet ?? 0) ? startAt : undefined;
        return { rows: { current: left?.list ?? null }, columns: { current: left?.columns ?? null } };
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only where it opens
    [sheets],
  );
  const report = () => {
    const place = places[active];
    onPlace?.({ sheet: active, list: place?.rows.current ?? undefined, columns: place?.columns.current ?? undefined });
  };
  const reportRef = useRef(report);
  reportRef.current = report;
  // biome-ignore lint/correctness/useExhaustiveDependencies: a change of sheet is a change of place
  useEffect(() => reportRef.current(), [active]);
  const sheet = sheets[active] ?? sheets[0];
  if (!sheet) return <p className="m-auto text-sm text-muted-foreground">{t("library.preview.emptyDocument")}</p>;
  return (
    <div className="flex size-full min-h-0 flex-col overflow-hidden border-t border-border">
      <SheetGrid
        key={`${active}:${scale}:${uiScale}`}
        sheet={sheet}
        named={tabs}
        scale={scale}
        uiScale={uiScale}
        place={places[active] ?? places[0]!}
        target={target?.sheet === active ? target : undefined}
        onTargetShown={onTargetShown}
        drawn={drawn}
        onRest={report}
      />
      {(tabs || sheet.truncated) && (
        <div data-annotate-ui="" className="flex shrink-0 items-center gap-1 overflow-x-auto border-t border-border px-2 py-1.5">
          {tabs &&
            sheets.map((item, index) => {
              const className = cn(
                "shrink-0 rounded-full px-3 py-1 text-ui-13 transition-colors hover:bg-muted",
                index === active ? "bg-muted font-medium text-foreground" : "text-muted-foreground",
              );
              return thumbnail ? (
                <span key={index} className={className}>
                  {item.name}
                </span>
              ) : (
                <button
                  key={index}
                  type="button"
                  onClick={() => {
                    setTarget(undefined);
                    setActive(index);
                  }}
                  className={className}
                >
                  {item.name}
                </button>
              );
            })}
          {sheet.truncated && (
            <span className="ml-auto shrink-0 px-2 text-ui-12 text-muted-foreground">
              {t("library.preview.sheetTruncated")}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

const TITLE_FRAME = { x: 0.06, y: 0.05, w: 0.88, h: 0.18 };
const BODY_FRAME = { x: 0.06, y: 0.26, w: 0.88, h: 0.68 };
const CENTER_TITLE_FRAME = { x: 0.1, y: 0.26, w: 0.8, h: 0.24 };
const SUBTITLE_FRAME = { x: 0.15, y: 0.53, w: 0.7, h: 0.2 };
const TITLES = new Set(["title", "ctrTitle"]);

function frameStyle(frame: NonNullable<SlideBox["frame"]>, mirror = false): CSSProperties {
  const turn = (frame.rot ?? 0) + (!mirror && frame.flipV ? 180 : 0);
  const flip = mirror && (frame.flipH || frame.flipV) ? `scale(${frame.flipH ? -1 : 1}, ${frame.flipV ? -1 : 1})` : "";
  return {
    left: `${frame.x * 100}%`,
    top: `${frame.y * 100}%`,
    width: `${frame.w * 100}%`,
    height: `${frame.h * 100}%`,
    transform: [turn ? `rotate(${turn}deg)` : "", flip].filter(Boolean).join(" ") || undefined,
  };
}

const LONG_LINK = /\S{40}/;

// Text fuller than its box shrinks to 60%, and past that only to stay on the slide.
const MIN_FIT = 60;
const MIN_FIT_ON_SLIDE = 25;

function fitText(slide: HTMLDivElement | null) {
  if (!slide) return;
  // Measuring starts the load of the fonts this text needs, so ready waits for them.
  const boxes = ([...slide.children] as HTMLElement[]).filter(
    (box) => box.firstElementChild instanceof HTMLParagraphElement && box.offsetTop < slide.clientHeight,
  );
  const overflows = (box: HTMLElement, percent: number) => {
    const first = box.firstElementChild as HTMLElement;
    const last = box.lastElementChild as HTMLElement;
    // A bottom-aligned title overflows upwards, which scrollHeight leaves out.
    const top = first.offsetTop;
    const bottom = last.offsetTop + last.offsetHeight;
    // Where the end the text grows towards lands once its box is turned.
    const { c, d } = new DOMMatrix(getComputedStyle(box).transform);
    const end = (top < 0 ? top : bottom) - box.offsetHeight / 2;
    const x = box.offsetLeft + box.offsetWidth / 2 + c * end;
    const y = box.offsetTop + box.offsetHeight / 2 + d * end;
    const offSlide = y < -1 || y > slide.clientHeight + 1 || (Math.abs(c) > 0.01 && (x < -1 || x > slide.clientWidth + 1));
    return offSlide || (percent > MIN_FIT && bottom - top > box.clientHeight + 1);
  };
  void document.fonts.ready.then(() => {
    const sizes = new Map(boxes.filter((box) => overflows(box, 100)).map((box) => [box, MIN_FIT_ON_SLIDE]));
    const draw = (step: number) => {
      for (const [box, size] of sizes) box.style.setProperty("--fit", `${(size + step) / 100}`);
    };
    // Every size is a new layout of the whole slide, so halve the range instead of walking it.
    for (const step of [40, 20, 10, 5]) {
      draw(step);
      for (const [box, size] of sizes) if (!overflows(box, size + step)) sizes.set(box, size + step);
    }
    draw(0);
  });
}

function SlideText({ box, widthPt }: { box: SlideBox; widthPt: number }) {
  const title = TITLES.has(box.placeholder ?? "");
  return (
    <>
      {box.paragraphs?.map((p, index) => (
        <p
          key={index}
          className={cn(
            "leading-tight whitespace-pre-line",
            LONG_LINK.test(p.text) && "break-words",
            (title || p.bold) && "font-semibold",
            p.bullet && "pl-[1.1em] -indent-[1.1em]",
          )}
          style={{
            fontSize: `calc(${((p.size ?? (title ? 36 : 18)) / widthPt) * 100}cqw * var(--fit, 1))`,
            textAlign: p.align === "ctr" ? "center" : p.align === "r" ? "right" : undefined,
            marginBottom: "0.3em",
          }}
        >
          {p.bullet && `${p.number ?? "•"} `}
          {p.text}
        </p>
      ))}
    </>
  );
}

const TABLE_PT = 14;
const MIN_TABLE_PT = 7;

function SlideTable({
  rows,
  headerRows = [0],
  caption,
  grid,
  widthPt,
}: {
  rows: string[][];
  headerRows?: number[];
  caption?: string;
  grid?: SlideBox["grid"];
  widthPt: number;
}) {
  const fit = useCallback(
    (table: HTMLTableElement | null) => {
      const box = table?.parentElement;
      if (!table || !box) return;
      const fits = () => box.scrollHeight <= box.clientHeight;
      const fitsAt = (pt: number) => {
        table.style.fontSize = `${(pt / widthPt) * 100}cqw`;
        if (table.caption) table.style.height = `calc(100% - ${table.caption.offsetHeight + 1}px)`;
        return fits();
      };
      // Measuring starts the load of the fonts this text needs, so ready waits for them.
      fits();
      void document.fonts.ready.then(() => {
        if (fits()) return;
        table.style.lineHeight = "1.2";
        if (grid) {
          grid.columns.forEach((share, index) => table.rows[0]?.cells[index]?.style.setProperty("width", `${share * 100}%`));
          box.style.height = `max(${box.style.height}, min(${grid.height * 100}%, 100% - ${box.style.top}))`;
        }
        let pt = MIN_TABLE_PT;
        if (!fitsAt(pt)) {
          box.style.overflowY = "auto";
        } else if (!fitsAt(TABLE_PT)) {
          for (let step = (TABLE_PT - pt) / 2; step > 0.25; step /= 2) if (fitsAt(pt + step)) pt += step;
          fitsAt(pt);
        }
      });
    },
    [grid, widthPt],
  );
  return (
    <table ref={fit} className="size-full table-fixed border-collapse" style={{ fontSize: `${(TABLE_PT / widthPt) * 100}cqw` }}>
      {caption && <caption className="pb-[0.4em] text-left font-semibold">{caption}</caption>}
      <tbody>
        {rows.map((row, r) => (
          <tr key={r} className={cn(headerRows.includes(r) && "font-semibold")}>
            {row.map((cell, c) => (
              <td key={c} className="border border-neutral-300 px-[0.4em] py-[0.2em] align-top whitespace-pre-wrap wrap-anywhere">
                {cell}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function SlideImage({ image, crop }: { image: Blob; crop?: SlideBox["crop"] }) {
  const attach = useCallback(
    (element: HTMLImageElement | null) => {
      if (!element) return;
      const url = URL.createObjectURL(image);
      element.src = url;
      return () => URL.revokeObjectURL(url);
    },
    [image],
  );
  const w = crop ? 1 - crop.l - crop.r : 1;
  const h = crop ? 1 - crop.t - crop.b : 1;
  return (
    <img
      ref={attach}
      alt=""
      decoding="async"
      className="absolute max-w-none"
      style={{
        left: `${(-(crop?.l ?? 0) / w) * 100}%`,
        top: `${(-(crop?.t ?? 0) / h) * 100}%`,
        width: `${100 / w}%`,
        height: `${100 / h}%`,
      }}
    />
  );
}

const SlideFace = memo(function SlideFace({ slide, deck }: { slide: Slide; deck: Deck }) {
  const flow = slide.boxes.filter((box) => !box.frame && box.paragraphs);
  const titles = flow.filter((box) => TITLES.has(box.placeholder ?? ""));
  const body = flow.filter((box) => !TITLES.has(box.placeholder ?? ""));
  const titleSlide = titles.some((box) => box.placeholder === "ctrTitle");
  return (
    <div className="flex flex-col gap-1.5">
      <div
        ref={fitText}
        className="relative w-full overflow-hidden bg-white text-neutral-900 shadow-sm ring-1 ring-black/5 select-text"
        style={{ aspectRatio: `1 / ${deck.aspect}`, containerType: "inline-size" }}
      >
        {slide.boxes.map((box, boxIndex) =>
          box.frame ? (
            <div
              key={boxIndex}
              className={cn("absolute", !box.paragraphs && "overflow-hidden")}
              style={frameStyle(box.frame, Boolean(box.image))}
            >
              {box.image ? (
                <SlideImage image={box.image} crop={box.crop} />
              ) : box.table ? (
                <SlideTable rows={box.table} headerRows={box.headerRows} caption={box.caption} grid={box.grid} widthPt={deck.widthPt} />
              ) : (
                <SlideText box={box} widthPt={deck.widthPt} />
              )}
            </div>
          ) : null,
        )}
        {titles.length > 0 && (
          <div
            className={cn("absolute flex flex-col justify-end", titleSlide && "text-center")}
            style={frameStyle(titleSlide ? CENTER_TITLE_FRAME : TITLE_FRAME)}
          >
            {titles.map((box, i) => <SlideText key={i} box={box} widthPt={deck.widthPt} />)}
          </div>
        )}
        {body.length > 0 && (
          <div
            className={cn("absolute", titleSlide && "text-center")}
            style={frameStyle(titleSlide ? SUBTITLE_FRAME : BODY_FRAME)}
          >
            {body.map((box, i) => <SlideText key={i} box={box} widthPt={deck.widthPt} />)}
          </div>
        )}
      </div>
      <span className="text-center text-ui-12 text-muted-foreground tabular-nums">{slide.number}</span>
    </div>
  );
});

const SLIDE_GAP = 24;
const SLIDE_LABEL = 26;

function slideText({ boxes }: Slide): string {
  const paragraphs = ({ paragraphs = [] }: SlideBox) => paragraphs.map((p) => (p.bullet ? `${p.number ?? "•"} ${p.text}` : p.text));
  const flow = boxes.filter((box) => !box.frame && box.paragraphs);
  const isTitle = (box: SlideBox) => TITLES.has(box.placeholder ?? "");
  return [
    ...boxes.flatMap((box) =>
      !box.frame || box.image ? [] : box.table ? [box.caption ?? "", ...box.table.flat()] : paragraphs(box),
    ),
    ...flow.filter(isTitle).flatMap(paragraphs),
    ...flow.filter((box) => !isTitle(box)).flatMap(paragraphs),
  ].join(BLOCK_SEPARATOR);
}

function SlidesView({ deck, scale, startAt, onPlace }: { deck: Deck; scale: number } & Placed) {
  const t = useT();
  const [container, setContainer] = useState<HTMLDivElement | null>(null);
  const width = Math.max(200, useWidth(container)) * scale;
  const place = useRef<ListPlace | null>(startAt?.list ?? null);
  usePlaceReport(container, () => place.current && { list: place.current }, onPlace);
  if (!deck.slides.length) {
    return <p className="m-auto text-sm text-muted-foreground">{t("library.preview.emptyDocument")}</p>;
  }
  return (
    <div ref={setContainer} className="size-full overflow-auto bg-muted/60">
      <SlideList key={width} deck={deck} width={width} scrollElement={container} place={place} />
      {deck.truncated && (
        <p className="pb-6 text-center text-ui-12 text-muted-foreground">{t("library.preview.documentTruncated")}</p>
      )}
    </div>
  );
}

function SlideList({
  deck,
  width,
  scrollElement,
  place,
}: {
  deck: Deck;
  width: number;
  scrollElement: HTMLElement | null;
  place: RefObject<ListPlace | null>;
}) {
  const slideSize = width * deck.aspect + SLIDE_LABEL + SLIDE_GAP;
  // eslint-disable-next-line react-hooks/incompatible-library
  const virtualizer = useVirtualizer({
    count: deck.slides.length,
    getScrollElement: () => scrollElement,
    estimateSize: () => slideSize,
    initialOffset: () => offsetOfPlace(place.current, SLIDE_GAP, () => slideSize),
    paddingStart: SLIDE_GAP,
    overscan: 2,
  });
  useListPlace(virtualizer, scrollElement, place);
  const text = useMemo(
    (): FileText => ({
      file: deck,
      cut: deck.truncated,
      container: () => scrollElement,
      read: async (visit) => {
        for (const [index, slide] of deck.slides.entries()) visit(String(index), slideText(slide));
      },
      drawn: () =>
        [...(scrollElement?.querySelectorAll<HTMLElement>("[data-index]") ?? [])].flatMap((element): [string, Element][] => {
          const face = element.firstElementChild?.firstElementChild;
          return face ? [[element.dataset.index ?? "", face]] : [];
        }),
      show: (item) => virtualizer.scrollToIndex(Number(item), { align: "start" }),
      ahead: (item) => Number(item) >= (virtualizer.getVirtualItemForOffset(scrollElement?.scrollTop ?? 0)?.index ?? 0),
    }),
    [deck, scrollElement, virtualizer],
  );
  useFileText(text);
  return (
    <div className="relative mx-auto" style={{ width, height: virtualizer.getTotalSize() }}>
      {virtualizer.getVirtualItems().map((item) => (
        <div
          key={item.key}
          data-index={item.index}
          data-slide={deck.slides[item.index]!.number}
          ref={virtualizer.measureElement}
          className="absolute top-0 left-0 w-full"
          style={{ transform: `translateY(${item.start}px)`, paddingBottom: SLIDE_GAP }}
        >
          <SlideFace slide={deck.slides[item.index]!} deck={deck} />
        </div>
      ))}
    </div>
  );
}

export default function OfficeView({
  file,
  kind,
  name,
  contentType,
  scale,
  thumbnail = false,
  startAt,
  onPlace,
}: {
  file: Blob;
  kind: DocumentKind;
  name: string;
  contentType: string;
  scale: number;
  /** Card thumbnail: parse queued, first slide only. */
  thumbnail?: boolean;
} & Placed) {
  const t = useT();
  const [state, setState] = useState<{ file: Blob; parsed?: Parsed; error?: boolean } | null>(null);
  useEffect(() => {
    const closed = new AbortController();
    const { signal } = closed;
    const run = () => parse(file, kind, name, contentType, signal, thumbnail);
    (thumbnail ? queueParse(run, () => signal.aborted) : run()).then(
      (parsed) => !signal.aborted && parsed && setState({ file, parsed }),
      () => !signal.aborted && setState({ file, error: true }),
    );
    return () => closed.abort();
  }, [file, kind, name, contentType, thumbnail]);
  const current = state?.file === file ? state : null;
  const parsed = current?.parsed;
  if (current?.error) {
    return <p className="m-auto text-sm text-muted-foreground">{t("library.preview.cannotPreview")}</p>;
  }
  if (!parsed) return <Spinner className="m-auto size-6" />;
  const placed = { startAt, onPlace };
  if (parsed.kind === "docx") return <DocxView {...parsed} scale={scale} {...placed} />;
  if (parsed.kind === "slides") return <SlidesView deck={parsed.deck} scale={scale} {...placed} />;
  return (
    <SheetView
      sheets={parsed.sheets}
      tabs={!sheetDelimiter(name, contentType)}
      scale={scale}
      {...placed}
      thumbnail={thumbnail}
    />
  );
}
