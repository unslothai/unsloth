// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { TextAlignLeft01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ComponentProps,
  type ComponentPropsWithoutRef,
  Fragment,
  type ReactElement,
  type ReactNode,
  cloneElement,
  isValidElement,
  memo,
  useContext,
  useMemo,
} from "react";
import type { ExtraProps } from "streamdown";
import { datedListOf, galleryOf, placeOf, textOf } from "./reply-shapes";
import { type ReplyShapes, ReplyShapesContext, useReplyChoice } from "./reply-shapes-context";

/** Between the richer form and the text as the model wrote it. */
export function AsWrittenButton({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  const t = useT();
  const label = t("replyShapes.asWritten");
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      aria-pressed={on}
      onClick={() => onChange(!on)}
    >
      <HugeiconsIcon icon={TextAlignLeft01Icon} size={14} />
    </button>
  );
}

// Registering these replaces Streamdown's own, so their classes and their rule for drawing again are restated.
type BlockProps = { className?: string } & ExtraProps;
function sameBlock(before: BlockProps, after: BlockProps): boolean {
  const [a, b] = [before.node?.position, after.node?.position];
  return (
    before.className === after.className &&
    a?.start.line === b?.start.line &&
    a?.start.column === b?.start.column &&
    a?.end.line === b?.end.line &&
    a?.end.column === b?.end.column
  );
}

const SEPARATOR = /^\s*[:：–—-]\s*/;
const SEPARATOR_IN_DATE = /\s*[:：]\s*$/;

/** Marks an item's text and the date in it. The new class also makes Streamdown draw them again. The colon or
 *  dash after the date stays in the text, for copying and search, but takes no room. */
function withDate(content: ReactNode): ReactNode {
  const children = Array.isArray(content) ? [...content] : [content];
  const at = children.findIndex((child) => isValidElement(child));
  const first = children[at] as ReactElement<
    { className?: string; children?: ReactNode } & ExtraProps
  >;
  const words = first.props.children;
  if (first.props.node?.tagName !== "strong") {
    children[at] = cloneElement(first, { className: "aui-timeline-text" }, withDate(words));
    return children;
  }
  const inside = typeof words === "string" ? SEPARATOR_IN_DATE.exec(words) : null;
  children[at] = cloneElement(
    first,
    { className: "aui-timeline-date" },
    typeof words === "string" && inside ? (
      <>
        {words.slice(0, inside.index)}
        <span className="aui-timeline-separator">{inside[0]}</span>
      </>
    ) : (
      words
    ),
  );
  const text: unknown = children[at + 1];
  const after = typeof text === "string" ? SEPARATOR.exec(text) : null;
  if (typeof text === "string" && after) {
    children[at + 1] = (
      <Fragment key="text">
        <span className="aui-timeline-separator">{after[0]}</span>
        {text.slice(after[0].length)}
      </Fragment>
    );
  }
  return children;
}

function ShapeActions({ written, onWritten }: { written: boolean; onWritten: (on: boolean) => void }) {
  return (
    <span className="aui-shape-actions">
      <AsWrittenButton on={written} onChange={onWritten} />
    </span>
  );
}

function replyList(Tag: "ol" | "ul", marker: string, name: string) {
  const List = memo(({ children, className, node, ...props }: ComponentPropsWithoutRef<"ol"> & ExtraProps) => {
    const reply = useContext(ReplyShapesContext);
    const shapes = reply?.shapes === true;
    const dates = useMemo(() => (shapes && node ? datedListOf(node) : null), [shapes, node]);
    const text = useMemo(() => (dates && node ? textOf(node) : ""), [dates, node]);
    const [written, setWritten] = useReplyChoice("written", text);
    // Other shapes are off inside one, also while it is shown as written.
    const inside: ReplyShapes | null =
      reply && dates
        ? {
            ...reply,
            shapes: false,
            timeline: { ...dates, button: <ShapeActions written={written} onWritten={setWritten} /> },
          }
        : reply;
    return (
      <ReplyShapesContext.Provider value={inside}>
        <Tag
          className={cn(
            "list-inside",
            marker,
            "whitespace-normal [li_&]:pl-6",
            className,
            dates && "aui-shape",
            dates && !written && "aui-timeline",
            dates?.long && "aui-timeline-long",
          )}
          data-streamdown={name}
          // Safari takes a list without markers for plain text.
          role={dates && !written ? "list" : undefined}
          {...props}
        >
          {children}
        </Tag>
      </ReplyShapesContext.Provider>
    );
  }, sameBlock);
  List.displayName = name;
  return List;
}

/** Lists that can become a timeline, and paragraphs that can become a gallery. Both keep the markup they have. */
export const ReplyUnorderedList = replyList("ul", "list-disc", "unordered-list");
export const ReplyOrderedList = replyList("ol", "list-decimal", "ordered-list");

export const ReplyListItem = memo(
  ({ children, className, node, ...props }: ComponentProps<"li"> & ExtraProps) => {
    const timeline = useContext(ReplyShapesContext)?.timeline;
    const place = placeOf(node);
    return (
      <li className={cn("py-1 [&>p]:inline", className)} data-streamdown="list-item" {...props}>
        {timeline?.items.includes(place) ? withDate(children) : children}
        {timeline?.items[0] === place && timeline.button}
      </li>
    );
  },
  sameBlock,
);
ReplyListItem.displayName = "list-item";

/** An image or a code block that stands alone gets no paragraph around it. */
function standsAlone(children: ReactNode): boolean {
  const [only, ...more] = (Array.isArray(children) ? children : [children]).filter(
    (child) => child != null && child !== "",
  );
  if (more.length > 0 || !isValidElement<ExtraProps>(only)) return false;
  const tag = only.props.node?.tagName;
  return tag === "img" || (tag === "code" && "data-block" in only.props);
}

export const ReplyParagraph = memo(
  ({ children, className, node, ...props }: ComponentProps<"p"> & ExtraProps) => {
    const reply = useContext(ReplyShapesContext);
    const shapes = reply?.shapes === true;
    const gallery = useMemo(() => (shapes && node ? galleryOf(node) : null), [shapes, node]);
    const text = useMemo(() => gallery?.map(({ src }) => src).join("\n") ?? "", [gallery]);
    const [written, setWritten] = useReplyChoice("written", text);
    const inside = useMemo(
      () => (reply && gallery ? { ...reply, shapes: false, gallery } : reply),
      [reply, gallery],
    );
    if (standsAlone(children)) return children;
    return (
      <ReplyShapesContext.Provider value={inside}>
        <p
          className={
            cn(className, gallery && "aui-shape", gallery && !written && "aui-gallery") || undefined
          }
          {...props}
        >
          {children}
          {gallery && <ShapeActions written={written} onWritten={setWritten} />}
        </p>
      </ReplyShapesContext.Provider>
    );
  },
  sameBlock,
);
ReplyParagraph.displayName = "paragraph";
