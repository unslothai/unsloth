// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createMathPlugin } from "@streamdown/math";
import "katex/dist/katex.min.css";
import { memo, useMemo, type ComponentProps } from "react";
import { defaultRemarkPlugins, Streamdown } from "streamdown";
import { cjk } from "@/lib/cjk-emphasis";
import { normalizeEscapedInlineMath } from "@/lib/escaped-inline-math";
import { preprocessLaTeX } from "@/lib/latex";
import { withLiteralUnknownTags } from "@/lib/markdown-data-images";
import { openLink } from "@/lib/open-link";
import {
  type HeldHtml,
  holdTypedHtml,
  remarkLiteralHtml,
  remarkTypedLineBreaks,
  scrollToFootnote,
  TYPED_MARKDOWN_CLASS,
} from "@/lib/typed-markdown";
import { cn } from "@/lib/utils";
import { StaticMarkdownTable } from "./markdown-table";

type StreamdownProps = ComponentProps<typeof Streamdown>;
type Components = NonNullable<StreamdownProps["components"]>;

const REHYPE_PLUGINS = withLiteralUnknownTags();
const DRAFT_REMARK_PLUGINS = [...Object.values(defaultRemarkPlugins), remarkTypedLineBreaks];
const sentRemarkPlugins = (held: HeldHtml): NonNullable<StreamdownProps["remarkPlugins"]> => [
  ...Object.values(defaultRemarkPlugins),
  [remarkLiteralHtml, held],
  remarkTypedLineBreaks,
];
const PLUGINS = {
  cjk,
  math: createMathPlugin({ singleDollarTextMath: true }),
} satisfies NonNullable<StreamdownProps["plugins"]>;

const DRAFT_COMPONENTS: Components = {
  a: ({ children }) => <span className="text-primary underline">{children}</span>,
  // Never fetched: typing or sending an address must not contact it.
  img: ({ alt }) => <span className="text-muted-foreground">[{alt || "image"}]</span>,
  table: StaticMarkdownTable,
};
const SENT_COMPONENTS: Components = {
  ...DRAFT_COMPONENTS,
  // The rest carries the ids and labels of a footnote's links.
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  a: ({ href, children, node: _node, className, ...props }) => (
    <a
      href={href}
      {...props}
      target="_blank"
      rel="noopener noreferrer"
      className={cn("cursor-pointer text-primary underline", className)}
      onClick={(event) => {
        if (!href) return;
        if (scrollToFootnote(event.currentTarget, href) || openLink(href)) event.preventDefault();
      }}
    >
      {children}
    </a>
  ),
};

/** Markdown the user typed: the composer's preview of it and, once sent, the message itself. */
export const TypedMarkdown = memo(function TypedMarkdown({
  text,
  sent = false,
}: {
  text: string;
  sent?: boolean;
}) {
  const { rendered, remarkPlugins } = useMemo(() => {
    const { markdown, held } = sent ? holdTypedHtml(text) : { markdown: text, held: null };
    return {
      rendered: preprocessLaTeX(normalizeEscapedInlineMath(markdown)),
      remarkPlugins: held ? sentRemarkPlugins(held) : DRAFT_REMARK_PLUGINS,
    };
  }, [sent, text]);
  return (
    <Streamdown
      mode="static"
      controls={false}
      components={sent ? SENT_COMPONENTS : DRAFT_COMPONENTS}
      plugins={PLUGINS}
      remarkPlugins={remarkPlugins}
      rehypePlugins={REHYPE_PLUGINS}
      className={cn(
        TYPED_MARKDOWN_CLASS,
        "min-w-0 space-y-2 [overflow-wrap:anywhere] [&_pre]:whitespace-pre-wrap",
      )}
    >
      {rendered}
    </Streamdown>
  );
});
