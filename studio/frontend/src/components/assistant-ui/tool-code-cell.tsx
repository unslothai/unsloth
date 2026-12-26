// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { escapeBidiControls } from "@/lib/escape-bidi-controls";
import { MAX_HIGHLIGHT_CHARS, codeFence } from "@/lib/markdown-plugins";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { Download01Icon } from "@hugeicons/core-free-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { IconActionButton } from "./icon-action-button";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Streamdown } from "streamdown";
import { codePlugin } from "./shared-code-plugin";

const COPY_RESET_MS = 2000;
const SHIKI_THEME = ["github-light", "github-dark"] as [
  "github-light",
  "github-dark",
];
const PIN_SLACK_PX = 40;
/** Keyed blocks stop each token re-laying out the whole script (#20376). */
export const STREAMING_BLOCK_LINES = 16;

export function streamingBlocks(text: string): { key: number; text: string }[] {
  const lines = text.split("\n");
  const blocks: { key: number; text: string }[] = [];
  for (let i = 0; i < lines.length; i += STREAMING_BLOCK_LINES) {
    blocks.push({
      key: i / STREAMING_BLOCK_LINES,
      text: lines.slice(i, i + STREAMING_BLOCK_LINES).join("\n"),
    });
  }
  return blocks;
}
// Streamdown re-parses on a new plugins object.
const STREAMDOWN_PLUGINS = { code: codePlugin };
const STREAMDOWN_CONTROLS = { code: false };

export function CopyBtn({ text }: { text: string }) {
  const { copied, copy } = useCopyFeedback(COPY_RESET_MS);

  return (
    <IconActionButton label={copied ? "Copied" : "Copy to clipboard"} onClick={() => void copy(text)}>
      {copied ? (
        <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-3" />
      ) : (
        <HugeiconsIcon icon={Copy01Icon} className="size-3" />
      )}
    </IconActionButton>
  );
}

function DownloadBtn({ code, name }: { code: string; name: string }) {
  // WebView2 silently drops a bare blob anchor download.
  const download = useCallback(() => {
    void downloadFile(code, name, "text/plain;charset=utf-8").catch((error) => {
      if (!isDownloadCancelled(error)) {
        toast.error("Could not save file.");
      }
    });
  }, [code, name]);

  return (
    <IconActionButton label="Download" onClick={download}>
      <HugeiconsIcon icon={Download01Icon} className="size-3" />
    </IconActionButton>
  );
}

function HighlightedCode({
  code: source,
  language,
  plain = false,
}: {
  code: string;
  language: string;
  plain?: boolean;
}) {
  const markdown = useMemo(() => {
    const fence = codeFence(source);
    return `${fence}${language}\n${source}\n${fence}`;
  }, [source, language]);
  const containerRef = useRef<HTMLDivElement>(null);
  const [nearViewport, setNearViewport] = useState(
    () => typeof IntersectionObserver === "undefined",
  );
  const pinnedToBottom = useRef(true);
  useEffect(() => {
    if (nearViewport) return;
    const el = containerRef.current;
    if (!el) return;
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setNearViewport(true);
          io.disconnect();
        }
      },
      { rootMargin: "200px" },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [nearViewport]);

  useEffect(() => {
    const el = containerRef.current;
    if (plain && el && pinnedToBottom.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [plain, source]);

  const handleScroll = () => {
    const el = containerRef.current;
    if (el) {
      pinnedToBottom.current =
        el.scrollHeight - el.scrollTop - el.clientHeight < PIN_SLACK_PX;
    }
  };

  const highlight =
    nearViewport && !plain && source.length <= MAX_HIGHLIGHT_CHARS;

  return (
    <div
      ref={containerRef}
      onScroll={handleScroll}
      className="max-h-48 overflow-auto text-xs [&_pre]:!m-0 [&_pre]:!bg-transparent [&_pre]:!p-0 [&_pre]:!text-xs [&_[data-streamdown=code-block]]:!my-0 [&_[data-streamdown=code-block]]:!p-3 [&_[data-streamdown=code-block]]:!border-0"
    >
      {highlight ? (
        <Streamdown
          mode="static"
          plugins={STREAMDOWN_PLUGINS}
          controls={STREAMDOWN_CONTROLS}
          shikiTheme={SHIKI_THEME}
        >
          {markdown}
        </Streamdown>
      ) : (
        // A <pre> would shift content on shiki swap, due to [&_pre]:!p-0.
        <div className="whitespace-pre p-3 font-mono text-xs text-muted-foreground">
          {plain
            ? streamingBlocks(source).map((block, i, all) => (
                <div key={block.key}>
                  {block.text}
                  {i < all.length - 1 && block.text.endsWith("\n") ? <br /> : null}
                </div>
              ))
            : source}
        </div>
      )}
    </div>
  );
}

function showCarriageReturns(code: string, language: string): string {
  return code.replace(/\r(?!\n)/g, language === "python" ? "␍\n" : "␍");
}

export function ToolCodeCell({
  label,
  code,
  language,
  downloadName,
  streaming = false,
}: {
  label: string;
  code: string;
  language: string;
  downloadName: string;
  streaming?: boolean;
}) {
  return (
    <div className="border-l-2 border-muted-foreground/20 pl-2">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-muted-foreground">
          {label}
        </span>
        <div className="flex items-center gap-1">
          <CopyBtn text={code} />
          <DownloadBtn code={code} name={downloadName} />
        </div>
      </div>
      {/* Display only; Copy and Download keep the original. */}
      <HighlightedCode
        code={showCarriageReturns(escapeBidiControls(code), language)}
        language={language}
        plain={streaming}
      />
    </div>
  );
}
