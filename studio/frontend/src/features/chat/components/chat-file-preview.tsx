// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSandboxImage } from "@/components/assistant-ui/use-sandbox-image";
import { Button } from "@/components/ui/button";
import { useLocale, useT } from "@/i18n";
import {
  ArrowDown01Icon,
  ArrowUp01Icon,
  Cancel01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import { chatFilePreviewSource } from "../lib/chat-file-preview-source";
import type { ChatFile } from "../lib/chat-files";

function PreviewImage({ file }: { file: ChatFile }) {
  const t = useT();
  const source = chatFilePreviewSource(file);
  const { ref, state } = useSandboxImage<HTMLDivElement>(
    file.sandbox ? source : null,
  );
  const src = file.sandbox
    ? state.status === "loaded"
      ? state.url
      : null
    : source;
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const failed =
    !source || state.status === "failed" || (src !== null && failedSrc === src);

  return (
    <div
      ref={ref}
      className="grid h-[min(35dvh,calc(16rem*var(--ui-space-scale,1)))] grid-cols-[minmax(0,1fr)] grid-rows-[minmax(0,1fr)] place-items-center overflow-hidden rounded-md bg-muted/50 sm:h-[min(48dvh,calc(23rem*var(--ui-space-scale,1)))]"
    >
      {src && !failed ? (
        <img
          src={src}
          alt={file.name}
          draggable={false}
          className="size-full object-contain"
          onError={() => setFailedSrc(src)}
        />
      ) : (
        <span
          role="status"
          className="px-3 text-center text-ui-13 text-muted-foreground"
        >
          {t(failed ? "imageViewer.failed" : "common.loading")}
        </span>
      )}
    </div>
  );
}

export function ChatFilePreview({
  file,
  index,
  count,
  onPrevious,
  onNext,
  onClose,
}: {
  file: ChatFile;
  index: number;
  count: number;
  onPrevious: () => void;
  onNext: () => void;
  onClose: () => void;
}) {
  const t = useT();
  const locale = useLocale();
  return (
    <section aria-label={file.name} className="flex min-w-0 flex-col gap-1 p-1">
      <div className="flex items-center gap-2 ps-2">
        <p
          title={file.name}
          dir="auto"
          className="min-w-0 flex-1 truncate text-ui-13 font-medium"
          aria-live="polite"
        >
          {file.name}
        </p>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={t("imageViewer.close")}
          onClick={onClose}
        >
          <HugeiconsIcon icon={Cancel01Icon} className="size-4" />
        </Button>
      </div>
      <PreviewImage
        // A rewrite keeps the id and URL; the new messageId remounts it to fetch again.
        key={JSON.stringify([file.id, file.messageId])}
        file={file}
      />
      <div className="flex items-center justify-center gap-2">
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={t("imageViewer.previous")}
          // Not disabled: a button disabled under focus drops focus to the page.
          aria-disabled={index === 0}
          className="aria-disabled:pointer-events-none aria-disabled:opacity-50"
          onClick={onPrevious}
        >
          <HugeiconsIcon icon={ArrowUp01Icon} className="size-4" />
        </Button>
        <span dir="ltr" className="text-xs tabular-nums text-muted-foreground">
          {(index + 1).toLocaleString(locale)} / {count.toLocaleString(locale)}
        </span>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={t("imageViewer.next")}
          aria-disabled={index === count - 1}
          className="aria-disabled:pointer-events-none aria-disabled:opacity-50"
          onClick={onNext}
        >
          <HugeiconsIcon icon={ArrowDown01Icon} className="size-4" />
        </Button>
      </div>
    </section>
  );
}
