// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Spinner } from "@/components/ui/spinner";
import { Suspense, lazy } from "react";
import type { DocumentKind, PageTarget } from "./kind";
import type { FilePlace } from "./list-place";

const PdfView = lazy(() => import("./pdf-view"));
const NotebookView = lazy(() => import("./notebook-view"));
const OfficeView = lazy(() => import("./office-view"));

export function DocumentView({
  file,
  kind,
  name,
  contentType = "",
  scale = 1,
  thumbnail = false,
  pageTarget,
  onPageTargetDone,
  startAt,
  onPlace,
}: {
  file: Blob;
  kind: DocumentKind;
  name: string;
  contentType?: string;
  scale?: number;
  thumbnail?: boolean;
  /** PDF page to scroll to; a new object asks again. */
  pageTarget?: PageTarget;
  onPageTargetDone?: () => void;
  startAt?: FilePlace;
  onPlace?: (place: FilePlace) => void;
}) {
  return (
    <Suspense fallback={<Spinner className="m-auto size-6" />}>
      {kind === "pdf" ? (
        <PdfView
          file={file}
          scale={scale}
          firstPageOnly={thumbnail}
          pageTarget={pageTarget}
          onPageTargetDone={onPageTargetDone}
          startAt={startAt}
          onPlace={onPlace}
        />
      ) : kind === "notebook" ? (
        <NotebookView file={file} name={name} scale={scale} thumbnail={thumbnail} startAt={startAt} onPlace={onPlace} />
      ) : (
        <OfficeView
          file={file}
          kind={kind}
          name={name}
          contentType={contentType}
          scale={scale}
          thumbnail={thumbnail}
          startAt={startAt}
          onPlace={onPlace}
        />
      )}
    </Suspense>
  );
}
