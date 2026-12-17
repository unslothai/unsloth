// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ImageDownloadConsentDialog,
  type ImageDownloadChoice,
  type ImageDownloadRequest,
} from "@/components/image-download-consent-dialog";
import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";

type ConsentRequest = ImageDownloadRequest & { signal?: AbortSignal };

/** Images owns an async load transaction. Superseding it or leaving the page cancels its prompt. */
export function useImageDownloadConsent() {
  const [consentDialog, setDialog] = useState<ReactNode>(null);
  const cancel = useRef<(() => void) | null>(null);
  const sequence = useRef(0);
  useEffect(() => () => cancel.current?.(), []);
  const requestConsent = useCallback((request: ConsentRequest) => {
    cancel.current?.();
    return new Promise<ImageDownloadChoice | null>((resolve) => {
      if (request.signal?.aborted) {
        return resolve(null);
      }
      const dismiss = () => finish(null);
      function finish(result: ImageDownloadChoice | null) {
        if (cancel.current !== dismiss) {
          return;
        }
        cancel.current = null;
        request.signal?.removeEventListener("abort", dismiss);
        setDialog(null);
        resolve(result);
      }
      cancel.current = dismiss;
      request.signal?.addEventListener("abort", dismiss, { once: true });
      setDialog(
        <ImageDownloadConsentDialog
          key={++sequence.current}
          {...request}
          onResolve={finish}
        />,
      );
    });
  }, []);
  return { requestConsent, consentDialog };
}
