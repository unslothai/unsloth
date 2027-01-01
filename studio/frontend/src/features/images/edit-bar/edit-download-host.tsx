// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";

import { useStagedDownload } from "@/features/hub/download-manager";
import { type EditModelOffer, patchEditDownload, useEditDownload } from "./edit-download";

export default function EditDownloadHost({ offer }: { offer: EditModelOffer }) {
  const end = () => useEditDownload.getState().now?.stop();
  const { stage, progress } = useStagedDownload({
    scopeId: "diffusion",
    cancelOnUnmount: true,
    onReady: () => useEditDownload.getState().now?.onDisk(),
    onCancelled: (reason) => (reason === "failed" ? useEditDownload.getState().now?.failed() : end()),
    onReset: end,
  });
  const staged = useRef<EditModelOffer | null>(null);
  useEffect(() => {
    if (staged.current === offer) return;
    staged.current = offer;
    stage(offer.entries);
  }, [offer, stage]);
  useEffect(() => {
    if (progress) patchEditDownload({ progress });
  }, [progress]);
  return null;
}
