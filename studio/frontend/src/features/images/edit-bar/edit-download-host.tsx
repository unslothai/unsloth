// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";

import { downloadManager, useStagedDownload } from "@/features/hub/download-manager";
import { DOWNLOAD_KIND } from "@/features/hub/download-manager/constants";
import { jobKeyOf } from "@/features/hub/download-manager/download-manager-state";
import { scopedVariant } from "@/features/hub/download-manager/download-manager-types";
import { type EditModelOffer, patchEditDownload, useEditDownload } from "./edit-download";

const SCOPE = "diffusion";

/** Mounted in the root layout while an edit model downloads. */
export default function EditDownloadHost({ offer }: { offer: EditModelOffer }) {
  const end = () => useEditDownload.getState().now?.stop();
  const { stage, remaining, progress } = useStagedDownload({
    scopeId: SCOPE,
    onReady: () => useEditDownload.getState().now?.onDisk(),
    onCancelled: end,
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
  const current = useRef(remaining);
  useEffect(() => {
    current.current = remaining;
  }, [remaining]);
  // Stop unmounts this host, and the transfer it started goes with it.
  useEffect(
    () => () => {
      const repoId = current.current?.[0]?.repoId;
      if (!repoId) return;
      void downloadManager.cancel(jobKeyOf(DOWNLOAD_KIND.MODEL, repoId, scopedVariant(SCOPE)));
      useEditDownload.getState().now?.stop();
    },
    [],
  );
  return null;
}
