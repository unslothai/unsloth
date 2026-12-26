// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Download01Icon, Edit03Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useMemo, useState } from "react";

import { Button } from "@/components/ui/button";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { formatDownloadBytes } from "@/features/hub/download-manager";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import type { StarterCard, StarterOption } from "@/features/media-catalog/starter-choice";
import { currentMediaCatalog } from "@/features/media-catalog/use-media-catalog";
import { useStarterCards } from "@/features/media-catalog/use-starter-cards";
import { loadSpecFor } from "@/features/model-picker/components/model-selector/model-catalog";
import { useHostClass } from "@/hooks/use-host-class";
import { useT } from "@/i18n";
import { canChooseImageEncoder, diffusionStagingEntries } from "@/lib/diffusion-pipeline-load-target";
import { type DiffusionDownloadPlan, type DiffusionLoadRequest, getDiffusionDownloadPlan } from "../api";
import type { EditModelOffer } from "./edit-download";

function loadBody({ id, meta }: StarterOption): DiffusionLoadRequest {
  const spec = meta.ggufFilename ? null : loadSpecFor(id, currentMediaCatalog().image);
  return {
    model_path: id,
    model_kind: meta.ggufFilename ? "gguf" : (spec?.kind ?? "pipeline"),
    gguf_filename: meta.ggufFilename ?? spec?.filename,
    hf_token: hfApiToken(getHfToken()),
  };
}

export function offerFrom(option: StarterOption, body: DiffusionLoadRequest, plan: DiffusionDownloadPlan): EditModelOffer {
  return {
    id: `local:${option.id}:${option.meta.ggufFilename ?? ""}`,
    label: option.modelName,
    detail: option.meta.ggufVariant ?? null,
    body: {
      ...body,
      planned_te_bf16_auto: plan.planned_te_bf16_auto,
      ...(canChooseImageEncoder(plan) ? { text_encoder_quant: "fp8", require_cached_text_encoder: "fp8" } : {}),
    },
    entries: diffusionStagingEntries(plan.entries, option.id, { filename: body.gguf_filename }),
  };
}

// The first card's model both makes and edits, so its workflow alone does not say it can edit.
const canEdit = ({ entry }: StarterCard) => entry.id === "image-edit" || entry.workflow === "edit";

export function EditModelOfferCard({ onGet }: { onGet: (offer: EditModelOffer) => void }) {
  const t = useT();
  const card = useStarterCards("image", useHostClass()).find(canEdit);
  const option = card?.option;
  const body = useMemo(() => option && loadBody(option), [option]);
  const wanted = body && `${body.model_path}:${body.gguf_filename ?? ""}`;
  const [checked, setChecked] = useState<{ wanted: string; plan: DiffusionDownloadPlan | null } | null>(null);
  useEffect(() => {
    if (!body || !wanted) return;
    let live = true;
    getDiffusionDownloadPlan(body)
      .catch(() => null)
      .then((plan) => live && setChecked({ wanted, plan: plan?.plan_failed ? null : plan }));
    return () => {
      live = false;
    };
  }, [body, wanted]);
  if (!option || !body) return null;
  const answer = checked?.wanted === wanted ? checked : null;
  const plan = answer?.plan ?? null;
  const offer = plan && !plan.incompatible_reason ? offerFrom(option, body, plan) : null;
  const bytes = offer?.entries.reduce((sum, entry) => sum + entry.bytes, 0) ?? 0;
  const size = !answer
    ? t("imageEdit.checkingSize")
    : !plan
      ? t("imageEdit.sizeUnknown")
      : (plan.incompatible_reason ??
        (bytes > 0 ? t("imageEdit.toDownload", { size: formatDownloadBytes(bytes) }) : t("imageEdit.downloaded")));
  return (
    <div className="grid gap-3 px-3 pt-1 pb-2">
      <div className="flex items-start gap-3">
        <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-muted text-muted-foreground">
          <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.5} className="size-4.5" />
        </span>
        <div className="min-w-0 flex-1 text-ui-12 leading-snug text-muted-foreground">
          <p className="truncate text-sm font-medium text-foreground" title={option.id}>{option.modelName}</p>
          <p aria-live="polite">{size}</p>
          {card?.entry.note && <p>{card.entry.note}</p>}
          {offer && <p>{t(option.usesSystemMemory ? "imageEdit.fitsWithMemory" : "imageEdit.fits")}</p>}
        </div>
      </div>
      <DropdownMenuItem asChild={true} onSelect={(event) => (offer ? onGet(offer) : event.preventDefault())}>
        <Button variant="dark" size="sm" aria-disabled={!offer} className="w-full justify-center aria-disabled:opacity-50">
          {!(offer && bytes === 0) && <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-4" />}
          {t(offer && bytes === 0 ? "imageEdit.load" : "imageEdit.download")}
        </Button>
      </DropdownMenuItem>
    </div>
  );
}
