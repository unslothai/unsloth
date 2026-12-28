// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Download01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useMemo, useState } from "react";

import { Button } from "@/components/ui/button";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { InfoHint } from "@/components/ui/info-hint";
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
import foxWatercolor from "../examples/fox-watercolor.webp";
import fox from "../examples/fox.webp";
import type { EditModelOffer } from "./edit-download";
import "./edit-offer.css";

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

function BeforeAfter() {
  return (
    <div aria-hidden={true} className="edit-offer-picture relative aspect-[16/10] overflow-hidden rounded-[18px] bg-muted">
      <img src={foxWatercolor} alt="" draggable={false} className="size-full object-cover object-[50%_35%]" />
      <img src={fox} alt="" draggable={false} className="edit-offer-before absolute inset-0 size-full object-cover object-[50%_35%]" />
      <span className="edit-offer-line absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white" />
    </div>
  );
}

export function EditModelOfferCard({ title, onGet }: { title: string; onGet: (offer: EditModelOffer) => void }) {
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
  const heading = <p className="text-balance px-3 pt-1 text-center font-heading text-ui-15 font-medium">{title}</p>;
  if (!option || !body) return heading;
  const answer = checked?.wanted === wanted ? checked : null;
  const plan = answer?.plan ?? null;
  const offer = plan && !plan.incompatible_reason ? offerFrom(option, body, plan) : null;
  const bytes = offer?.entries.reduce((sum, entry) => sum + entry.bytes, 0) ?? 0;
  const size = !answer
    ? t("imageEdit.checkingSize")
    : !plan
      ? t("imageEdit.sizeUnknown")
      : (plan.incompatible_reason ??
        (bytes > 0 ? formatDownloadBytes(bytes) : t("imageEdit.downloaded")));
  return (
    <div className="grid gap-3.5 p-1 pb-1.5">
      <BeforeAfter />
      <div>
        {heading}
        <div className="mt-1 px-3 text-center text-ui-12 leading-relaxed text-muted-foreground">
          <p className="truncate" title={option.id}>{option.modelName}</p>
          <p aria-live="polite">
            {size}
            {offer && ` · ${t(option.usesSystemMemory ? "imageEdit.fitsWithMemory" : "imageEdit.fits")}`}
            {card?.entry.note && (
              <span className="ml-1 inline-flex translate-y-0.5 [&_[data-slot=info-hint]]:pointer-events-auto! [&_[data-slot=info-hint]]:opacity-100!">
                <InfoHint>{card.entry.note}</InfoHint>
              </span>
            )}
          </p>
        </div>
      </div>
      <DropdownMenuItem asChild={true} onSelect={(event) => (offer ? onGet(offer) : event.preventDefault())}>
        <Button variant="dark" aria-disabled={!offer} className="h-10 w-full justify-center rounded-full! font-medium aria-disabled:opacity-50">
          {!(offer && bytes === 0) && <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-4" />}
          {t(offer && bytes === 0 ? "imageEdit.load" : "imageEdit.download")}
        </Button>
      </DropdownMenuItem>
    </div>
  );
}
