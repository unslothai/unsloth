// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Download01Icon, PlayIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { DropdownMenuItem, DropdownMenuLabel } from "@/components/ui/dropdown-menu";
import { InfoHint } from "@/components/ui/info-hint";
import { formatDownloadBytes } from "@/features/hub/download-manager";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import type { StarterCard, StarterOption } from "@/features/media-catalog/starter-choice";
import { currentMediaCatalog, useImageCatalog } from "@/features/media-catalog/use-media-catalog";
import { useStarterCards } from "@/features/media-catalog/use-starter-cards";
import { loadSpecFor } from "@/features/model-picker/components/model-selector/model-catalog";
import { useHostClass } from "@/hooks/use-host-class";
import { useT } from "@/i18n";
import { type MediaName, mediaModelName } from "@/lib/loaded-media-name";
import { diffusionStagingEntries } from "@/lib/diffusion-pipeline-load-target";
import { planRefusal } from "@/lib/plan-refusal";
import { type DiffusionDownloadPlan, type DiffusionLoadRequest, getDiffusionDownloadPlan } from "../api";
import foxWatercolor from "../examples/fox-watercolor.webp";
import fox from "../examples/fox.webp";
import { modelEdits } from "../lib/model-note";
import { type EditModelOffer, plannedBody } from "./edit-download";
import type { EditModel } from "./edit-models";
import "./edit-offer.css";

type OnGet = (offer: EditModelOffer) => void;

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
  const { name, quant } = mediaModelName(option.id, option.meta.ggufFilename, option.meta.ggufVariant);
  return {
    id: `local:${option.id}:${option.meta.ggufFilename ?? ""}`,
    label: name,
    detail: quant,
    body: plannedBody(body, plan),
    entries: diffusionStagingEntries(plan.entries, option.id, { filename: body.gguf_filename }),
  };
}

/** None while one arrives: a second download would take over its state. */
export function editOffers(cards: readonly StarterCard[], models: readonly EditModel[], edits: (repoId: string) => boolean): StarterCard[] {
  if (models.some(({ kind }) => kind === "arriving")) return [];
  return cards.filter(
    ({ entry, option }) =>
      (entry.workflow === "edit" || edits(option.id)) && !models.some(({ id }) => id.startsWith(`local:${option.id}:`)),
  );
}

function useEditOffers(models: readonly EditModel[]): StarterCard[] {
  const cards = useStarterCards("image", useHostClass());
  const catalog = useImageCatalog();
  return useMemo(() => editOffers(cards, models, (id) => modelEdits(id, catalog)), [cards, catalog, models]);
}

function BeforeAfter() {
  return (
    <div aria-hidden={true} className="edit-offer-picture relative aspect-[16/10] overflow-hidden rounded-[18px] bg-muted">
      <img src={foxWatercolor} alt="" draggable={false} className="size-full object-cover object-[50%_35%]" />
      <img src={fox} alt="" draggable={false} className="edit-offer-before absolute inset-0 size-full object-cover object-[50%_35%]" />
      <span className="edit-offer-line absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white" />
    </div>
  );
}

type Plan = DiffusionDownloadPlan | null;

/** A 409 is the server's refusal, with its reason. Null when the check itself failed. */
function refusedPlan(error: unknown): Plan {
  const refusal = planRefusal(error);
  return refusal && { entries: [], total_bytes: 0, ...refusal };
}

function useOfferPlans(cards: readonly StarterCard[]): ReadonlyMap<string, Plan> {
  const [plans, setPlans] = useState<ReadonlyMap<string, Plan>>(new Map());
  const asked = useRef(new Set<string>());
  const live = useRef(false);
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
    };
  }, []);
  useEffect(() => {
    for (const { option } of cards) {
      const key = planKey(option);
      if (asked.current.has(key)) continue;
      asked.current.add(key);
      void getDiffusionDownloadPlan(loadBody(option))
        .catch(refusedPlan)
        .then((plan) =>
          live.current && setPlans((known) => new Map(known).set(key, plan?.plan_failed && !plan.incompatible_reason ? null : plan)),
        );
    }
  }, [cards]);
  return plans;
}

const planKey = ({ id, meta }: StarterOption) => `${id}:${meta.ggufFilename ?? ""}`;

function describeOffer({ entry, option }: StarterCard, plan: Plan | undefined, t: ReturnType<typeof useT>) {
  const offer = plan && !plan.incompatible_reason ? offerFrom(option, loadBody(option), plan) : null;
  const bytes = offer?.entries.reduce((sum, part) => sum + part.bytes, 0) ?? 0;
  const size =
    plan === undefined
      ? t("imageEdit.checkingSize")
      : plan === null
        ? t("imageEdit.sizeUnknown")
        : (plan.incompatible_reason ?? (bytes > 0 ? formatDownloadBytes(bytes) : t("imageEdit.downloaded")));
  return {
    offer,
    onDisk: offer !== null && bytes === 0,
    name: mediaModelName(option.id, option.meta.ggufFilename, option.meta.ggufVariant),
    about: {
      text: offer ? `${size} · ${t(option.usesSystemMemory ? "imageEdit.fitsWithMemory" : "imageEdit.fits")}` : size,
      refused: Boolean(plan?.incompatible_reason),
      note: entry.note,
    },
  };
}

function About({ about: { text, refused, note } }: { about: { text: string; refused: boolean; note?: string } }) {
  return (
    <span className="flex min-w-0 items-center gap-1">
      <span title={refused ? undefined : text} className={refused ? "text-balance" : "min-w-0 truncate"}>{text}</span>
      {note && (
        <span className="inline-flex shrink-0 [&_[data-slot=info-hint]]:pointer-events-auto! [&_[data-slot=info-hint]]:opacity-100!">
          <InfoHint>{note}</InfoHint>
        </span>
      )}
    </span>
  );
}

function Name({ name: { name, quant, full } }: { name: MediaName }) {
  return (
    <span title={full} className="flex min-w-0 items-baseline gap-1.5">
      <span className="min-w-0 truncate">{name}</span>
      {quant && <span className="shrink-0 text-ui-12 text-muted-foreground">{quant}</span>}
    </span>
  );
}

type OfferProps = { card: StarterCard; plan: Plan | undefined; onGet: OnGet };

function FirstOffer({ card, plan, title, onGet }: OfferProps & { title: string }) {
  const t = useT();
  const { offer, onDisk, name, about } = describeOffer(card, plan, t);
  return (
    <div className="grid gap-3.5 p-1 pb-1.5">
      <BeforeAfter />
      <div>
        <Heading>{title}</Heading>
        <div className="mt-1 px-3 text-center text-ui-12 leading-relaxed text-muted-foreground">
          <div className="flex justify-center"><Name name={name} /></div>
          <p aria-live="polite" className="flex justify-center"><About about={about} /></p>
        </div>
      </div>
      <DropdownMenuItem asChild={true} onSelect={(event) => (offer ? onGet(offer) : event.preventDefault())}>
        <Button variant="dark" aria-disabled={!offer} className="h-10 w-full justify-center rounded-full! font-medium aria-disabled:opacity-50">
          {!onDisk && <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-4" />}
          {t(onDisk ? "imageEdit.load" : "imageEdit.download")}
        </Button>
      </DropdownMenuItem>
    </div>
  );
}

function OfferRow({ card, plan, onGet }: OfferProps) {
  const t = useT();
  const { offer, onDisk, name, about } = describeOffer(card, plan, t);
  return (
    <DropdownMenuItem
      aria-disabled={!offer}
      onSelect={(event) => (offer ? onGet(offer) : event.preventDefault())}
      className="gap-3 aria-disabled:opacity-60"
    >
      <span className="grid min-w-0 flex-1">
        <Name name={name} />
        <span className="min-w-0 text-ui-12 leading-snug text-muted-foreground"><About about={about} /></span>
      </span>
      <HugeiconsIcon icon={onDisk ? PlayIcon : Download01Icon} strokeWidth={1.75} className="size-4 shrink-0" />
      <span className="sr-only">{t(onDisk ? "imageEdit.load" : "imageEdit.download")}</span>
    </DropdownMenuItem>
  );
}

const Heading = ({ children }: { children: string }) => (
  <p className="text-balance px-3 pt-1 text-center font-heading text-ui-15 font-medium">{children}</p>
);

export function EditModelOffers({
  title,
  models,
  onGet,
}: { title: string | null; models: readonly EditModel[]; onGet: OnGet }) {
  const t = useT();
  const cards = useEditOffers(models);
  const plans = useOfferPlans(cards);
  const planOf = (card: StarterCard) => plans.get(planKey(card.option));
  const rows = (title === null ? cards : cards.slice(1)).filter((card) => {
    const plan = planOf(card);
    return plan === undefined || (plan !== null && !plan.incompatible_reason);
  });
  return (
    <>
      {title !== null && (cards[0] ? <FirstOffer card={cards[0]} plan={planOf(cards[0])} title={title} onGet={onGet} /> : <Heading>{title}</Heading>)}
      {rows.length > 0 && (
        <>
          <DropdownMenuLabel className="text-xs font-normal text-muted-foreground">{t("imageEdit.getAnother")}</DropdownMenuLabel>
          {rows.map((card) => <OfferRow key={card.entry.id} card={card} plan={planOf(card)} onGet={onGet} />)}
        </>
      )}
    </>
  );
}
