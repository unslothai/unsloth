// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { LazyImportBoundary } from "@/components/lazy-import-boundary";
import { Button } from "@/components/ui/button";
import { translate, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { Share01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, Suspense, lazy, useLayoutEffect } from "react";
import type { ModelPickTarget } from "../components/model-selector/types";
import {
  isExtraArgsHydratedForDraft,
  modelConfigDraftKey,
} from "../model-config/model-config-draft";
import { runConfigInbox } from "./inbox";
import { isRunConfigVariantUnresolved } from "./target";

const SharedRunConfigActions = lazy(() =>
  import("./config-ui").then((module) => ({
    default: module.SharedRunConfigActions,
  })),
);

const ConfigReview = lazy(() =>
  import("./config-ui").then((module) => ({
    default: module.SharedRunConfigReview,
  })),
);

export function isRunConfigEditorChange(event: {
  currentTarget: Node;
  target: EventTarget;
}): boolean {
  return (
    event.target instanceof Node && event.currentTarget.contains(event.target)
  );
}

export function SharedRunConfigReview({
  target,
  ...props
}: ComponentProps<typeof ConfigReview> & { target: ModelPickTarget }) {
  const t = useT();
  return (
    <>
      {props.imported && (
        <LazyImportBoundary
          fallback={
            <p role="alert" className="mb-5 text-ui-12 text-muted-foreground">
              {t("modelConfigPage.sharedConfig.summaryFailed")}
            </p>
          }
        >
          <Suspense fallback={null}>
            <ConfigReview {...props} />
          </Suspense>
        </LazyImportBoundary>
      )}
      {isRunConfigVariantUnresolved(target) && (
        <p
          role="status"
          className="mb-5 border-b border-border pb-5 text-pretty text-ui-12 leading-relaxed text-muted-foreground"
        >
          {t("modelConfigPage.sharedConfig.variantUnresolved")}
        </p>
      )}
    </>
  );
}

export function SharedRunConfigControls({
  isDiffusion,
  ...props
}: Omit<
  ComponentProps<typeof SharedRunConfigActions>,
  "hydrated" | "draftKey"
> & {
  isDiffusion: boolean;
}) {
  const t = useT();
  const { target, canImport } = props;
  const key = modelConfigDraftKey(
    target.configId ?? target.id,
    target.ggufVariant,
  );
  useLayoutEffect(() => {
    if (canImport) {
      return runConfigInbox.retainEditor(key, (request) => {
        toast.info(translate("modelConfigPage.sharedConfig.importCancelled"), {
          id: request.id,
          description: translate("modelConfigPage.sharedConfig.importCancelledDescription"),
        });
      });
    }
  }, [canImport, key]);
  const fallback = (
    <Button
      type="button"
      size="icon-sm"
      variant="outline"
      className={props.className}
      aria-label={t("modelConfigPage.sharedConfig.share")}
      title={t("modelConfigPage.sharedConfig.share")}
      disabled
    >
      <HugeiconsIcon
        icon={Share01Icon}
        strokeWidth={1.75}
        className="size-[calc(1rem*var(--ui-space-scale,1))]"
      />
    </Button>
  );
  return (
    <LazyImportBoundary fallback={fallback}>
      <Suspense fallback={fallback}>
        <SharedRunConfigActions
          {...props}
          draftKey={key}
          hydrated={isDiffusion || isExtraArgsHydratedForDraft(key)}
        />
      </Suspense>
    </LazyImportBoundary>
  );
}
