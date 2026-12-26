// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LazyImportBoundary } from "@/components/lazy-import-boundary";
import { getAuthSessionEpoch, hasSettledAuthSession } from "@/features/auth";
// eslint-disable-next-line no-restricted-imports -- the index would load the Create pages with the app shell.
import { skipNews } from "@/features/create/news-seen";
import { useRouterState } from "@tanstack/react-router";
import { Suspense, lazy, useEffect } from "react";
import { loadOnboarding, saveOnboarding } from "./api";
import { ONBOARDING_PAGES, decideOnboarding, isAutomated } from "./lib/pages";
import { useOnboardingStore } from "./store";

const OnboardingDialog = lazy(() =>
  import("./components/onboarding-dialog").then((m) => ({
    default: m.OnboardingDialog,
  })),
);

export function OnboardingMount() {
  useRouterState({ select: (s) => s.location.pathname });
  const settled = hasSettledAuthSession();
  const epoch = getAuthSessionEpoch();
  const pages = useOnboardingStore((s) => s.pages);

  // biome-ignore lint/correctness/useExhaustiveDependencies: epoch is the trigger, so a switched account decides afresh.
  useEffect(() => {
    if (!settled || isAutomated(globalThis.navigator)) return;
    let cancelled = false;
    useOnboardingStore.getState().close();
    loadOnboarding()
      .then((record) => {
        if (cancelled) return;
        const decision = decideOnboarding(record);
        if (decision.kind === "adopt") {
          void saveOnboarding([...ONBOARDING_PAGES], true).catch(() => {});
        } else if (decision.kind === "show") {
          if (!record.saved) skipNews();
          useOnboardingStore.getState().show(decision.pages);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [settled, epoch]);

  if (!pages) return null;
  return (
    <LazyImportBoundary fallback={null}>
      <Suspense fallback={null}>
        <OnboardingDialog key={pages.join()} pages={pages} />
      </Suspense>
    </LazyImportBoundary>
  );
}
