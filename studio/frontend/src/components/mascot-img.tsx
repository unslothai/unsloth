// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ComponentProps, useState } from "react";

// Inlined so the fallback can never 404.
import fallbackMascot from "@/assets/mascot-fallback.webp?inline";

const LEADING_SLASH = /^\//;

export function publicAssetUrl(path: string): string {
  return encodeURI(import.meta.env.BASE_URL + path.replace(LEADING_SLASH, ""));
}

type MascotImgProps = { src: string } & Omit<
  ComponentProps<"img">,
  "src" | "onError"
>;

export function MascotImg(props: MascotImgProps) {
  return <MascotImgInner key={props.src} {...props} />;
}

type Stage = "primary" | "retry" | "fallback";

function MascotImgInner({ src, alt = "", ...rest }: MascotImgProps) {
  const [stage, setStage] = useState<Stage>("primary");

  const url = publicAssetUrl(src);
  const effectiveSrc =
    stage === "primary"
      ? url
      : stage === "retry"
        ? `${url}${url.includes("?") ? "&" : "?"}retry=1`
        : fallbackMascot;

  return (
    <img
      draggable={false}
      {...rest}
      src={effectiveSrc}
      alt={alt}
      onError={() => setStage((s) => (s === "primary" ? "retry" : "fallback"))}
    />
  );
}
