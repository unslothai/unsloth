// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { ComposerPictures } from "@/features/create";
import { toast } from "@/lib/toast";

import type { StagePicture } from "./source-dropzone";

/** What the open tool works from, offering the picture on screen while there is none. */
export function ComposerSources({
  images,
  word,
  stage,
  onRemove,
  onUseStage,
}: {
  images: readonly string[];
  /** What the model calls an input: "Image" or "Picture". */
  word: string;
  stage: StagePicture | null;
  onRemove: (index: number) => void;
  onUseStage: (dataUrl: string, id: string) => void;
}) {
  const [reading, setReading] = useState(false);
  if (images.length === 0) {
    if (!stage) return null;
    return (
      <Button
        type="button"
        variant="secondary"
        size="sm"
        className="ml-1 w-fit gap-2 rounded-xl"
        disabled={reading}
        onClick={() => {
          setReading(true);
          stage
            .read()
            .then((dataUrl) => onUseStage(dataUrl, stage.id))
            .catch(() => toast.error("Could not read the image"))
            .finally(() => setReading(false));
        }}
      >
        {reading ? (
          <Spinner className="size-4" />
        ) : (
          stage.thumb && (
            <img
              src={stage.thumb}
              alt=""
              className="size-6 rounded-md object-cover"
            />
          )
        )}
        Use the selected image
      </Button>
    );
  }
  return (
    <ComposerPictures
      pictures={images.map((src, index) => ({
        src,
        label: `${word} ${index + 1}`,
      }))}
      onRemove={onRemove}
    />
  );
}
