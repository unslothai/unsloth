// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ComponentProps, useState } from "react";

import { ImageDropzone } from "@/components/image-dropzone";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { toast } from "@/lib/toast";

export interface StagePicture {
  id: string;
  thumb?: string;
  read: () => Promise<string>;
}

/** The upload box, offering the picture on screen while it is empty. */
export function SourceDropzone({
  stage,
  ...props
}: Pick<ComponentProps<typeof ImageDropzone>, "value" | "onChange" | "cropSubject"> & { stage: StagePicture | null }) {
  const [reading, setReading] = useState(false);
  const useStage = async (picture: StagePicture) => {
    setReading(true);
    try {
      props.onChange(await picture.read(), picture.id);
    } catch {
      toast.error("Could not read the image");
    } finally {
      setReading(false);
    }
  };
  return (
    <div className="grid gap-1.5">
      <ImageDropzone {...props} />
      {!props.value && stage && (
        <Button
          type="button"
          variant="secondary"
          size="sm"
          className="w-full gap-2"
          disabled={reading}
          onClick={() => void useStage(stage)}
        >
          {reading ? (
            <Spinner className="size-3.5" />
          ) : (
            stage.thumb && <img src={stage.thumb} alt="" className="size-5 rounded object-cover" />
          )}
          Use the selected image
        </Button>
      )}
    </div>
  );
}
