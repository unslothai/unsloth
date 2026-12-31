// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { RecordedModelMark } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import { resolveOwnerProviderLogo } from "@/features/hub";
import type { ReactElement } from "react";
import { ProviderMark } from "./usage-parts";
import {
  LOCAL_PROVIDER,
  type UsageModel,
  type UsageProvider,
} from "./usage-report";

export function ModelMark({
  model,
  provider,
}: {
  model: UsageModel;
  provider: UsageProvider | undefined;
}): ReactElement {
  const id = model.detail ?? model.label;
  const name = (id.split("/").pop() ?? id).split(":")[0];
  const maker = resolveOwnerProviderLogo("unsloth", name);
  if (!maker && model.provider !== LOCAL_PROVIDER) {
    return <ProviderMark provider={provider} className="size-4.5" />;
  }
  return (
    <span className="flex size-4.5 shrink-0 items-center justify-center [&>*]:size-4.5!">
      <RecordedModelMark
        modelId={maker ? `unsloth/${name}` : id}
        label={model.label}
      />
    </span>
  );
}
