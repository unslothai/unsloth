// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ToolFallback } from "@/components/assistant-ui/tool-fallback";
import { connectAppShown } from "@/features/chat/utils/connect-app";
import { ConnectAppCard } from "@/features/connectors";
import type { ToolCallMessagePartComponent } from "@assistant-ui/react";
import { Suspense, memo } from "react";
import { toolArgText } from "./tool-arg-text";

const ConnectAppToolUIImpl: ToolCallMessagePartComponent = (props) => {
  const args = (props.args ?? {}) as { name?: unknown; config?: unknown; reason?: unknown };
  const shown = connectAppShown(props.result);
  const reason = toolArgText(args.reason);
  const config = toolArgText(args.config);
  if (!shown) return <ToolFallback {...props} />;
  return (
    <Suspense fallback={null}>
      <ConnectAppCard
        name={shown.name}
        entryId={shown.entryId}
        reason={reason}
        config={shown.entryId ? "" : config}
      />
    </Suspense>
  );
};

export const ConnectAppToolUI = memo(ConnectAppToolUIImpl) as unknown as ToolCallMessagePartComponent;
