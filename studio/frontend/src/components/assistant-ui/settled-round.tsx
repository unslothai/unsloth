// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type SettledRoundGate,
  createSettledRoundGate,
} from "@/components/assistant-ui/settled-round-gate";
import { sameRound } from "@/components/assistant-ui/settled-round-props";
import { type AssistantClient, AuiProvider, useAui } from "@assistant-ui/react";
import { type FC, type PropsWithChildren, memo, useMemo } from "react";

type RoundProps = PropsWithChildren<{ startIndex: number; endIndex: number }>;

/** One per message row, shared by its rounds. */
const gates = new WeakMap<AssistantClient, SettledRoundGate>();

function gateFor(aui: AssistantClient): SettledRoundGate {
  let gate = gates.get(aui);
  if (!gate) gates.set(aui, (gate = createSettledRoundGate(aui)));
  return gate;
}

/** A thinking or tool round that stays out of the work of a reply growing below it. */
export function settledRound(Round: FC<RoundProps>): FC<RoundProps> {
  const Settled = memo<RoundProps>((props) => {
    const aui = useAui();
    const { startIndex } = props;
    const client = useMemo(() => gateFor(aui).round(startIndex), [aui, startIndex]);
    return (
      <AuiProvider value={client}>
        <Round {...props} />
      </AuiProvider>
    );
  }, sameRound);
  Settled.displayName = "SettledRound";
  return Settled;
}
