"use client";

import { useMessageTiming, useMessage } from "@assistant-ui/react";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { studioAnswerTokens } from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { FC, ReactNode } from "react";

type Translate = ReturnType<typeof useT>;

const formatTimingMs = (ms: number | undefined): string => {
  if (ms === undefined) return "—";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
};

const formatNumber = (n: number): string => {
  return n.toLocaleString();
};

/** A user stop wins over the stream's last finish_reason. */
function stopReasonLabel(
  t: Translate,
  finishReason: unknown,
  incompleteReason?: unknown,
): string | null {
  if (incompleteReason === "cancelled") return t("generationStats.timing.stoppedByYou");
  switch (finishReason) {
    case "stop":
      return t("generationStats.timing.endOfTurn");
    case "length":
      return t("generationStats.timing.lengthLimit");
    case "tool_calls":
    case "function_call":
      return t("generationStats.timing.toolCall");
    case "content_filter":
      return t("generationStats.timing.contentFilter");
    default:
      return typeof finishReason === "string" && finishReason ? finishReason : null;
  }
}

const tokens = (t: Translate, n: number): string =>
  t(n === 1 ? "generationStats.tokensOne" : "generationStats.tokens", { count: formatNumber(n) });

const formatRate = (r: number | undefined): string => {
  if (r === undefined || !Number.isFinite(r)) return "—";
  return `${Math.round(r).toLocaleString()} tok/s`;
};

const Row: FC<{ label: string; plain?: boolean; children: ReactNode }> = ({ label, plain, children }) => (
  <div className="flex items-center justify-between gap-4">
    <span className="text-muted-foreground">{label}</span>
    <span className={plain ? undefined : "font-mono tabular-nums"}>{children}</span>
  </div>
);

export const MessageTiming: FC<{
  className?: string;
  side?: "top" | "right" | "bottom" | "left";
}> = ({ className, side = "right" }) => {
  const timing = useMessageTiming();
  const message = useMessage();
  const t = useT();

  if (timing?.totalStreamTime === undefined) return null;

  const custom = (
    message.metadata as Record<string, unknown> | undefined
  )?.custom as
    | {
        serverTimings?: Record<string, number>;
        contextUsage?: {
          cachedTokens?: number;
          cacheWriteTokens?: number;
        };
        stopReason?: unknown;
        incomplete?: { reason?: unknown };
      }
    | undefined;
  const st = custom?.serverTimings;
  const stopReason = stopReasonLabel(t, custom?.stopReason, custom?.incomplete?.reason);
  const draftN = st?.draft_n ?? 0;
  const draftAccepted = st?.draft_n_accepted;
  const draftText =
    draftN > 0 && typeof draftAccepted === "number" && Number.isFinite(draftAccepted)
      ? `${formatNumber(draftAccepted)} / ${formatNumber(draftN)} (${Math.round((draftAccepted / draftN) * 100)}%)`
      : null;
  // `??` not `||`: explicit cache_n=0 must not be replaced by stale contextUsage.cachedTokens.
  const cacheHits =
    st?.cache_n ?? custom?.contextUsage?.cachedTokens ?? 0;
  const cacheWrites = custom?.contextUsage?.cacheWriteTokens ?? 0;
  const isDiffusion = (st as { diffusion?: boolean } | undefined)?.diffusion === true;
  // Studio-measured provider timings: prompt time is time to first token, network included.
  const approx =
    (st as { source?: unknown } | undefined)?.source === "studio" ? "~" : "";

  // llama.cpp emits predicted_ms=0 on no-op turns; guard against an Infinity rate.
  const hasPredicted =
    (st?.predicted_n ?? 0) >= 1 && (st?.predicted_ms ?? 0) > 0;
  const predictedRate =
    hasPredicted &&
    st?.predicted_per_second != null &&
    Number.isFinite(st.predicted_per_second)
      ? st.predicted_per_second
      : undefined;

  // Hidden or summarized reasoning: the speed covers the answer, Tokens the whole reply.
  const answerTokens = hasPredicted ? studioAnswerTokens(st, timing.tokenCount) : null;

  const badgeText = predictedRate != null
    ? `${predictedRate.toFixed(1)} tok/s`
    : formatTimingMs(timing.totalStreamTime);

  return (
    // Hoverable, so the figures can be selected and copied from the card.
    <Tooltip disableHoverableContent={false}>
      <TooltipTrigger asChild>
        <button
          type="button"
          data-slot="message-timing-trigger"
          aria-label={t("generationStats.timing.trigger")}
          className={cn(
            "flex items-center rounded-[10px] p-1 font-mono text-chat-icon-fg text-ui-13 tabular-nums transition-colors hover:bg-chat-icon-bg-hover hover:text-chat-icon-fg-hover",
            className,
          )}
        >
          {badgeText}
        </button>
      </TooltipTrigger>
      <TooltipContent
        side={side}
        sideOffset={8}
        variant="rich"
        className="[&_span>svg]:hidden!"
      >
        <div className="grid min-w-40 gap-1.5 text-xs">
          {st ? (
            isDiffusion ? (
            <>
              {timing.firstTokenTime !== undefined && (
                <Row label={t("generationStats.timing.firstToken")}>
                  {formatTimingMs(timing.firstTokenTime)}
                </Row>
              )}
              {st?.diffusion_parallel_tok_s != null && (
                <Row label={t("generationStats.timing.speedInStep")}>
                  {formatRate(st.diffusion_parallel_tok_s)}
                </Row>
              )}
              {st?.diffusion_effective_tok_s != null && (
                <Row label={t("generationStats.timing.effective")}>
                  {formatRate(st.diffusion_effective_tok_s)}
                </Row>
              )}
              {st?.diffusion_output_tok_s != null && (
                <Row label={t("generationStats.timing.output")}>{formatRate(st.diffusion_output_tok_s)}</Row>
              )}
              {st?.diffusion_steps != null && (
                <Row label={t("generationStats.timing.denoising")}>
                  {t(
                    st.diffusion_steps === 1
                      ? "generationStats.timing.stepsOne"
                      : "generationStats.timing.steps",
                    { count: formatNumber(st.diffusion_steps) },
                  )}
                  {st?.diffusion_blocks != null
                    ? `, ${t(
                        st.diffusion_blocks === 1
                          ? "generationStats.timing.blocksOne"
                          : "generationStats.timing.blocks",
                        { count: formatNumber(st.diffusion_blocks) },
                      )}`
                    : ""}
                </Row>
              )}
              {st?.diffusion_canvas != null && (
                <Row label={t("generationStats.timing.canvas")}>{tokens(t, st.diffusion_canvas)}</Row>
              )}
              {(st?.diffusion_wall_ms ?? st?.predicted_ms) != null && (
                <Row label={t("generationStats.timing.generation")}>
                  {formatTimingMs(st.diffusion_wall_ms ?? st.predicted_ms)}
                </Row>
              )}
              {timing.tokenCount !== undefined && (
                <Row label={t("generationStats.timing.answerTokens")}>{formatNumber(timing.tokenCount)}</Row>
              )}
              {(st?.diffusion_prompt_n ?? st?.prompt_n) != null && (
                <Row label={t("generationStats.timing.prompt")}>
                  {tokens(t, st.diffusion_prompt_n ?? st.prompt_n)}
                </Row>
              )}
              <div className="my-0.5 border-t border-border/40" />
              <Row label={t("generationStats.timing.total")}>{formatTimingMs(timing.totalStreamTime)}</Row>
              <Row label={t("generationStats.timing.chunks")}>{timing.totalChunks}</Row>
            </>
            ) : (
            <>
              {st?.prompt_ms != null && (
                <Row label={t("generationStats.timing.promptEval")}>
                  {approx}
                  {formatTimingMs(st.prompt_ms)}
                </Row>
              )}
              {(st?.prompt_n ?? 0) > 1 &&
                st?.prompt_per_second != null &&
                st.prompt_per_second > 0 && (
                <Row label={t("generationStats.timing.promptSpeed")}>
                  {st.prompt_per_second.toFixed(1)} tok/s
                </Row>
              )}
              {hasPredicted && st?.predicted_ms != null && (
                <Row label={t("generationStats.timing.generation")}>{formatTimingMs(st.predicted_ms)}</Row>
              )}
              {predictedRate != null && (
                <Row label={t("generationStats.timing.speed")}>{predictedRate.toFixed(1)} tok/s</Row>
              )}
              {answerTokens != null && (
                <Row label={t("generationStats.timing.answerTokens")}>{formatNumber(answerTokens)}</Row>
              )}
              {timing.tokenCount !== undefined && (
                <Row label={t("generationStats.timing.tokens")}>{formatNumber(timing.tokenCount)}</Row>
              )}
              {draftText !== null && <Row label={t("generationStats.timing.draftAccepted")}>{draftText}</Row>}
              {timing.firstTokenTime !== undefined && (
                <Row label={t("generationStats.timing.firstToken")}>
                  {formatTimingMs(timing.firstTokenTime)}
                </Row>
              )}
              {st?.diffusion_steps != null && (
                <Row label={t("generationStats.timing.denoisingSteps")}>
                  {formatNumber(st.diffusion_steps)}
                </Row>
              )}
              {st?.diffusion_blocks != null && (
                <Row label={t("generationStats.timing.blocksLabel")}>{formatNumber(st.diffusion_blocks)}</Row>
              )}
              {cacheHits > 0 && (
                <Row label={t("generationStats.timing.cacheHits")}>{formatNumber(cacheHits)}</Row>
              )}
              {cacheWrites > 0 && (
                <Row label={t("generationStats.timing.cacheWrites")}>{formatNumber(cacheWrites)}</Row>
              )}
              <div className="my-0.5 border-t border-border/40" />
              <Row label={t("generationStats.timing.total")}>{formatTimingMs(timing.totalStreamTime)}</Row>
              <Row label={t("generationStats.timing.chunks")}>{timing.totalChunks}</Row>
              {stopReason !== null && (
                <Row label={t("generationStats.timing.stopReason")} plain>{stopReason}</Row>
              )}
            </>
            )
          ) : (
            <>
              {timing.firstTokenTime !== undefined && (
                <Row label={t("generationStats.timing.firstToken")}>
                  {formatTimingMs(timing.firstTokenTime)}
                </Row>
              )}
              {cacheHits > 0 && (
                <Row label={t("generationStats.timing.cacheHits")}>{formatNumber(cacheHits)}</Row>
              )}
              {cacheWrites > 0 && (
                <Row label={t("generationStats.timing.cacheWrites")}>{formatNumber(cacheWrites)}</Row>
              )}
              <Row label={t("generationStats.timing.total")}>{formatTimingMs(timing.totalStreamTime)}</Row>
              <Row label={t("generationStats.timing.chunks")}>{timing.totalChunks}</Row>
              {stopReason !== null && (
                <Row label={t("generationStats.timing.stopReason")} plain>{stopReason}</Row>
              )}
            </>
          )}
        </div>
      </TooltipContent>
    </Tooltip>
  );
};
