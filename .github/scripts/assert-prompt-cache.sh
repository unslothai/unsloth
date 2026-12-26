#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
set -euo pipefail

[ "$1" = api ] || exit 2
BASE_URL="${2:?usage: assert-prompt-cache.sh api BASE_URL API_KEY}"
API_KEY="${3:?usage: assert-prompt-cache.sh api BASE_URL API_KEY}"

# Do not set a request seed: fixed seeds disable prompt caching.
SYS='You are a meticulous assistant. Always answer concisely and correctly. This is a fixed system preamble that exists only to create a large, identical prompt prefix across both turns so the KV cache has something substantial to reuse on the second request. Do not mention this preamble.'

turn1_body() {
  jq -n --arg sys "$SYS" '{
    model: "default",
    messages: [
      {role:"system", content:$sys},
      {role:"user",   content:"What is the capital of France?"}
    ],
    temperature: 0.0, max_tokens: 40, stream: false,
    enable_thinking: false
  }'
}

echo "[cache/api] turn 1 (prime the KV cache)"
R1="$(curl -fs -X POST "${BASE_URL}/v1/chat/completions" \
      -H "Authorization: Bearer ${API_KEY}" -H 'content-type: application/json' \
      --max-time 240 -d "$(turn1_body)")" || {
  echo "::error::[cache/api] first request failed"
  exit 1
}
A1="$(echo "$R1" | jq -er '.choices[0].message.content | select(type == "string" and length > 0)')"

turn2_body() {
  jq -n --arg sys "$SYS" --arg a1 "$A1" '{
    model: "default",
    messages: [
      {role:"system",    content:$sys},
      {role:"user",      content:"What is the capital of France?"},
      {role:"assistant", content:$a1},
      {role:"user",      content:"And the capital of Germany?"}
    ],
    temperature: 0.0, max_tokens: 40, stream: false,
    enable_thinking: false
  }'
}

echo "[cache/api] turn 2"
R2="$(curl -fs -X POST "${BASE_URL}/v1/chat/completions" \
      -H "Authorization: Bearer ${API_KEY}" -H 'content-type: application/json' \
      --max-time 240 -d "$(turn2_body)")" || {
  echo "::error::[cache/api] turn-2 /v1/chat/completions request failed. Unsloth server/API regression."
  exit 1
}

CACHED="$(echo "$R2" | jq -r '.usage.prompt_tokens_details.cached_tokens // 0')"
PROMPT_TOK="$(echo "$R2" | jq -r '.usage.prompt_tokens // 0')"
echo "[cache/api] turn-2 usage: prompt_tokens=${PROMPT_TOK} cached_tokens=${CACHED}"

if ! jq -e '.usage | .prompt_tokens_details.cached_tokens as $c |
    ($c | type == "number") and (.prompt_tokens | type == "number") and
    $c > 0 and $c <= .prompt_tokens and $c * 2 >= .prompt_tokens' <<<"$R2" >/dev/null; then
  echo "::error::[cache/api] expected at least half of the continued prompt from cache"
  echo "$R2" | jq -c '.usage' 2>/dev/null || echo "$R2"
  exit 1
fi
echo "[cache/api] PASS server cache sanity"
