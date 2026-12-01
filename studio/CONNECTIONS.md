# Connections to other Unsloth instances

A **Remote Unsloth** connection points one Unsloth instance at another one — Desktop or Studio on
another machine, a box on the LAN, or a server behind Cloudflare HTTPS. It is a first-class
connection type, not an OpenAI shim: the two instances exchange a capability handshake so the
connecting side knows exactly what the remote can do and switches the rest off in its own UI.

Other connection types (OpenAI, Anthropic, llama.cpp, vLLM, Ollama) reach a model server through
its `/v1` compatibility surface. That is all those servers have. Unsloth has more, and a generic
client cannot see it — which is why a remote Unsloth used to behave like a degraded llama.cpp
server (unslothai/unsloth#20442).

## Add one in Studio

1. On the **remote** machine: Settings → Security → API keys, create an `sk-unsloth-...` key, and
   make sure the instance is reachable — LAN access, `unsloth studio --secure`, or your reverse
   proxy. Nothing new to enable for this feature.
2. On the **connecting** machine: Settings → Connections → **Remote Unsloth** (in the Local group).
3. Base URL: the remote's address, with or without `/v1` — `http://192.168.1.20:8888/v1` or
   `https://studio.example.com`. API key: the `sk-unsloth-...` key from step 1.
4. Save. The remote's models list, and each model reports what that instance advertised.

## What the handshake decides

After you save, and then on a recurring sync, the connecting instance asks the remote what it can
do. That answer is per connection and drives real controls rather than a vendor guess. Two clocks
are involved: the composer acts on an answer up to 15 minutes old (`REMOTE_CAPABILITIES_TTL_MS`),
and a persisted answer older than 24 hours is treated as never asked
(`REMOTE_UNSLOTH_CAPABILITY_MAX_AGE_MS`).

- **A `false` turns the control off**: tools and code execution, web search, RAG, MCP tools, image
  attachments, and the Thinking pill. Each refusal carries a sentence explaining it, offered as the
  control's tooltip. Whether the user actually sees that sentence depends on the control still being
  hoverable, and a control switched off by a refusal is exactly the case where browsers stop showing
  tooltips - so the reliable part of the contract is the control going off, not the explanation
  arriving with it. Surfacing the reason is still open work.
- **No answer turns nothing off.** An older build without the handshake route, an offline host, or a
  key the remote does not accept all leave the normal rules in place. Unknown is never read as
  incapable - that would be the same silent degradation the connection exists to avoid.
- **Answers expire.** A day-old answer is dropped rather than acted on, so updating the remote is
  enough to get a control back; nothing is cached as permanently off.
- MCP is gated on the peer accepting tool calls, not on whether it runs its own MCP servers: those
  are configured here, and their tools go out in the request the peer has to accept.

Image generation on a remote instance is not wired up yet, so the Images pill stays off for remote
connections whatever the handshake says - an advertised capability we cannot yet drive would be a
worse lie than an absent control.

LAN and HTTPS remotes are identical from here; both reuse the same secure-access machinery and the
same key as any other API caller. A managed account is restricted to public-network base URLs, so a
private LAN address needs a self-hosted or local account (same rule as every other connection).

## The handshake

`GET /v1/unsloth/capabilities`, authenticated like the rest of `/v1` (Bearer key, or `x-api-key`).
That is the only mount for it, and the reply carries `Cache-Control: no-store` — a peer has to see a
capability change inside its own TTL, and no intermediary can judge how old the answer is.

```json
{
  "object": "unsloth.instance.capabilities",
  "protocol_version": 1,
  "instance_id": "<64 hex, opaque, no install path>",
  "studio_version": "…",
  "auth": { "schemes": ["bearer", "x-api-key"], "api_key_prefix": "sk-unsloth-" },
  "endpoints": { "/v1/chat/completions": true, "/v1/models": true, "/props": true },
  "capabilities": { "tools": true, "mcp": false, "sandbox": false, "...": "every flag, always present" },
  "capability_names": ["tools", "rag"],
  "details": { "platform": "linux", "mcp_server_count": 3 }
}
```

`GET /v1/models` carries a matching `unsloth` block on each row (`protocol_version`, `capabilities`,
`instance_id`) so a peer can identify its own kind from the listing alone. Every OpenAI field stays
untouched, so a plain OpenAI client sees exactly what it saw before.

A client that does not recognise the shape ignores all of it. A client that gets a 404 (an instance
older than this handshake) has learned nothing - which is not the same as being refused. The connection
carries on over `/v1/chat/completions` under the normal rules, and only an advertised `false` switches a
control off.

### What each flag means

| Flag | Advertises | Signal on the serving instance |
|---|---|---|
| `tools` | the Studio tool loop runs here | `core.inference.studio_tool_loop` present |
| `mcp` | at least one MCP server is configured | rows in `storage/mcp_servers_db.py` |
| `sandbox` | python **and** terminal run OS-isolated | the live probe behind `/api/sandbox/capability`; "not checked yet" reads as false, never as true |
| `rag` | retrieval-augmented context is available | `core/rag` present |
| `deep_research` | deep-research runs are available | `core/research` present |
| `compaction` | history compaction runs here | `core.inference.compaction_transcript` present |
| `prompt_caching` | prompt cache reuse is implemented | `core.inference.chat_swap_kv` present |
| `thinking_controls` | `enable_thinking` / reasoning-effort controls are honoured | field on `ChatCompletionRequest` |
| `structured_output` | JSON-schema responses are honoured | `response_format` on `ChatCompletionRequest` |
| `vision_input` | image parts in a message are accepted | `core.inference.chat_media_swap` present |
| `image_generation` | the generate-image tool is available | `core.inference.generate_image_tool` present |
| `audio_speech`, `audio_transcription`, `embeddings` | those routes answer here | registered route paths on this app |

Flags describe **this instance**, not one of its models: whether a specific model can actually carry
tools or vision still comes from its own row, exactly as it does locally.

## What is not wired yet

Honest list for reviewers; each item needs its own slice:

- Compaction and image generation are not gated on these flags yet: compaction runs locally whatever
  the peer advertises, and the Images pill stays off for a remote connection rather than offering a path
  that is not wired. Everything else above - tools, code execution, web search, RAG, MCP, deep research,
  image attachments and the Thinking controls - does act on the answer.
- Streaming tool-extras parity across **every** Studio tool over `/v1` is only as good as the existing
  external-provider path; some tools that need host-side state (browser, computer use) are not usable
  through a remote instance yet.
- Capability caching/invalidation on the client side: the handshake is read when a connection is
  checked or saved, not continuously.

## LAN and HTTPS remotes

The base URL is any address that reaches the other instance: `http://192.168.1.20:8888`, a host name,
or the HTTPS endpoint from `unsloth studio --secure` / a Cloudflare tunnel. Authentication is that
instance's own API key, so the remote keeps the same auth model it uses for any other `/v1` client.

Outbound requests are validated like every other provider base URL (`validate_provider_base_url`):
cloud metadata endpoints are refused, and managed accounts stay restricted to public addresses.

## Protocol rules

- `protocol_version` is bumped only by an **additive** change that old readers can ignore; a breaking
  change ships a new version side by side rather than redefining the old one.
- Unknown flags on either side are ignored, but a client reports them in `unknown_capabilities` so drift
  is visible instead of silent.
- Adding a flag: extend `REMOTE_CAPABILITIES` in `core/inference/remote_unsloth.py`, probe it in
  `routes/unsloth_instance.py`, and add a row to the table above. The frontend keeps its own copy of
  the list (`REMOTE_UNSLOTH_FLAGS` in `remote-unsloth-capabilities.ts`, same order), so it has to be
  updated there too; nothing enforces that the two stay in step.

## Tests

`studio/backend/tests/test_remote_unsloth_connections.py` covers the registry row, the handshake shape,
a probe that raises, junk/older-instance handling on the client, additive model rows, and the borrowed
vs owned HTTP client paths, and that the handshake reply is not cacheable.
