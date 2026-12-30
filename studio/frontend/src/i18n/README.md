# i18n Contribution Guide

- `locales/en.ts` is the one English catalog: add and edit English strings there, as always. The app never imports it directly; it loads in three parts derived from it by `en/split.ts`:
  - `en/startup.ts`: everything outside `LAZY_SURFACES`. It loads with the app, so English never flashes raw keys.
  - `en/surfaces.ts`: the namespaces in `LAZY_SURFACES` (the chat screen, model picker, Run settings, characters and assistants, Translate, Skills, Decisions, the prompt queue), minus the subtrees listed under each that startup modules render. A module that names one of these keys adds `import "@/i18n/en/surfaces";` (or the relative `.ts` path in node-tested helpers), so the strings arrive with that module's chunk.
  - `en/agent.ts`: the `claw` namespace, split off in the same way. A module that names one of these keys adds `import "@/i18n/en/agent";`.
  - Builds replace all parts with their literal strings (`vite-plugin-english-split.ts`), so `locales/en.ts` stays off the startup path. `tests/i18n-surface-strings.test.ts` names any module that uses a lazy key without importing its part; if a startup module renders it, add its subtree to that namespace's list in `LAZY_SURFACES` instead. `npm run bundle:check` measures the startup set.
- Non-English locale files may be partial. Missing keys must fall back to English at runtime.
- Use BCP 47 locale tags for new languages, for example `zh-CN`, `pt-BR`, `ja-JP`, and `ko-KR`.
- A new locale needs its `locales/<code>.ts` file (export named after the code without the hyphen), a `LOCALES` entry and loader in `messages.ts`, an overlay entry in `check-parity.ts`, plural templates in `features/profile/utils/stats-format.ts`, and, for a right-to-left script, `RTL_LOCALES` in `features/chat/artifacts/html-frame.tsx`. Regional variants (Traditional Chinese, Latin American Spanish) are routed in `locale-store.ts`.
- Do not change fallback logic to hide missing translations.
- Do not add automatic DOM translation, MutationObserver text replacement, or runtime guess-based translation.
- Preserve interpolation variables exactly, for example `{count}`, `{model}`, and `{provider}`.
- Keep product and technical names unchanged unless there is an established localized name, for example `Unsloth`, `LoRA`, `GGUF`, and `Hugging Face`.
- Keep translation changes small and reviewable. Prefer separate commits for runtime changes, UI migration, and locale text.
- When adding user-facing Unsloth UI text, add the English message key first and add non-English overrides only when the translation is clear.
- Run `npm run i18n:check` before committing to ensure there are no shape mismatches or placeholder discrepancies in the non-English overlays.
- CI runs `npm run i18n:check:strict`, which also fails on missing keys. The runtime fallback stays as a safety net, but a key that only exists in `en.ts` renders English inside a translated UI, so add every new key to all overlays in the same change.
