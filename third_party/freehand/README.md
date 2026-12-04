# Freehand runtime (vendored, unmodified)

`runtime/`, `prompt.md` and `LICENSE` are copied verbatim from microsoft/FreeHand (MIT),
commit `bbf24ccf66b074bbefdfd359ec3be124a1f2562a` (2026-12-03): `src/freehand/runtime/` and `src/freehand/prompt.md`.

`src/cah/freehand.py` runs this runtime inside each SWE-bench container the way Freehand's own Harbor adapter
(`src/freehand/integrations/harbor.py`) does: upload the session dir (`src/`, `prompt.md`, `config.json`, `task.md`) to
`/freehand`, start `src/agent.py` with `FREEHAND_SESSION=/freehand`, and download the session dir afterwards. Only the
config differs from the adapter's: the OpenRouter endpoint, the model, its sampling fields, a turn and cost cap, and
an environment filter that keeps the API key out of the model's bash commands.
