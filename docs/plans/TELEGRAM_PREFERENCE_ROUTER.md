# Telegram preference router implementation plan

Status: proposed

Tracks: [GitHub issue #1](https://github.com/Vlislavn/Schabaschkascuhen/issues/1)

## Summary

Make Telegram the natural-language control surface for post-registration job-search preferences.
Ordinary text from a registered user will be routed through a small local LLM into a closed,
strictly validated tool-call schema. The server will apply valid calls atomically, persist one
preference snapshot per user, and return a deterministic confirmation. Invalid, ambiguous, or
unsupported requests must never change state.

The implementation spans this repository and the editable sibling `schabasch-tg-bot` package. It
remains fully local and must pass a frozen multilingual router benchmark before runtime enablement.

## Persistence and preference model

- Store mutable state for every user in `data/preferences/<user>.json`. Each versioned document
  contains the current preference snapshot, its revision, and the previous snapshot used by undo.
- Bootstrap a missing state file from the user's effective base/overlay configuration, then merge
  the runtime snapshot last in `users.load()`. Never rewrite the commented `config/profile.yaml`;
  registration YAML remains bootstrap and identity data.
- Persist with a process lock and temporary-file/atomic-replace sequence. A message containing
  several calls is validated and applied to an in-memory copy, then written once. Any failed call
  aborts the entire message.
- Keep one canonical representation for:
  - nationwide search;
  - resolved cities with coordinates, radius, and `high | normal | low | exclude` priority;
  - shared English/German queries;
  - magnets and repellents;
  - `remote_only | hybrid | onsite` work-mode priorities.
- Migrate the legacy `remote-only` repellent into `work_modes.remote_only=exclude` when bootstrapping
  state. Retain other hard-filter repellents unchanged.
- Undo restores the complete snapshot from before the previous mutating message and consumes that
  undo record. `show_preferences` and `undo_last_preference_change` are standalone calls.

## Mutation service and search behavior

- Create one authoritative service implementing the issue's closed operations: show, city
  add/remove/priority/radius, query replace/add, magnet and repellent add/remove, work-mode priority,
  and undo.
- Use strict typed arguments, trimmed strings, case-insensitive deduplication, radius bounds of
  1–300 km, default radius 40 km, at most 20 final queries, and bounded value lengths. Resolve every
  city through `registration.resolve_city()`; unknown cities produce zero mutation.
- Project non-excluded cities into `search.cities` and `geo.anchors`, ordered high, normal, then low.
  Keep excluded cities only in preference state so they remain inspectable and undoable.
- Apply city collection multipliers high `1.5`, normal `1.0`, low `0.5`, exclude `0`:
  - JobSpy adjusts `results_wanted` per query/city pair.
  - Arbeitsagentur uses page caps `15/10/5/0` and the configured city radius for `umkreis`.
  - Other sources consume the active city/anchor projection without source-specific volume changes.
- Multiply the production slate score by city and work-mode weights high `1.15`, normal `1.0`, low
  `0.85`. Match a vacancy to the nearest configured anchor within its radius.
- Remove excluded city/work-mode cards before exploit and explore selection, including reopened
  saved slates. `remote_only=high` enables the existing worldwide LinkedIn pass; normal/low accepts
  remote results without adding that pass; exclude suppresses remote-only cards.
- Preference changes affect the next fetch/slate rebuild. Existing nightly and manual refetch flows
  remain the synchronization point.

## Router, API, and Telegram integration

- Define one strict Pydantic discriminated-union schema owner with `extra="forbid"`. The router may
  return exactly one of:

  ```json
  {"status": "calls", "calls": []}
  {"status": "clarify", "calls": [], "question": "..."}
  {"status": "unsupported", "calls": []}
  ```

- Limit one message to eight calls. Clarification, unsupported, invalid JSON, invalid schema, and
  semantic validation failures always produce zero state change.
- Add `llm.roles.preference_router`, temperature `0`, using `make_llm_client()`. Give the model only
  the current relevant preferences and closed tool schemas—never secrets, arbitrary configuration,
  infrastructure knobs, file paths, or command access.
- Add these server interfaces:
  - `GET /preferences?user=...`;
  - `POST /preferences/apply` for already structured, validated calls;
  - `POST /preferences/message` for text → route → validate → atomic apply.
- Responses include `status`, `mutated`, effective preferences, a typed error code when applicable,
  and deterministic `changes[{path, old, new}]`. The server, not the model, writes confirmation text.
- Preserve `/queries` and `/update-queries` by delegating them to the mutation service. This removes
  the current default-user restriction without touching `profile.yaml`.
- In `schabasch-tg-bot`, add `/preferences` and `/undo`. Register a generic non-command text handler
  after registration and note conversations, so every ordinary message from a registered user goes
  to `/preferences/message`.
- Keep one pending clarification in Telegram `context.user_data`; combine the original request and
  one answer for a single reroute. Use a bounded 180-second HTTP timeout and preserve existing user
  resolution and isolation.

## Evaluation and ship gate

- Commit `tests/fixtures/preference_router_gold.jsonl` version 1 with exactly 400 manually reviewed
  cases: 180 single-operation, 80 multi-operation, 40 context-dependent, 40 clarification, 30
  unsupported, and 30 adversarial cases.
- Freeze a stratified 160-case dev split and a locked 240-case test split. The locked split contains
  80 primary-English, 80 German, and 80 Russian cases, with code-switching tags and every tool
  represented. The router model must not generate its own GOLD.
- Tune prompt/schema only on dev. Once the prompt, schema, and manifest are frozen, do not adapt them
  from locked-test failures; advance to the next model instead.
- Add `schabasch eval-preference-router` with split, runs, model, and output options. Grade with
  deterministic hard checks:
  - schema validity;
  - exact ordered tools and normalized arguments;
  - final-state delta after executing calls in an isolated state;
  - clarification accuracy and no-mutation safety;
  - multi-call completeness, per-tool errors, and confusion matrix;
  - N=3 stability, Pass@3, and Pass³.
- Store immutable per-candidate run artifacts: manifest, trial JSONL, typed failure reasons, and
  report JSON. Record dataset/version hash, exact prompt and schema hashes, model tag/digest,
  decoding settings, code revision, run index, and timing.
- Evaluate `qwen3.5:0.8b`, then `qwen3.5:4b`, then `qwen3:8b`; stop at the smallest model satisfying
  all issue thresholds. Retain failed reports. If none passes, keep the runtime router disabled.
- Runtime enablement requires an acceptance manifest whose model digest, prompt hash, and schema hash
  match the configured router. Any mismatch fails closed.
- Run models one at a time under the repository's memory-safe protocol: pre-sweep resident model
  processes, verify headroom, stream logs/artifacts, watchdog process-tree RSS, swap growth, free RAM,
  and deadline, then unload and sweep after completion.

## Verification and acceptance

- Unit-test every operation, normalization and boundary rule, city resolution, work modes,
  multi-call atomicity, deterministic diffs, and whole-message undo.
- Test persistence across reload, concurrent writes, default-profile byte preservation, user
  isolation, and rollback after semantic or filesystem failure.
- Test collection multipliers, radius propagation, priority ranking, exclusions from exploit and
  explore, nationwide behavior, and backward-compatible query endpoints.
- Replay captured LLM JSON snapshots through the real schema boundary for valid calls,
  clarification, unsupported intent, extra fields, invalid tools/arguments, and malformed JSON.
- Test Telegram handler precedence, generic-text routing, clarification follow-up, deterministic
  confirmations, timeouts, `/preferences`, and `/undo` against an in-process server.
- Run the complete core and bot test suites, then the guarded locked benchmark. Update both READMEs
  and example configuration with persistence, supported requests, selected model, acceptance
  manifest, and next-refresh semantics.

## Explicit decisions

- Scope includes the core repository and the sibling Telegram bot package.
- City priority affects collection and ranking.
- All users use the same runtime preference-state format.
- Ordinary registered-user Telegram text is routed automatically.
- Undo reverses the complete previous message, not one call within it.
- The real local-model ship gate is mandatory and fail closed.
- No general-purpose agent, arbitrary configuration editing, YAML generation, or infrastructure
  control is introduced.

## Reference discipline

The evaluation design follows local IVAI and benchmark conventions: frozen holdouts, deterministic
hard/state grading, typed failures, immutable run provenance, and N-run reliability. Relevant
reference implementations include ARE's hard-before-soft validation and multi-run reporting, IVAI's
dev/holdout firewall, and KatherLab's immutable manifests and fail-closed missing-result policy.
