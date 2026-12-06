# Jev Triage

A minimal wrapper around `backend/limo_jev.py`. The script is the audited
artifact; it is copied byte-for-byte from
`nanyanglimousine/scripts/limo_jev.py`
(`ce159f30…`, 2026-11-25) and must not be edited here without re-verifying the
thresholds against the live API. Re-copy it when the original changes.

The backend runs it with `sys.executable -u` and forwards stdout/stderr to the
page over SSE; nothing about the triage logic lives in `main.py`.

## Fan-out page (`/fanout`)

A second, independent demo: four copy jobs from one fixed sample booking
(`fanout.SAMPLE_BOOKING`, made up — no real customer), run twice — one by one,
then all at once — with both stopwatches, token totals and outputs side by side.
All of it lives in `backend/fanout.py` (jobs, prompts, checks, runners, rate
limit); `main.py` only adds the three `/api/fanout/*` routes and `/fanout`.

- Input is fixed by design. The page has no way to type in a real booking.
- Each job is one `/v1/chat/completions` call. `llm_settings()` prefers
  `LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL` and falls back to the workspace
  gateway's `ANTHROPIC_BASE_URL`/`ANTHROPIC_AUTH_TOKEN`/`ANTHROPIC_MODEL`.
- Checks (length, one line, invented phone, invented price) run in code after
  each job, never in the model. A failure is shown, not hidden — the output stays
  on the page and the chip says which check failed.
- `MAX_TOKENS` is sized for a reasoning model's hidden reasoning, not for the
  copy. A budget too small for the reasoning returns an empty answer with
  `finish_reason: "length"`; the error names that as the thing to raise.
- At most 20 runs per rolling hour, process-wide (`RateLimiter` in `fanout.py`),
  so a stranger who finds the public URL cannot spend the model quota. One run
  is both passes — eight calls.

Tests: `.venv/bin/python -m pytest tests -q` (no model is called; a fake LLM
stands in). `pytest` is not in `requirements.txt` — it is only needed locally.

## Crew page (`/crew`)

A third demo: a two-agent CrewAI crew — a **reply writer**, then a **reply
checker** that approves or rewrites the draft — run sequentially on one message
the reader types, with the crew's verbose console output streamed line by line.

- **`crewai==1.15.44` is pinned in `requirements.txt`**, and `crew.PINNED_CREWAI`
  and `main.CREW_PINNED_VERSION` carry the same string. `crew.py` refuses to run on
  any other version and `/api/crew/config` reports a mismatch, so a drifted install
  fails loudly. `tests/test_crew.py` checks all three agree. Do not bump one alone.
- crewai pins **`pydantic<2.13`**, which pulls the whole app down from 2.14 to
  2.12. fastapi is fine on both; check that before raising the crewai pin.
- The crew runs as a **subprocess** (`sys.executable -u crew.py`), the same pattern
  as `limo_jev.py`. The message goes in on **stdin**, never on the command line, so
  it cannot show up in a process list.
- The LLM comes from `fanout.llm_settings()` — the same environment as the
  Fan-out page, not a second configuration. `crew.py` builds it natively
  (`provider="openai"` + `base_url=settings.openai_base_url`) because crewai's
  LiteLLM path cannot infer a provider from a gateway model name like
  `alibaba/deepseek-v4.1-flash`.
- `OTEL_SDK_DISABLED`, `CREWAI_TRACING_ENABLED=false` and
  `CREWAI_DISABLE_VERSION_CHECK` are set before crewai is imported: without them
  every verbose run traces to telemetry.crewai.com and checks PyPI.
- 100 runs per rolling hour, one at a time (`TRIAGE_RUNS_PER_HOUR` in `main.py`) —
  higher than the other pages' 20, because staff demo from this one. The count
  is per-process, so a redeploy or a pod roll starts a fresh hour.

## Triage Crew page (`/triage-crew`)

The full pipeline, also in `backend/triage.py` (run as a subprocess, message on
stdin, same as `crew.py`), with pure logic split out so it is testable:

| Piece | Where |
|---|---|
| Booking lookup, `booking_facts()`, the round loop | `triage.py` |
| Word/phone/price/date checks, `parse_verdict()` | `checks.py` |
| Made-up rows for the tests only (no real customers) | `tests/data/bookings.json`, `tests/data/messages.json` |

- **Routing uses the real script.** `triage.route()` imports `limo_jev` and calls
  `ask_jev` — the audited file is not reimplemented. Below
  `ROUTER_MIN_CONFIDENCE` (0.8) the run stops before any drafting: `staff decides`.
  The threshold is per-intent confidence, not the crew's own reading.
- **The clerk's facts come from the tool, not the agent's prose.** `clerk_tool()`
  records exactly what the lookup returned; the writer and the code checks use that
  string. A model restating the facts in its own words cannot add a detail.
- **`booking` never looks a booking up.** A `booking` message is a *new* booking, so
  `assess_booking()` reads the message and reports which of name, contact, date,
  pickup time, pickup address, drop-off address and passengers are present or
  missing; the writer asks only for the missing ones. If the message quotes an
  existing reference, the reply must say that booking already exists and ask whether
  to change it or start a new one. Every *other* intent uses the clerk lookup.
  The assessment is a deliberately generous heuristic: asking for a detail the
  customer already gave is visible and harmless, missing one is not. Watch the
  place patterns — inside an `re.IGNORECASE` regex a bare `[A-Z]` matches any
  letter, which once read "to book a car" as a drop-off; `(?-i:...)` guards it.
- **Fares come only from the chatbot's price engine (6 Dec 2026).** `fare_for()` reads the pickup and
  stops in code ("from X to Y"), or, when the message has no "to", asks the model for the two place names
  (`route_by_model`, which may only return places written in the message). It sends them and the car to the
  chatbot's `POST {CHAT_API_URL}/quote` (header `x-api-key: CHAT_API_KEY`, both in the booking app's
  `app.env`): knowledge.json prices, the 37,000-place resolver and Google road distance. The reply must state
  that total exactly (`live_total`) and may state only amounts in the breakdown. There is **no price table**:
  with no route or no answer, the reply states no price and says staff will quote. The owner asked that no
  made-up data be used (6 Dec 2026): do not add a fares file back.
- **Only `booking` and `fare_question` skip the booking lookup.**
- **Privacy.** Anyone can type a reference. `phone_matches_booking()` decides whether
  the sender has shown they are the passenger; if not, `verify_reference()` returns
  locked-down facts with no name, phone, fare or time, and the reply may only say the
  reference exists. The code checks compare against those facts, so a leak fails.
- **Driver status** by flight number: `find_by_flight()` needs the flight *and* today
  (Singapore time) *and* exactly one active booking. Two matches is no match.
- **URGENT** is computed in `is_urgent()` and put on every final record by `finish()`;
  the page renders it red at the top, not in the trace. `compliment` is not a Jev
  intent — `refine_intent()` recognises one inside `other`.
- **The code checks win.** `checks.check_reply()` re-runs every rule on every draft;
  `check_wording()` adds the contact/honest/signature rules that apply to every
  reply, and the intent-specific checks add the rest (`confirm`/`asks`, `no_missed_pickup`,
  the fare rules). A round passes only when the checker agent says PASS **and** the
  code agrees, so a checker that rubber-stamps a bad draft does not get a reply
  shipped. `parse_verdict()` treats an unreadable verdict as FAIL.
- **Per-task answers** come from `Task.output`, with an event-listener fallback
  (`_captured_outputs`) for when it is unset. One fresh `Crew` per round: hand-built
  tasks carry the previous draft and the checker's reason into the next round.
- The page's frame contract: `trace` (route/agent/tool/round, `round` numbered) and
  `record` (clerk facts, then each round's draft + checks, then the outcome).
  `main._structured_or_line` decides what is structured and what is a plain line.
- Tests: `tests/test_triage_crew.py` — the lookup's reference-then-phone rules
  (including the ambiguous-phone refusal), all four checks, the verdict parser,
  and the SSE surface. No test calls a model or Jev.

<!-- BEGIN substrait-app contract (v7) — managed by the substrait plugin (link/deploy); edits inside this block are overwritten on update. Delete the whole block to opt out. -->
## Live bookings only (since 6 Dec 2026)

The clerk reads bookings only from the booking app's `GET /api/internal/triage-bookings` (`TRIAGE_LIVE_URL`,
header `X-Crew-Token: CREW_LOOKUP_TOKEN`), once per run. The page has no made-up sample messages and no Sample
switch; staff type the customer's real message. If the booking app does not answer, the run stops with an
error rather than reporting "no booking found". The made-up rows the tests need live in `tests/data/`.
Tests: `tests/test_live_bookings.py`, `tests/test_live_quote.py` (local HTTP servers stand in).

## Drafts for the booking app (since 6 Dec 2026)

`POST /api/internal/draft` (`X-Crew-Token: CREW_LOOKUP_TOKEN`, not in the OpenAPI spec) runs the same
triage crew on one message and returns the final record (`outcome`, `reply`, `intent`, `urgent`, `reason`).
The booking app calls it over the private network (`http://crew:8000`) for messages customers send from
their booking page; it waits its turn behind a page run. Tests: `tests/test_internal_draft.py`.

## AWS deployment (since 1 Dec 2026)

Runs as the `crew` box on the booking app's Lightsail server at `https://crew.nanyanglimousine.com`, behind a
staff login (Caddy basic auth; `deploy/aws/set_crew_login.sh` in the booking app repo). A push to `main` here
is picked up by that server within 5 minutes (`deploy/aws/sync.sh` in the booking app repo). The LLM is
OpenRouter (`LLM_BASE_URL=https://openrouter.ai/api`: the app adds `/v1` itself) with the booking app's key.

## Substrait deployment

**Linked app:** `jev-triage` — https://jev-triage.dev.sctp-dsai-2.apps.pluto.substrait.build

This project deploys to the **Substrait platform** (linked via the gitignored
`.substrait/config.json`). Deploy with **`/substrait:deploy`** (packages source-only,
uploads, `--watch` follows the build to the live preview); re-link with
`/substrait:link`. When the DEPLOYED app misbehaves (500s, blank page, a change that
didn't take), read its runtime logs with **`/substrait:logs`** — `--watch` stops at the
green deploy and cannot see runtime faults. The `substrait-app` skill has the full
contract; the essentials:

**Hard requirements (platform-enforced):**
- Backend in any language. Its Dockerfile — `cicd/Dockerfile.backend` (repo-root build
  context), `cicd/Dockerfile`, or `backend/Dockerfile` (backend/ context) — must
  `EXPOSE 8000`, serve `GET /health` (200) and the API under **`/api`**.
- Frontend optional, any framework: built site served on **port 80** via
  `cicd/Dockerfile.frontend` (or `frontend/Dockerfile`). One ingress host routes
  `/api` → backend, everything else → frontend (no `frontend/` → everything → backend,
  so serve `/` yourself). The frontend calls the API via **relative `/api` paths** —
  never an absolute URL, never `VITE_API_URL`.
- Database is **explicit**: declare `database:` in `substrait.yaml` and the platform
  provisions it and injects `DATABASE_URL`; no declaration → no database, no
  `DATABASE_URL` (`JWT_SECRET` is always injected). Engines: `oceanbase` (default —
  shared HA cluster, MySQL wire, backed up, portal Database tab) or `postgres` /
  `mysql` (the app's own single-node pod + disk: real engine, but no HA, no backups,
  no Database-tab tooling). The engine can't change after the first deploy. **All DDL
  lives in Flyway files** `backend/resources/db/migration/V*.sql` in that engine's
  dialect — the app never `CREATE TABLE`s, and migrations without a `database:`
  declaration fail validation.
- Backing services (redis / kafka / qdrant / object-storage): declare them in a
  **`substrait.yaml`** at the repo root (`services: {redis: {}, kafka: {persistent: true},
  qdrant: {}, object-storage: {}}`) — the platform provisions them and injects
  `REDIS_URL` / `KAFKA_BROKERS` / `QDRANT_URL` / `OBJECT_STORAGE_BUCKET` only for what's
  declared. The three pod services are ephemeral unless `persistent: true`;
  `object-storage` is a private file bucket per app PER ENVIRONMENT — durable, no options,
  no credential to configure, and removing the declaration never deletes the files. Read
  `OBJECT_STORAGE_BUCKET` rather than hard-coding a name; a new environment's bucket
  starts empty.
- Custom env vars/secrets: declare in `backend/.env.example` (`NAME=value`, trailing
  `# secret` marks a secret) — the portal pre-creates them for the owner to fill in.
  Build-time frontend vars go in a committed `frontend/.env.production` (public,
  non-secret values only).
- Never create `k8s/` (platform-owned, discarded). Uploads are source-only, ≤ 16 MB
  (no `node_modules/`, `.venv/`, `dist/`, build output).

**Platform capabilities to build on:**
- **User identity (Google SSO):** when the app owner enables SSO (portal Access tab),
  every gated backend request carries unspoofable `X-Forwarded-Email` /
  `X-Forwarded-User` headers — identity with no OAuth flow in the app. Absent in local
  dev, on declared public paths, and when SSO is off (then they're client-spoofable —
  never treat as access control). The browser can't see them: expose e.g. `/api/me`.
  SSO-exempt paths (MCP servers, webhooks) are declared on the Access tab and must be
  authenticated by the app itself (e.g. Bearer token from an env secret).
- **API endpoint inventory:** the portal's API tab lists the backend's endpoints,
  auto-harvested from the app's OpenAPI spec after each deploy (FastAPI serves
  `/openapi.json` by default). Spec-less stacks: `/substrait:deploy` generates
  `.substrait/endpoints.json` instead.

**Local dev:** use a MySQL-wire DB so drivers/migrations run unchanged — never SQLite.
Scaffolded projects: `docker compose up -d db && docker compose run --rm migrate`, then
the backend on `:8000` (reading `DATABASE_URL`) and `npm run dev` in `frontend/`.
<!-- END substrait-app contract -->
