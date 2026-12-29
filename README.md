# llm-worker

Polling service that reads LLM evaluation batches from ClickHouse, invokes the
configured LLM provider (AWS Bedrock, Vertex AI, or Microsoft Foundry) in
parallel, and writes results back.

## How it works

The worker serves every **tenant** its ClickHouse user can reach: each database
holding an `llm_batches` table that the user has grants on. A single-database
install has one tenant. A shared worker has one per database it is granted, so
adding a tenant is a `GRANT`, not a configuration change (see
[Tenants](#tenants)).

The worker runs a continuous loop of passes:

1. **Discover** -- list the tenants from the user's grants.
2. **Poll** -- for each tenant, query its batches in `pending` status in the
   order to work them (see [Batch deadlines](#batch-deadlines)).
3. **Process** -- each tenant gets one turn per pass. A turn closes out the
   tenant's batches more than `DEADLINE_GRACE_SECONDS` past their deadline,
   then takes one page of input
   rows from its most urgent batch that can make progress. A page invokes the
   configured LLM provider in parallel (`ThreadPoolExecutor`, `MAX_WORKERS`).
   A busy tenant gets one page per pass however long its backlog, and a new
   batch or tenant is seen on the next pass.
4. **Write** -- stream results back to the tenant's database in chunks of 50
   rows. A batch is marked `complete` in the turn that writes its last page. A
   batch with throttled rows stays `pending` until a later pass finishes them
   (see [Throttling](#throttling)). Passes that wrote something follow each
   other without a wait.

**Deadline order is per tenant.** Tenants take their turns one at a time, and a
turn ends only when the slowest call in its page returns. So a batch can wait
behind every other busy tenant's turn, even turns for batches due later. One
slow call holds up every tenant: with retries, it can take the per-call bound in
[Shutdown](#shutdown) once per attempt, up to `RETRY_MAX_ATTEMPTS`, plus
backoff. On Bedrock with the defaults that's about 10 minutes. A smaller
`BATCH_PAGE_SIZE` shortens a typical turn while it's larger than `MAX_WORKERS`,
but not a slow call. A single-tenant install isn't affected.

**Run one worker per set of tenants.** The worker doesn't claim batches, so two
workers serving the same tenant would process the same rows twice and write
duplicate results. To deploy, stop the old worker before starting the new one.

Reads are idempotent: rows already in `llm_results` are skipped, so the worker
can safely recover from crashes mid-batch. An auth/permission failure from the
provider triggers a batch-level abort to avoid burning retries on every remaining
row.

When it first serves a tenant, the worker publishes its
`(cloud, provider, capabilities)` to that tenant's `llm_worker_info` table. This
is a **cross-service contract**:

- The monolith reads the cloud to resolve which cloud-native Claude model pool a
  deployment uses (`aws`→bedrock, `gcp`→vertex, `azure`→foundry) when a batch's
  rows carry no explicit model.
- The monolith reads `capabilities` to decide which models it can offer (see
  [Request profiles](#request-profiles)). Every provider lists `output_format`,
  `thinking` and `effort`.

The worker republishes per tenant every 10 minutes, checked at the start of each
turn and after each page. The same schedule rechecks the optional columns
(`capabilities`, `max_wait_seconds`), so a column added by a migration is used
within 10 minutes. On an older chart without the `capabilities` column, it writes the
cloud and provider only, so the capabilities land once the chart's migration adds
the column. The write is best-effort — a failure is logged and never blocks batch
processing.

### Logging

Logs are JSON records. The worker's own fields sit under `mcd` in each record,
so a log facet reads `mcd.database`, not `database`. Every record written for a
tenant carries `database`.

- **`llm_call`** -- one record per backend call, including the worker's own
  retries and fallbacks. The SDK's internal retries (botocore's attempts, the
  Anthropic SDK's retries) happen inside one call, so the record carries the
  last attempt's `request_id`, and its `duration_ms` spans every attempt.
  Fields: `database`, `batch_id`, `row_id`, `model_id`, `resolved_model` (only
  when an inference profile ARN was used), `request_id`, `outcome` (`success` or
  `error`), `error_code` (on error), `sdk_retry_attempts` (on Bedrock, when
  botocore reports it: how many times botocore retried inside the call, 0 when
  the first attempt answered; absent on timeouts and connection errors),
  `temperature_sent` and `duration_ms`.
- **Content-free.** Logs never contain prompts or responses, and carry an
  exception's type, the provider's error code and the ClickHouse code rather than
  its message. Three fields break this rule, each with text that describes the
  worker's setup, never prompt or output text: after a provider's access error,
  `batch_aborted` carries the provider's message whole as `provider_message`,
  naming the principal and resource refused; after a missing model, deployment
  or project, `row_failed` carries it as `provider_message`; and after a failure
  to get the worker's credentials, `row_failed` carries the credential library's
  message as `credential_message`. An internal error's `row_failed` carries the
  exception's stack frames, never its message.
- **`tenant_error`** -- an error in a tenant's turn. Fields: `database`,
  `batch_id`, `error_type`, `clickhouse_code` (when there is one), `transient`,
  `consecutive_failures` and `quarantined`. An error before any batch, such as
  building the tenant's client or fetching its pending batches, logs the
  database, `error_type` and, when there is one, `clickhouse_code`.
- **`tenant_discovery`** -- one per pass, with `path` (`system_tables` or
  `show_databases`) and the number of `tenants` found. With `CH_DATABASE` set,
  `tenants` counts what discovery found before the pin narrows it.
  `tenant_discovery_failed` logs a failed discovery, and the worker keeps the
  previous tenant set. `no_tenants_found` warns once while the worker serves
  no tenant, including when the database `CH_DATABASE` names is missing and
  other tenants are visible. `pinned_database_not_found` also warns once while
  that database is missing (see [Tenants](#tenants)). When a worker serves
  nothing, these warnings and `tenants: 0` in each `tenant_pass_completed` are
  the signals.
- **`tenant_pass_completed`** -- one per pass. Fields: `tenants`, `turns`,
  `batches_completed`, `turns_deferred`, `tenants_errored` and `duration_ms`.
  `tenants_changed` logs a change to the tenant set.
- **`batch_deadline_passed`** -- a batch was closed out (see
  [Batch deadlines](#batch-deadlines)).
- **`worker_crashed`** -- an unexpected error. It logs a traceback of types and
  frames only, then the worker exits non-zero.

### Request profiles

Some models, such as Claude Sonnet 5.5 and Opus 5.5, reject a forced tool call.
For them the monolith sends a different request:

| Column        | Key                 | Meaning                                                                 |
| ------------- | ------------------- | ----------------------------------------------------------------------- |
| `tool_config` | `output_format`     | `{"type": "json_schema", "name", "description", "schema"}`, instead of `tools` and `tool_choice` |
| `params`      | `thinking`          | Thinking type, such as `adaptive`                                       |
| `params`      | `effort`            | Optional effort level                                                   |

The worker maps them to each backend:

- **Vertex, Foundry:** `output_config.format` (schema only), `thinking`, and
  `output_config.effort`.
- **Bedrock:** Converse `outputConfig.textFormat`, with the schema as a JSON
  string. Thinking and effort go in `additionalModelRequestFields`.

A request with `thinking` or `output_format` never sends a temperature. A row
that combines `output_format` with `tools`, or `thinking` with a forced tool
choice, fails with a message. The JSON reply is stored as
`tool_uses[0]`, where a forced tool call's input goes. A refusal, a token-cap stop
or a reply that isn't a JSON object still completes the row, without `tool_uses`.
So does a JSON reply that didn't end with `end_turn` or `stop_sequence`. The
response records `stop_reason`, plus `refusal_category` or `result_error` when
they apply. Only API errors fail a row. On Bedrock, a refusal arrives as
`stopReason: content_filtered`; the worker asks for Claude's `stop_details` to
record it as a refusal with its category.

The Bedrock client waits up to 120 seconds for a reply and makes
`BEDROCK_MAX_ATTEMPTS` attempts per call (1 by default). With one attempt, a
throttle reaches the worker's per-model pause at once (see
[Throttling](#throttling)), and the worker retries other transient errors itself.
With more, botocore retries throttles and transient errors inside the call
first. The worker sets botocore's retry mode and attempts itself, so botocore's
`AWS_MAX_ATTEMPTS` and `AWS_RETRY_MODE` don't apply. Its connection pool holds
`MAX_WORKERS` connections, one per worker thread.

On the `bedrock` provider, a `converse()` call resolves through a
cost-attribution inference profile ARN when `BEDROCK_INFERENCE_PROFILES` maps
its model id to one, falling back to the bare model id otherwise. If Bedrock
rejects that ARN as not found, the call retries once with the bare model id,
and the ARN is skipped for 300 seconds before being tried again.

### Throttling

A throttled call doesn't fail its row. Throttles are Bedrock's
`ThrottlingException` and any other Bedrock 429 or 509 (except
`ModelNotReadyException`, which is retried), and, on Vertex and Foundry, 429
(rate limit) and 529 (overloaded).

By default every provider's client makes one attempt per call, so a throttle
reaches the worker as soon as the provider sends it. An SDK that retried the
throttle itself would hold the worker on that batch through its backoffs, and
batches for other models would wait behind it. The cost is that one throttled
model drains its own backlog more slowly: the pause below leaves part of the
quota unused, where the SDK's short backoffs would spend it. To trade back, raise
`BEDROCK_MAX_ATTEMPTS` on Bedrock or `ANTHROPIC_MAX_ATTEMPTS` on Vertex and
Foundry.

- **The row is deferred.** No result is written, so the batch stays `pending`
  and a later pass fetches the row again. A throttle doesn't use up the row's
  `RETRY_MAX_ATTEMPTS`.
- **The model pauses.** Every worker thread stops calling that model for
  `THROTTLE_PAUSE_MIN_SECONDS`, and each new pause doubles, up to
  `THROTTLE_PAUSE_MAX_SECONDS`. A burst of throttles grows the pause once. A
  success resets the next pause to the minimum. Other models aren't paused.
- **Rows for a paused model are deferred.** A row whose model is paused is
  deferred as `model_paused` without a call, so it doesn't hold a worker thread
  and rows for other models keep running. While every model a batch's last page
  used is paused, the worker skips the batch without fetching its rows again.
- **The turn ends.** After a page with deferred rows, the worker moves on to the
  next batch instead of fetching the same rows again. When a pass writes no
  results (every row was deferred, or there was nothing to do), it waits
  `POLL_INTERVAL` before polling again.
- **Old rows fail.** A throttled row fails with `throttled and older than N
  seconds` once its age plus `THROTTLE_PAUSE_MAX_SECONDS` reaches
  `THROTTLE_MAX_ROW_AGE_SECONDS`. This keeps a batch from staying pending
  indefinitely. A deferred row is tried again on its batch's next turn, one
  pass later, so adding the max pause is a heuristic that
  leaves room for one more pause before the limit, not a bound on when the next
  attempt comes. ClickHouse measures the age from the row's `created_at`, and
  the worker adds the time since it fetched the row. A row is never failed for
  its age while its model is paused: it is deferred until the pause ends, gets
  one call, and fails only if that call is throttled too. The limit must be greater than `THROTTLE_PAUSE_MAX_SECONDS`.
- **Late batches.** Under sustained throttling, a batch can pass its deadline
  with rows still deferred. It is then closed out (see
  [Batch deadlines](#batch-deadlines)).

Other transient errors, such as 5xx responses (including Vertex 503 and 504),
timeouts and connection errors, are retried up to `RETRY_MAX_ATTEMPTS` and then
fail the row. On Vertex and Foundry, 408 and 409 responses and any response
with `x-should-retry: true` are retried too, as the Anthropic SDK would have
retried them; a 408 or 409 with `x-should-retry: false` is not. An
authentication or permission error stops the batch, whatever the header says.

The worker logs `llm_throttle_pause` when a model pauses and `row_deferred` for
each deferred row. A turn that deferred rows logs `batch_deferred` instead of
`batch_completed`, and a turn cut short by shutdown logs `batch_interrupted`.
Rows deferred because their model is paused, and batches skipped because all
their models are paused, log at DEBUG, below the worker's INFO level;
`turns_deferred` in `tenant_pass_completed` counts the turns they affected.
These logs carry error codes, never prompt or response content.

### Row errors

A failed row's `llm_results.error` is readable by the tenant, so it never carries
the worker's infrastructure: account IDs, role or inference-profile ARNs,
endpoints, or cloud project and resource paths. It holds a fixed message for the
kind of failure, the provider's error code and, when there is one, its request id:

| Failure | `error` |
|---|---|
| Access denied (Bedrock `AccessDeniedException`; Vertex and Foundry 401 and 403) | `Provider denied access (AccessDeniedException), request id …` |
| Transient error after `RETRY_MAX_ATTEMPTS` | `Provider unavailable after 5 attempts (ReadTimeoutError)` |
| Invalid request (Bedrock `ValidationException`, botocore's `ParamValidationError`, an Anthropic `invalid_request_error`, Google `INVALID_ARGUMENT`) | `Provider rejected the request (ValidationException), request id …: <message>` |
| Missing model, deployment or project (Bedrock `ResourceNotFoundException`; on Vertex and Foundry a 404, `not_found_error`, or Google `NOT_FOUND` or `FAILED_PRECONDITION`) | `Provider rejected the request (NotFoundError), request id …: the model, deployment or endpoint isn't available to the worker` |
| Any other provider error | `Provider rejected the request (ModelErrorException), request id …` |
| Any other exception | `Internal error (KeyError)` |

Only an invalid request adds the provider's message, with infrastructure details
removed: ARNs (plain, URL-encoded or double-encoded), account IDs, access key IDs,
URLs, cloud hosts, service-account emails, project numbers, resource paths, and
the configured Vertex project or Foundry resource wherever no letter, digit or
hyphen is joined to it. It's then cut to 500 characters. Removal works from known patterns, so no
other provider message is stored: one can name the worker's own setup in a shape
the patterns don't know. Bedrock errors about the worker's own credentials (a
signature mismatch, an expired or unrecognised token, or STS refusing the
worker's identity) are stored without their message, since a signature
mismatch's message quotes the signed request, session token included. On Vertex
the hint adds "or the request is too large for the model", because Vertex answers
a request over its size limit with `FAILED_PRECONDITION`, the status it also uses
for a project that can't use the model.

Error codes are the provider's own: on Vertex and Foundry they're the Anthropic
SDK's class names, such as `PermissionDeniedError`. Errors from Google's own
layer carry no request id. The attempt count is the worker's own
(`RETRY_MAX_ATTEMPTS`); the SDK's retries (`BEDROCK_MAX_ATTEMPTS`,
`ANTHROPIC_MAX_ATTEMPTS`) happen inside each attempt. A failure to get
credentials before any request is sent (no AWS credentials, Workload Identity,
Entra ID) is stored as `Internal error (<type>)`. The worker's own messages, such
as invalid params, an aborted batch, a row too old to defer, or a passed
deadline, are stored as they are.

Every install stores these messages, a single-tenant one included; there's no
setting to store the raw text. To diagnose a failed row, look up its `row_id` in
the worker's logs; for a `Batch aborted` row, look up its `batch_id`, since the
`batch_aborted` record names the row that hit the error:

- **Access denied:** the provider's message, when it sent one, is in
  `provider_message` on the `batch_aborted` record.
- **Invalid request:** the redacted message on the row is the only copy; logs
  carry `error_type` and `error_code`.
- **Missing model, deployment or project:** the provider's message, when it sent
  one, is in `provider_message` on the `row_failed` record.
- **Any other provider error:** no message is kept, except when STS refuses the
  worker's web identity on Bedrock (the row reads `Provider rejected the request
  (AccessDenied)` or another STS code): its message is in `credential_message` on
  the `row_failed` record. Logs carry `error_type` and `error_code`, and the row's
  request id, when there is one, lets the provider trace the call.
- **Provider unavailable:** each attempt's `llm_call` record carries its
  `request_id` and `error_code`; the error's message isn't recorded.
- **Failure to get credentials:** `row_failed` carries the credential library's
  message as `credential_message`, and so does STS refusing the worker's web
  identity on Bedrock.
- **Internal error:** `row_failed` carries `error_type`, and the record's top-level
  `exception` field (not under `mcd`) holds the stack frames. The message isn't
  recorded, except for a failure to get credentials (above), whose message is in
  `credential_message`.

### Batch deadlines

A batch's writer can record `max_wait_seconds` on its `pending` row: how long
the batch's reader waits for its results. The deadline is the row's
`created_at` plus that wait, or plus 850 seconds when the batch has none or the
table has no such column. ClickHouse measures both, never the worker's clock.

- **Order.** Each poll fetches pending batches in three groups, and
  `PENDING_BATCH_LIMIT` keeps the first ones:
  1. batches more than `DEADLINE_GRACE_SECONDS` past their deadline, which are
     closed out without a model call;
  2. batches that can still meet their deadline, earliest deadline first;
  3. batches inside the grace, least overdue first, whose readers may still be
     polling.
- **Close-out.** Once a batch is more than `DEADLINE_GRACE_SECONDS` past its
  deadline, the worker writes the failed result `deadline passed before the row
  was evaluated` for every row without one, and marks the batch `complete`,
  with no model call. The grace leaves room for readers that poll a little past
  the wait they record. Rows that already have a result keep it, and closing
  out again writes nothing. A turn closes out every such batch it fetched
  before it takes a page.

The worker logs `batch_deadline_passed` with the database, batch id, rows
closed, the deadline's source (`recorded` or `default`) and how many seconds
past the deadline the batch is.

### Shutdown

On SIGTERM or SIGINT the worker stops starting new provider calls, waits for
the calls already in flight, writes their results and exits. Rows in the page
that haven't started, and rows waiting out a retry backoff, are deferred as
`stopping`, not failed. They and the batch's remaining pages
stay `pending` for the next worker.

As a rough bound, each in-flight call can take the client timeout (120 seconds
on Bedrock; `LLM_REQUEST_TIMEOUT_SECONDS` on Vertex and Foundry) on each of the
SDK's own attempts, plus a few seconds of backoff between attempts: botocore
makes `BEDROCK_MAX_ATTEMPTS` attempts and the Anthropic SDK
`ANTHROPIC_MAX_ATTEMPTS`, 1 each by default. Size the termination grace period
with that in mind. Once the worker is stopping, it writes the results it
already holds within about a second, then each result as its call returns. So a
kill while slow calls drain loses only those calls. The next worker processes
them again.

## Quick start

```bash
# install
uv sync

# run (needs ClickHouse + the selected provider's credentials —
# see the LLM provider section under Configuration)
uv run llm-worker
```

## Configuration

All settings come from environment variables.

### ClickHouse

| Variable       | Default     | Description               |
| -------------- | ----------- | ------------------------- |
| `CH_HOST`      | `localhost` | ClickHouse host           |
| `CH_PORT`      | `8123`      | ClickHouse HTTP port      |
| `CH_USER`      | `default`   | ClickHouse user           |
| `CH_PASSWORD`  | *(empty)*   | ClickHouse password       |
| `CH_CA_CERT`   | *(empty)*   | CA bundle to verify ClickHouse's certificate |
| `CH_DATABASE`  | *(empty)*   | The one database to serve; see [Tenants](#tenants) |

The worker uses TLS when `CH_CA_CERT` is set or `CH_PORT` is 443 or 8443. It
always verifies the server's certificate: against `CH_CA_CERT` when set, and
against the system trust store otherwise. An empty `CH_CA_CERT` file still
turns TLS on, but the certificate is checked against the system trust store,
and the worker logs `ch_ca_cert_empty`. A path that doesn't exist stops the
worker at startup.

#### Tenants

The worker finds its tenants from the user's grants: every database with an
`llm_batches` table the user can see. It reads `system.tables`, and if that read
is denied, it checks each database `SHOW DATABASES` lists. Discovery runs at the
start of every pass, so a tenant granted or revoked while the worker runs is
picked up on the next pass.

`CH_DATABASE` pins the worker to one database: it serves that database when
discovery finds it, and nothing otherwise. A pinned database never widens what
the worker serves. Leave it unset to serve every database the user's grants
reach.

- **Isolation.** An error in a tenant's turn is logged as `tenant_error`. An
  error taking a page ends that tenant's turn. A failed close-out doesn't, so
  the turn moves on to the tenant's next batch. After 3 consecutive failures of
  the same batch, the worker sets it aside. A set-aside batch is skipped until
  it is more than `DEADLINE_GRACE_SECONDS` past its deadline and 5 minutes have
  passed since it was set aside. Then the worker closes it out, and each failed
  close-out restarts the 5 minutes. Transient errors don't count toward the 3:
  connection errors, timeouts, server overload and Keeper errors. A successful
  turn resets the count. The other tenants carry on. An authentication failure
  (ClickHouse code 516) stops the worker.
- **Logs.** Every log record written for a tenant carries its `database`. Each
  pass logs `tenant_pass_completed`, and a change to the tenant set logs
  `tenants_changed`.

#### Upgrading

- **`CH_DATABASE` unset.** Versions before 1.5.0 served the database named
  `default` (the old default of `CH_DATABASE`). From 1.5.0 the worker serves
  every database holding `llm_batches` that its user can see. To keep the old
  behaviour, set `CH_DATABASE=default` before upgrading, or restrict the user's
  grants. With `CH_DATABASE` set, the worker serves the same database as before.
- **`CH_CA_CERT` is now enforced.** Earlier versions didn't check the server's
  certificate against it. Before upgrading, confirm the bundle signs the
  server's certificate, `CH_HOST` is one of the certificate's names, and the
  file exists; otherwise the worker exits at startup.
- **`llm_results.error` holds a fixed message.** Earlier versions stored the
  provider's or exception's full text. A failed row now stores the messages in
  [Row errors](#row-errors): only an invalid request keeps the provider's
  message, redacted; an access or configuration error's detail is in the
  worker's logs; and an unexpected exception shows only its type. Update anything
  that matches on the old text.
- **Batches already past their deadline.** On the first pass after the upgrade,
  pending batches more than `DEADLINE_GRACE_SECONDS` past their deadline are
  closed out as failed, without a model call. On a schema without
  `max_wait_seconds`, every batch's deadline is 850 seconds after it was
  created, so anything pending for more than about 16 minutes is closed out.
  The same happens when a stopped worker starts again.

### LLM provider

The worker talks to one LLM backend per deployment, selected by `LLM_PROVIDER`.
Each cloud ships as its own image variant (built with `--build-arg CLOUD=<aws|gcp|azure>`),
carrying only that backend's SDK.

| Variable             | Default   | Description                                                  |
| -------------------- | --------- | ------------------------------------------------------------ |
| `LLM_PROVIDER`       | `bedrock` | `bedrock` (AWS), `vertex` (GCP), or `foundry` (Azure)        |
| `MAX_WORKERS`        | `20`      | Concurrent provider calls; also the Bedrock connection pool size |
| `RETRY_MAX_ATTEMPTS` | `5`       | Max attempts per call for transient errors; throttles don't count |
| `RETRY_MAX_BACKOFF`  | `30`      | Max backoff in seconds between retries                       |

Provider-specific settings — only the selected provider's vars are read:

**`bedrock`** (aws image) — auth via the pod's AWS credentials (IRSA):

| Variable                     | Default     | Description                                                                   |
| ---------------------------- | ----------- | ------------------------------------------------------------------------------ |
| `AWS_REGION`                  | `us-east-1` | AWS region for Bedrock                                                        |
| `BEDROCK_INFERENCE_PROFILES` | `{}`        | JSON object mapping a model id to its application-inference-profile ARN, for cost attribution. Unmapped models invoke as-is. |
| `BEDROCK_MAX_ATTEMPTS`       | `1`         | Attempts botocore makes per call, the first included. Its retries, throttles included, happen inside the call; see [Throttling](#throttling). |

Map keys go through the same `mc:`/`provider:` prefix stripping as an invoked
model id, so a key can be given either as the bare model id or with the
prefix — `"us.anthropic.claude-sonnet-5"` and `"provider:us.anthropic.claude-sonnet-5"`
both match a row with `model_id: "provider:us.anthropic.claude-sonnet-5"`.

**`vertex`** (gcp image) — Claude on Vertex AI, auth via GKE Workload Identity (ADC, no key):

| Variable                      | Default  | Description                                             |
| ----------------------------- | -------- | -------------------------------------------------------- |
| `ANTHROPIC_VERTEX_PROJECT_ID` | —        | GCP project id                                          |
| `CLOUD_ML_REGION`             | `global` | Vertex region                                           |
| `LLM_REQUEST_TIMEOUT_SECONDS` | `120`    | Per-request timeout (seconds) for the Anthropic client  |
| `ANTHROPIC_MAX_ATTEMPTS`      | `1`      | Attempts the Anthropic client makes per call, the first included; see [Throttling](#throttling) |

Model selection is per-request via each input row's `model_id`, not env-configured.

**`foundry`** (azure image) — Claude on Microsoft Foundry, auth via Entra ID (`DefaultAzureCredential`, no static secret):

| Variable                      | Default | Description                                             |
| ----------------------------- | ------- | -------------------------------------------------------- |
| `ANTHROPIC_FOUNDRY_RESOURCE`  | —       | Microsoft Foundry resource name                         |
| `LLM_REQUEST_TIMEOUT_SECONDS` | `120`   | Per-request timeout (seconds) for the Anthropic client  |
| `ANTHROPIC_MAX_ATTEMPTS`      | `1`     | Attempts the Anthropic client makes per call, the first included; see [Throttling](#throttling) |

### Service

| Variable              | Default | Description                                    |
| --------------------- | ------- | ---------------------------------------------- |
| `POLL_INTERVAL`       | `10`    | Seconds between polling cycles when a pass wrote nothing |
| `PENDING_BATCH_LIMIT` | `100`   | Max pending batches to fetch per poll, in the order in [Batch deadlines](#batch-deadlines) |
| `BATCH_PAGE_SIZE`     | `100`   | Input rows fetched per page within a batch     |
| `THROTTLE_PAUSE_MIN_SECONDS` | `1` | First pause for a throttled model, in seconds |
| `THROTTLE_PAUSE_MAX_SECONDS` | `60` | Longest pause for a throttled model, in seconds |
| `DEADLINE_GRACE_SECONDS` | `120` | How long past its deadline a batch is closed out; see [Batch deadlines](#batch-deadlines) |
| `THROTTLE_MAX_ROW_AGE_SECONDS` | `600` | A throttled row fails instead of being deferred once its age (seconds since insert) plus `THROTTLE_PAUSE_MAX_SECONDS` reaches this (540s of age with the defaults). Must be greater than `THROTTLE_PAUSE_MAX_SECONDS`; see [Throttling](#throttling) |

## Testing

```bash
# every provider's dependencies, which the tests import
uv sync --all-extras

# unit tests (no external deps)
uv run pytest

# integration tests (requires ClickHouse)
docker compose up -d
uv run pytest -m clickhouse
```

The integration tests build their tables from the chart's schema, copied into
`tests/chart_schema/`, and run each test on that schema and on one with
`llm_batches.max_wait_seconds`. They need a server configured like
`tests/clickhouse/config.xml`, which `docker compose` mounts: a one-node cluster
behind the `{cluster}` macro and the access controls a real install uses.
`tests/test_restricted_user.py` runs the worker as a user holding only the
chart's worker grants. CI runs them on ClickHouse 26.4.3 and 26.8.15.10.

## Verification

```bash
uv run ruff check src/ tests/
uv run pyright src/
```

## Docker

Each image variant bundles one cloud's LLM SDK; select it with `--build-arg CLOUD`:

```bash
docker build --build-arg CLOUD=aws -t llm-worker:aws .
docker run -e CH_HOST=clickhouse -e LLM_PROVIDER=bedrock -e AWS_REGION=us-east-1 llm-worker:aws
```

## Licensing

Each image bundles per-cloud third-party attribution under `licensing/<cloud>/`
(`NOTICE` + verbatim `LICENSES/`), generated from the built image. After changing
dependencies you must regenerate and commit those artifacts — CI enforces it via
`gen_licenses.py --check`. See [`licensing/README.md`](licensing/README.md) for the
regeneration workflow.

## Project structure

```
src/llm_worker/
  config.py       -- environment-based configuration + provider selection
  main.py         -- polling loop, tenant rotation, batch orchestration, graceful shutdown
  tenants.py      -- tenant discovery from the user's grants, per-tenant clients
  executor.py     -- provider-agnostic thread pool, retry, throttle deferral, and result mapping
  errors.py       -- error classification (fatal/transient), content-free error fields for logs, and redaction of provider messages stored on rows
  call_context.py -- the tenant, batch and row each model call is for
  throttle.py     -- per-model pause shared by worker threads when a backend throttles
  contract.py     -- MC eval contract v1 types + input normalization
  providers/      -- pluggable LLM backends (bedrock, vertex, foundry)
  clickhouse.py   -- ClickHouse reads/writes for inputs, results, and batch status
```
