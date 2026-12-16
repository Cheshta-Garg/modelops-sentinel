# Stage 10: Model Deployment Management (Full, Canary & Shadow)

## 1. Objective

Implement safe, auditable **Model Deployment Management** for **ModelOps Sentinel**, enabling engineers and admins to deploy validated model versions into live environments using `full`, `canary`, and `shadow` rollout strategies while keeping **deployment routing state** strictly decoupled from **model-version readiness state**.

---

## 2. Architecture & Design Rationale

### Core Architectural Principles Preserved
1. **Two-Process Modular Monolith**:
   - **API Process (`uvicorn app.main:app`)**: Handles `POST /api/v1/models/{id}/deploy`, `GET /api/v1/models/{id}/deployments`, deployment validation, idempotency checks, traffic routing version selection, and primary inference responses.
   - **Worker Process (`arq app.worker.settings.WorkerSettings`)**: Executes asynchronous predictions (`async_predict_task`) and isolated shadow predictions (`shadow_predict_task`) over Redis/`arq` (with `MemoryQueueBackend` fallback for Zero-Docker tests).
2. **Separation of Deployment State vs. Model-Version State**:
   - `ModelVersion.status` (`ModelStatus`: `REGISTERED`, `VALIDATING`, `STAGING`, `ACTIVE`, `RETIRED`, `FAILED`) governs **artifact readiness**. Only validated versions (`STAGING` or `ACTIVE`) are eligible for deployment.
   - `Deployment.status` (`DeploymentStatus`: `ACTIVE`, `INACTIVE`, `FAILED_HEALTH_CHECK`) governs **live routing configuration**. Creating a new deployment activates the new `Deployment` row and demotes the prior `ACTIVE` `Deployment` for `(model_id, environment)` to `INACTIVE`, without mutating `ModelVersion.status`.
3. **Version Selection Before Cache Lookup**:
   - In `InferenceEngine.predict()`, active deployment routing resolves `target_version` **before** constructing the Redis/in-memory cache key `cache:inf:{model_id}:{version_tag}:{feature_hash}`. Canary traffic switching between `v1.0.0` and `v2.0.0` with identical features never suffers cross-version cache poisoning.
4. **Shadow Inference via `arq` / Redis Queue**:
   - Rather than spawning untracked `asyncio.create_task()` background tasks in the API process (which are lost if the API restarts), shadow requests are enqueued via `QueueService.enqueue("shadow_predict_task", ...)` onto the existing `arq`/Redis worker infrastructure.
   - Shadow inference failures (enqueue outage, missing/corrupt shadow artifact, feature mismatch) are caught and logged in isolation so primary responses are never delayed or broken.
   - Shadow `InferenceRequest` logs use `request_id="shadow:<primary_request_id>"` so Stage 9 delayed ground-truth feedback (`POST /api/v1/models/{id}/feedback` by `<primary_request_id>`) always joins against the primary prediction returned to the caller.

```
                         POST /api/v1/models/{id}/predict
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼ (explicit version_tag?)               ▼ (no version_tag)
            Use pinned version                 Query ACTIVE Deployment for (model, env)
                    │                                       │
                    │               ┌───────────────────────┼───────────────────────┐
                    │               ▼ DIRECT (full)         ▼ CANARY                ▼ SHADOW
                    │       primary (100%)          weighted split          primary (100%)
                    │                               (traffic_split %)       + enqueue shadow_predict_task
                    └───────────────┬───────────────────────┴───────────────────────┘
                                    ▼
                 Cache Lookup keyed by (model_id, selected_version_tag, feature_hash)
                                    │
                                    ▼
                 Primary Inference -> Log InferenceRequest(deployment_id) -> 200 OK
```

---

## 3. Core Concepts Explained

### 1. Canary Deployment (`strategy="canary"` -> `DeploymentStrategy.CANARY`)
Releases a candidate version (`canary_version_id`) alongside the stable production version (`primary_version_id`) using weighted routing (`traffic_split` % to primary, `100 - traffic_split` % to canary, e.g., 90% `v1` / 10% `v2`). Limits blast radius while collecting per-version telemetry, drift, and ground-truth logs (`InferenceRequest.deployment_id` + `model_version_id`).

### 2. Shadow Deployment (`strategy="shadow"` -> `DeploymentStrategy.SHADOW`)
`primary_version_id` serves 100% of live responses (`traffic_split=100.0`), while incoming inputs are copied asynchronously via `shadow_predict_task` to the candidate version (`canary_version_id`). Shadow predictions never replace primary responses and shadow errors never break primary inference.

### 3. Traffic Splitting
`Deployment.traffic_split` stores the percentage of traffic routed to `primary_version_id` (`0.0 < traffic_split < 100.0` for `CANARY`; `100.0` for `DIRECT` and `SHADOW`). `DeployRequest` validates that provided percentages are finite, within `[0, 100]`, sum to `100.0`, and do not conflict across `primary_traffic_percentage`, `canary_traffic_percentage`, and `traffic_split`.

### 4. Idempotency (`Idempotency-Key`)
`POST /api/v1/models/{id}/deploy` accepts an optional `Idempotency-Key` header. `DeploymentService` computes a deterministic SHA-256 `request_hash` over `(model_id, environment, strategy, primary_version_id, canary_version_id, traffic_split)`.
- Replaying the same `Idempotency-Key` with an identical `request_hash` returns `200 OK` (`idempotent_replay=true`) with the existing `Deployment` without mutating traffic.
- Reusing the same `Idempotency-Key` with different parameters returns `409 Conflict` (`IDEMPOTENCY_KEY_CONFLICT`).

### 5. Deployment State Machine
- **Deployable Version Gate**: Only `ModelStatus.STAGING` or `ModelStatus.ACTIVE` versions can be deployed (`REGISTERED`, `VALIDATING`, `FAILED`, `RETIRED` are rejected with `400 UNDEPLOYABLE_VERSION_STATUS`).
- **Deployment Lifecycle**: New deployments enter `DeploymentStatus.ACTIVE`; any previous `ACTIVE` deployment for the same `(model_id, environment)` atomically transitions to `DeploymentStatus.INACTIVE` within the same transaction.

### 6. Concurrent Deployment Requests
Protected by a three-layer defense:
1. **PostgreSQL Row Lock**: `SELECT ... FOR UPDATE` on the parent `Model` and active `Deployment` rows serializes concurrent deployments across API workers.
2. **In-Process Async Lock**: Per-`(model_id, environment)` `asyncio.Lock` serializes concurrent coroutines in single-process / SQLite Zero-Docker mode.
3. **Database Partial Unique Index**: `uq_deployments_active_model_env` on `(model_id, environment) WHERE status = 'ACTIVE'` physically prevents duplicate active deployments at the storage engine level.

---

## 4. Implementation & Files Created / Modified

| File | Change Type | Purpose |
| :--- | :---: | :--- |
| `app/models/deployment.py` | Modified | Added `idempotency_key`, `request_hash`, and partial unique indexes `uq_deployments_active_model_env` and `uq_deployments_model_idempotency`. |
| `migrations/versions/0003_add_deployment_idempotency_and_active_constraint.py` | Created | Reversible Alembic migration adding idempotency columns, deduplicating any legacy duplicate `ACTIVE` rows, and creating both partial unique indexes. |
| `app/schemas/deployment.py` | Created | `DeployRequest`, `DeploymentResponse`, and `DeploymentListResponse` with `PydanticCustomError` validation. |
| `app/services/deployment.py` | Created | `DeploymentService` handling strategy validation, idempotency, concurrency locking, audit logging, and routing version selection (`RoutingDecision`). |
| `app/services/__init__.py` | Modified | Re-exported `DeploymentService` and `deployment_service`. |
| `app/worker/tasks.py` | Modified | Added `shadow_predict_task` (isolated shadow execution) and deployment-aware routing in `async_predict_task`. |
| `app/worker/settings.py` | Modified | Registered `shadow_predict_task` in `WorkerSettings.functions`. |
| `app/services/inference.py` | Modified | Integrated active deployment version selection **before** cache lookup, `deployment_id` telemetry recording, and fail-safe `_dispatch_shadow_inference`. |
| `app/api/v1/endpoints/models.py` | Modified | Added `POST /api/v1/models/{id}/deploy` and `GET /api/v1/models/{id}/deployments`. |
| `tests/test_deployment.py` | Created | 19 automated Stage 10 tests covering all strategies, routing, caching, idempotency, concurrency, RBAC, shadow failure isolation, partial unique index, and migration `0003`. |
| `docs/12_phase_10_deployment.md` | Created | This Stage 10 documentation. |
| `docs/PROJECT_STATUS.md` | Updated | Recorded Stage 10 completion and updated current milestone to Stage 11. |

*(Note: `app/api/v1/endpoints/health.py` was also updated with a lazy `import asyncpg` inside `check_postgres()` prior to Stage 10, as approved, to resolve the host Windows Application Control block on `asyncpg/protocol` during SQLite-mode test execution.)*

---

## 5. API Changes

### 1. `POST /api/v1/models/{id}/deploy`
- **Auth**: `ENGINEER` or `ADMIN` (`403` for `VIEWER`).
- **Headers**: Optional `Idempotency-Key: <string>`.
- **Status Codes**: `201 Created` (new deployment), `200 OK` (idempotent replay), `400` (`UNDEPLOYABLE_VERSION_STATUS`, `MISSING_PRIMARY_VERSION`, `INVALID_IDEMPOTENCY_KEY`), `404` (model or version not found), `409` (`IDEMPOTENCY_KEY_CONFLICT`, `DEPLOYMENT_CONFLICT`), `422` (invalid traffic percentage or conflicting parameters).

**Canary Example Request**:
```json
{
  "strategy": "canary",
  "environment": "production",
  "primary_version_tag": "v1.0.0",
  "canary_version_tag": "v2.0.0",
  "primary_traffic_percentage": 90.0,
  "canary_traffic_percentage": 10.0
}
```

**Example Response (`201 Created`)**:
```json
{
  "id": "d2f1a8e0-1234-4abc-9def-0123456789ab",
  "model_id": "33210f41-e8dd-4323-899a-e1a054164862",
  "environment": "production",
  "status": "ACTIVE",
  "strategy": "CANARY",
  "requested_strategy": "canary",
  "primary_version_id": "11111111-1111-1111-1111-111111111111",
  "primary_version_tag": "v1.0.0",
  "canary_version_id": "22222222-2222-2222-2222-222222222222",
  "canary_version_tag": "v2.0.0",
  "shadow_version_id": null,
  "shadow_version_tag": null,
  "traffic_split": 90.0,
  "primary_traffic_percentage": 90.0,
  "canary_traffic_percentage": 10.0,
  "idempotency_key": null,
  "idempotent_replay": false,
  "previous_deployment_id": null,
  "created_at": "2026-12-16T08:00:00Z",
  "updated_at": "2026-12-16T08:00:00Z"
}
```

### 2. `GET /api/v1/models/{id}/deployments`
- **Auth**: `VIEWER`, `OPERATOR`, `ENGINEER`, or `ADMIN`.
- **Query Params**: `environment` (optional), `limit` (1–200, default 50).
- **Response (`200 OK`)**: Returns `model_id`, `model_name`, `active_deployment`, and `history`.

---

## 6. Database Changes (Migration `0003`)

Migration [`0003_add_deployment_idempotency_and_active_constraint.py`](../migrations/versions/0003_add_deployment_idempotency_and_active_constraint.py) extends `deployments`:
- Added `idempotency_key VARCHAR(128)` (nullable).
- Added `request_hash VARCHAR(64)` (nullable).
- Pre-index defensive deduplication SQL demotes any older duplicate `ACTIVE` rows per `(model_id, environment)` to `INACTIVE`.
- Added `uq_deployments_model_idempotency` on `(model_id, idempotency_key) WHERE idempotency_key IS NOT NULL`.
- Added `uq_deployments_active_model_env` on `(model_id, environment) WHERE status = 'ACTIVE'`.

**Pre-migration Check**: Inspected local `modelops.db` prior to migration; `deployments` contained `0` rows.

---

## 7. Request Flow

1. **Deployment Request**: Client calls `POST /api/v1/models/{id}/deploy` with optional `Idempotency-Key` -> RBAC checks `ENGINEER`/`ADMIN` -> Pydantic validates strategy & traffic percentages -> `DeploymentService.deploy_model()` acquires lock -> verifies `STAGING`/`ACTIVE` versions -> checks idempotency key/hash -> transitions prior `ACTIVE` deployment to `INACTIVE` -> inserts new `ACTIVE` deployment -> writes `DEPLOYMENT_CREATED` to `audit_logs`.
2. **Inference Request**: Client calls `POST /api/v1/models/{id}/predict` without `version_tag` -> `InferenceEngine` queries active `Deployment` -> `select_version_from_deployment()` picks `primary` or `canary` (and identifies `shadow` if `SHADOW`) -> cache lookup runs on `(model_id, selected_version_tag, feature_hash)` -> primary executes & persists `InferenceRequest(deployment_id=...)` -> if `SHADOW`, enqueues `shadow_predict_task` fail-safely -> returns primary response.

---

## 8. Tests & Verification

Executed in isolated Zero-Docker mode (`sqlite+aiosqlite:///:memory:`, `MemoryQueueBackend`, and `InMemoryRedisStub` in `tests/test_deployment.py`):
- **Stage 10 Suite (`tests/test_deployment.py`)**: 19 tests covering full deployment, canary deployment & 50/50 multi-request routing + cache isolation, shadow worker execution, shadow enqueue & worker failure isolation, invalid version statuses, invalid traffic percentages (8 parametrized cases), `Idempotency-Key` replay & `409` conflict, concurrent deployment serialization, RBAC enforcement, active primary inheritance, DB partial unique index enforcement, and real migration `0003` upgrade/downgrade with duplicate `ACTIVE` deduplication.
- **Full Repository Regression Suite (`pytest -q`)**: Verified after final Stage 10 edits (exact observed count recorded in `docs/PROJECT_STATUS.md`).
- **Linter (`ruff check .`)**: Verified with zero errors.
- **Alembic PostgreSQL DDL (`--sql`)**: Verified `upgrade` (`0002 -> 0003`) and `downgrade` (`0003 -> 0002`) SQL generation against `postgresql+asyncpg` dialect.
- **Live PostgreSQL Runtime**: **UNVERIFIED** on this host because Windows Application Control blocks `.venv` `asyncpg/protocol` `.pyd` binaries and Docker/WSL are unavailable.

---

## 9. Decisions & Tradeoffs

| Decision | Rationale | Tradeoff |
| :--- | :--- | :--- |
| Reuse `deployments.canary_version_id` for both `CANARY` and `SHADOW` candidate versions | Avoids unnecessary schema churn while preserving `ondelete="RESTRICT"` FK protection on both version references. | API response maps `canary_version_id` to `shadow_version_id`/`shadow_version_tag` when `strategy == SHADOW` for caller clarity. |
| Store `idempotency_key` & `request_hash` in PostgreSQL rather than Redis-only | Works deterministically in Zero-Docker mode and survives Redis restarts/evictions. | Requires two nullable columns and a partial unique index on `deployments`. |
| Dispatch shadow inference via `QueueService` (`shadow_predict_task`) | Uses durable `arq`/Redis worker infrastructure in production rather than untracked in-process tasks that die on API restarts. | Requires the worker process to be running to execute shadow logs when Redis is active. |
| Weighted random selection for `CANARY` (without sticky user hashing) | Keeps inference payload stateless without requiring a mandatory user/session routing key. | Per-user stickiness is deferred until a routing key header is introduced. |

---

## 10. Interview Questions

1. **Why must version selection happen before cache lookup in a canary deployment?**
   - If the cache key omitted `version_tag`, a cached response from `v1` would be served to requests routed to `v2`, corrupting canary evaluation and defeating traffic splitting.
2. **How do you prevent race conditions when two engineers deploy to the same model simultaneously?**
   - Combine transaction-level locking (`SELECT ... FOR UPDATE` on PostgreSQL, serialized async lock in-process) with a database partial unique index `WHERE status = 'ACTIVE'` so at most one active deployment can ever exist per `(model_id, environment)`.
3. **Why keep `Deployment.status` separate from `ModelVersion.status`?**
   - `ModelVersion.status` describes artifact validation readiness (immutable artifact lifecycle), while `Deployment.status` describes live routing configuration. Conflating them breaks canary/shadow scenarios where `v1` is stable and `v2` is still `STAGING` under test traffic.
4. **How do you isolate shadow prediction failures from production traffic?**
   - Execute shadow inference out-of-band via a worker queue (`shadow_predict_task`), wrap enqueueing in fail-open exception handling, tag shadow telemetry separately (`shadow:<request_id>`), and catch shadow worker errors so they never retry into primary paths or alter the caller's HTTP response.
