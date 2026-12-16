# PROJECT_STATUS.md — ModelOps Sentinel

**Last Inspected:** 2026-12-16  
**Repository Branch:** `main` (HEAD: `1ed040d`, plus Stage 10 local changes)  
**Current Stage:** **Stage 11 — Automated Health Gates & Rollback** (Not Started)  
**Completed Stages:** **Stages 1–10** *(verified in Zero-Docker SQLite + MemoryQueueBackend test mode; live PostgreSQL runtime remains **UNVERIFIED** on this host because Windows Application Control blocks `asyncpg` `.pyd` binaries)*

---

## 1. Stage-by-Stage Implementation Status

| Stage | Name | Implementation Status | Verification Status (2026-12-16) | Key Evidence in Repository |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Project Foundation & Core Infrastructure | **Implemented** | **Verified (SQLite/Mock)** *(PG runtime UNVERIFIED)* | `app/main.py`, `app/core/config.py`, `app/core/logging.py`, `app/core/errors.py`, `app/core/middleware.py`, `app/api/v1/endpoints/health.py`, `docs/03_phase_01_foundation.md` |
| **2** | PostgreSQL Persistence & Database Foundation | **Implemented** | **Verified (SQLite + PG DDL)** *(PG runtime UNVERIFIED)* | `app/db/base.py`, `app/db/session.py`, `app/models/` (12 tables), `migrations/versions/0001_initial_schema.py`, `docs/04_phase_02_database.md` |
| **3** | Model Registry & Artifact Ingestion Pipeline | **Implemented** | **Verified (SQLite)** | `app/storage/artifact_store.py`, `app/services/registry.py`, `app/schemas/model.py`, `app/api/v1/endpoints/models.py`, `docs/05_phase_03_model_registry.md` |
| **4** | Synchronous Inference & Caching Engine | **Implemented** | **Verified (SQLite/Memory)** | `app/services/inference.py`, `app/core/redis.py`, `app/schemas/inference.py`, `scripts/train_baseline_model.py`, `docs/06_phase_04_inference.md` |
| **5** | Authentication, RBAC, Audit Logging & Rate Limiting | **Implemented** | **Verified (SQLite/Memory)** | `app/core/auth.py`, `app/core/security.py`, `app/core/rate_limit.py`, `app/services/auth.py`, `app/services/audit.py`, `app/api/v1/endpoints/auth.py`, `docs/07_phase_05_auth.md` |
| **6** | Asynchronous ML Inference & `arq` Worker | **Implemented** | **Verified (MemoryQueueBackend)** | `app/services/queue.py`, `app/worker/settings.py`, `app/worker/tasks.py`, `app/api/v1/endpoints/jobs.py`, `app/schemas/job.py`, `docs/08_phase_06_worker.md` |
| **7** | Prometheus Telemetry & Grafana Observability | **Implemented** | **Verified (`/metrics` unit tests)** *(Docker/Grafana UNVERIFIED)* | `app/core/metrics.py`, `deploy/prometheus/prometheus.yml`, `deploy/grafana/`, `docker-compose.yml`, `docs/09_phase_07_observability.md` |
| **8** | Statistical Data Drift Monitoring | **Implemented** | **Verified (SQLite/Memory)** | `app/services/drift.py`, `app/schemas/drift.py`, `app/models/monitoring.py`, `scripts/simulate_drift.py`, `docs/10_phase_08_drift.md` |
| **9** | Delayed Ground-Truth Evaluation | **Implemented** | **Verified (SQLite/Memory + PG DDL)** | `app/services/ground_truth.py`, `app/schemas/ground_truth.py`, `app/models/metrics.py`, `migrations/versions/0002_add_ground_truth_perf_metrics.py`, `docs/11_phase_09_ground_truth.md` |
| **10** | Model Deployment Management (`full`, `canary`, `shadow`) | **Implemented** | **Verified (SQLite/Memory + PG DDL)** *(PG runtime UNVERIFIED)* | `app/models/deployment.py`, `app/schemas/deployment.py`, `app/services/deployment.py`, `app/services/inference.py`, `app/worker/tasks.py`, `migrations/versions/0003_add_deployment_idempotency_and_active_constraint.py`, `tests/test_deployment.py`, `docs/12_phase_10_deployment.md` |
| **11** | Automated Health Gates & Rollback | **Pending (Next Stage)** | Not Implemented | Planned automated rollback/health checks on top of Stage 10 deployments |

---

## 2. Existing Implemented Features (Verified in Source Code)

1. **Core FastAPI Infrastructure (`app/main.py`, `app/core/`)**:
   - Application factory with SQLite auto-initialization lifespan hook when `sqlite` is configured.
   - `RequestContextMiddleware` injecting `X-Request-ID`, `X-Response-Time-Ms`, and recording HTTP Prometheus metrics.
   - Structured `JSONFormatter` and `TextFormatter` bound to `request_id_ctx`.
   - Global exception handlers for `AppException`, `NotFoundError`, `ServiceUnavailableError`, `RequestValidationError`, and unhandled `500` errors.
   - Diagnostics: `GET /api/v1/health`, `GET /api/v1/ready` (async PostgreSQL + Redis checks), `GET /api/v1/test-error`.
2. **Relational Persistence (`app/db/`, `app/models/`, `migrations/`)**:
   - 12 SQLAlchemy 2.0 ORM tables: `users`, `models`, `model_versions`, `offline_metrics`, `reference_stats`, `deployments`, `inference_requests`, `ground_truth`, `online_metrics`, `perf_metrics`, `drift_events`, `audit_logs`.
   - Dialect-portable `GUID` and `JSONBCompat` custom types.
   - Reversible Alembic migrations: `0001_initial_schema.py` and `0002_add_ground_truth_perf_metrics.py`.
3. **Model Registry (`app/services/registry.py`, `app/storage/artifact_store.py`)**:
   - Logical model CRUD: `POST /api/v1/models`, `GET /api/v1/models`, `GET /api/v1/models/{model_id}`.
   - Version ingestion pipeline (`POST /api/v1/models/{model_id}/versions`): uniqueness check, extension validation (`.joblib`, `.pkl`, `.pickle`, `.onnx`), 50 MB size cap, SHA-256 digest calculation, local disk persistence, deserialization load test (`joblib.load` + callable `.predict()` check; magic-byte check for `.onnx`), and state transitions (`REGISTERED -> VALIDATING -> STAGING` or `FAILED`).
4. **Synchronous & Asynchronous Inference (`app/services/inference.py`, `app/worker/tasks.py`, `app/services/queue.py`)**:
   - `POST /api/v1/models/{model_id}/predict`: in-process model cache, SHA-256 deterministic feature cache-aside in Redis (300s TTL) with 30s circuit breaker and memory fallback, feature validation against `input_schema`, confidence extraction via `predict_proba`, `InferenceRequest` persistence, and Redis `telemetry:buffer` push.
   - `POST /api/v1/models/{id}/predict/async` (`202 Accepted`) + `GET /api/v1/jobs/{job_id}` polling via `QueueService` (`arq` Redis pool with `MemoryQueueBackend` fallback, `max_tries=3`, `job_timeout=60s`).
5. **Authentication, RBAC, Rate Limiting & Audit (`app/core/auth.py`, `app/core/security.py`, `app/core/rate_limit.py`, `app/services/audit.py`)**:
   - `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `GET /api/v1/auth/me`.
   - `bcrypt` password hashing (cost factor 12) and `HS256` JWT issuance/validation.
   - Role hierarchy (`admin`, `engineer`, `operator`, `viewer`) enforced via `require_roles(...)`.
   - Redis-backed sliding-window `RateLimiter` (10 req/60s on auth endpoints) with 10s circuit breaker and in-memory fallback.
   - `AuditService.log_action` persisting user, model, and version actions into `audit_logs`.
6. **Observability (`app/core/metrics.py`, `deploy/`)**:
   - `GET /metrics` exposing 7 Prometheus collectors (`modelops_http_requests_total`, `modelops_http_errors_total`, `modelops_http_request_duration_seconds`, `modelops_inference_duration_seconds`, `modelops_model_inferences_total`, `modelops_async_jobs_total`, `modelops_inference_cache_requests_total`).
   - Dynamic ID/UUID endpoint normalization via `normalize_endpoint()`.
   - Docker Compose definitions for `postgres`, `redis`, `api`, `prometheus`, and pre-provisioned `grafana` dashboard.
7. **Statistical Drift Monitoring (`app/services/drift.py`)**:
   - `DriftService.save_reference_stats` profiling decile bin edges, moments, and 500-sample reservoirs into `reference_stats`.
   - `calculate_psi` (adaptive bin count for $N < 80$ + Laplace pseudo-count smoothing) and `calculate_ks_test` (`scipy.stats.ks_2samp`).
   - `GET /api/v1/models/{id}/drift`, `POST /api/v1/models/{id}/drift/evaluate`, and `evaluate_drift_task` persisting per-feature `drift_events`.
8. **Stage 9 — Delayed Ground-Truth Evaluation (`app/services/ground_truth.py`, `app/schemas/ground_truth.py`, `app/worker/tasks.py`)**:
   - `POST /api/v1/models/{id}/feedback` matching delayed outcome labels to `InferenceRequest` by `request_id`, enforcing cross-model isolation (`404`) and duplicate prevention (`409 DUPLICATE_FEEDBACK`), storing `GroundTruth` records and computing `feedback_delay_seconds`.
   - `GroundTruthService.evaluate_delayed_performance` and `evaluate_ground_truth_task` joining `inference_requests` + `ground_truth` to compute `accuracy`, `precision`, `recall`, `f1_score`, and structured `confusion_matrix` (`tp`/`tn`/`fp`/`fn` for binary; `weighted` for multiclass), persisting to `perf_metrics`.
   - `POST /api/v1/models/{id}/performance/evaluate` (sync and `async_mode=true` worker queue) and `GET /api/v1/models/{id}/performance` (reporting `label_coverage_ratio`).
   - Strict separation between `offline_metrics`, online metrics, and delayed ground-truth `perf_metrics`.
9. **Stage 10 — Model Deployment Management (`app/services/deployment.py`, `app/schemas/deployment.py`, `app/models/deployment.py`, `app/services/inference.py`, `app/worker/tasks.py`)**:
   - `POST /api/v1/models/{id}/deploy` (`ENGINEER`/`ADMIN`) supporting `full` (`DIRECT`), `canary` (`CANARY`), and `shadow` (`SHADOW`) strategies with strict traffic split validation, `Idempotency-Key` replay/conflict detection (`409`), atomic prior-deployment deactivation, `AuditLog` tracking (`DEPLOYMENT_CREATED`), and `ModelVersion` readiness validation (`STAGING`/`ACTIVE` only).
   - `GET /api/v1/models/{id}/deployments` listing active and historical deployments.
   - Concurrency & DB safeguards via per-`(model, environment)` `asyncio.Lock`, PostgreSQL `SELECT ... FOR UPDATE`, and partial unique indexes `uq_deployments_active_model_env` and `uq_deployments_model_idempotency` (migration `0003`).
   - `InferenceEngine` and `async_predict_task` resolve active deployments **before** version-keyed cache lookup, record `InferenceRequest.deployment_id`, and dispatch isolated shadow inference via `QueueService` (`shadow_predict_task`) with failure containment.

---

## 3. Pending Features

- **Stage 11 — Automated Health Gates & Rollback (Next Stage)**:
  - Automated promotion/rollback endpoints and background health-gate checks monitoring latency, error rates, and drift thresholds.
- **Deferred / Unimplemented Items Found in Codebase Inspection**:
  - **ONNX Inference Execution**: `ModelRegistryService` accepts `.onnx` uploads with a protobuf `\x08` magic-byte check, but `InferenceEngine._get_loaded_model` only loads models via `joblib.load()` and `onnxruntime` is not in `requirements.txt`.
  - **`OnlineMetrics` Population Pipeline**: `online_metrics` table and ORM model exist (`app/models/metrics.py`), and `process_telemetry_task` computes batch summaries in memory, but no service/task currently persists aggregated rows into `online_metrics` or drains Redis `telemetry:buffer`.
  - **`OfflineMetrics` API Ingestion**: `offline_metrics` table and ORM model exist, but no API endpoint or registry hook currently writes `OfflineMetrics` records.
  - **Worker Container in `docker-compose.yml`**: `docker-compose.yml` defines `postgres`, `redis`, `api`, `prometheus`, and `grafana`, but does not yet declare a dedicated `worker` service running `arq app.worker.settings.WorkerSettings`.
  - **CI/CD & Type Checking**: Referenced in `docs/01_tech_stack.md` (`.github/workflows/ci.yml`, `mypy`), but neither `.github/workflows/` nor `mypy` configuration exists in the repository.

---

## 4. Test Status

### Static Code Quality (Verified 2026-12-16)
- `.\.venv\Scripts\python.exe -m ruff check .` -> **PASSED** (`All checks passed!`).

### Automated Test Suite (10 files, 105 test cases collected under SQLite/Memory mode)

| Test File | Test Cases | Verification Status (2026-12-16) |
| :--- | :---: | :--- |
| `tests/test_auth.py` | 12 | **PASSED** (SQLite/Memory) |
| `tests/test_database.py` | 10 | **PASSED** (SQLite/Memory) |
| `tests/test_deployment.py` | 19 | **PASSED** (SQLite/Memory + Migration 0003) |
| `tests/test_drift.py` | 8 | **PASSED** (SQLite/Memory) |
| `tests/test_ground_truth.py` | 11 | **PASSED** (SQLite/Memory) |
| `tests/test_health.py` | 7 | **PASSED** (SQLite/Mock) |
| `tests/test_inference.py` | 10 | **PASSED** (SQLite/Memory) |
| `tests/test_metrics.py` | 6 | **PASSED** (SQLite/Memory) |
| `tests/test_registry.py` | 10 | **PASSED** (SQLite/Memory) |
| `tests/test_worker.py` | 12 | **PASSED** (SQLite/MemoryQueueBackend) |
| **Total** | **105** | **105 passed** (Zero-Docker SQLite/Memory mode) |

- **PostgreSQL / Docker / Live Redis Runtime**: **UNVERIFIED** on this host because Windows Application Control blocks `.venv` `asyncpg/protocol` `.pyd` binaries and Docker/WSL are unavailable.
- **Alembic Offline SQL DDL (`--sql`)**: Verified for `0002 -> 0003` upgrade and `0003 -> 0002` downgrade against `postgresql+asyncpg` dialect.

---

## 5. Known Issues

1. **Host Application Control Blocking `asyncpg` `.pyd`**: Windows Application Control blocks `.venv\lib\site-packages\asyncpg\protocol\protocol.cp310-win_amd64.pyd`. Moving `import asyncpg` inside `check_postgres()` in `app/api/v1/endpoints/health.py` unblocked Zero-Docker SQLite tests, while live PostgreSQL runtime on this host remains blocked until `asyncpg` is allowlisted or executed in Linux/Docker.
2. **Uncommitted Working Tree Formatting Diffs**: `git status` shows pre-existing formatting/whitespace diffs in several earlier files alongside Stage 10 additions.
3. **Alembic Offline SQL Dialect Sensitivity**: Running `alembic upgrade head --sql` with the default `.env` SQLite `DATABASE_URL` fails on `0001_initial_schema.py` because migration `0001` specifies `postgresql.JSONB`; offline SQL generation requires setting `DATABASE_URL` to a `postgresql+asyncpg://...` URL.
4. **ONNX Format Gap**: `ModelRegistryService` validates `.onnx` magic bytes (`\x08`), but `InferenceEngine` does not yet support ONNX Runtime execution (`joblib.load` only).
5. **Starlette Deprecation Warning**: `app/core/errors.py` references `status.HTTP_422_UNPROCESSABLE_ENTITY`, which triggers a Starlette deprecation warning in favor of `HTTP_422_UNPROCESSABLE_CONTENT`.
6. **Legacy Operational Columns on `perf_metrics`**: `0002_add_ground_truth_perf_metrics.py` relaxes Stage 2 operational columns to nullable; Stage 9 queries filter on `sample_count > 0` and `accuracy IS NOT NULL`.
7. **Unwired `online_metrics` Table**: `online_metrics` exists in schema/ORM without an active persistence pipeline.

---

## 6. Current Architecture

```text
+-------------------------------------------------------------------------+
|                    ModelOps Sentinel (Modular Monolith)                 |
|                  Single Codebase & Single Docker Image                  |
+-------------------------------------------------------------------------+
|  API Process (uvicorn app.main:app)                                     |
|  - Auth / RBAC (JWT + bcrypt + RateLimiter + AuditService)              |
|  - Model Registry & Artifact Validation (SHA-256, joblib)               |
|  - Deployment Management (full / canary / shadow, Idempotency-Key)      |
|  - Sync Inference Engine (Deployment routing -> versioned Redis cache)  |
|  - Async Job Enqueue + Job Status Polling                               |
|  - Drift API + Delayed Ground-Truth Feedback & Performance API          |
|  - /metrics (Prometheus), /api/v1/health, /api/v1/ready                 |
+------------------------------------+------------------------------------+
                                     | Redis (Cache, Rate Limit, arq Queue)
                                     v
+-------------------------------------------------------------------------+
|  Worker Process (arq app.worker.settings.WorkerSettings)                |
|  - async_predict_task           (Async inference -> inference_requests) |
|  - shadow_predict_task          (Isolated shadow execution)             |
|  - process_telemetry_task       (Batch telemetry summary)               |
|  - evaluate_drift_task          (PSI / KS-test -> drift_events)         |
|  - evaluate_ground_truth_task   (Accuracy/Prec/Rec/F1/CM -> perf_metrics|
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|  Storage: PostgreSQL 16 (12 tables) / SQLite test fallback + ARTIFACT_DIR|
+-------------------------------------------------------------------------+
```

---

## 7. Next Planned Milestone

**Stage 11 — Automated Health Gates & Rollback**:
- Add explicit rollback and promotion health-gate evaluation on top of Stage 10 `deployments` (`FAILED_HEALTH_CHECK` transitions, automated fallback to primary version on latency/error/drift breaches, and `audit_logs` governance).
