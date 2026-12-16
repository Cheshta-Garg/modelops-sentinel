# AGENTS.md — Engineering & Operational Contract for ModelOps Sentinel

This document defines the architectural boundaries, engineering standards, stage-by-stage development rules, and operational constraints for **ModelOps Sentinel**. Every contributor and AI coding agent working in this repository must follow these rules strictly.

---

## 1. Project Objective & Scope

**ModelOps Sentinel** is a lightweight, engineering-first **ModelOps** platform focused on:
- Model lifecycle management (registration, semantic versioning, artifact validation, state transitions)
- Safe model deployment, promotion, and rollback (central differentiator)
- Production inference (synchronous cached serving and asynchronous queued execution)
- Telemetry and observability (structured logging, correlation IDs, Prometheus metrics, Grafana dashboards)
- Statistical data drift monitoring (PSI and Two-Sample KS-test against baseline `reference_stats`)
- Delayed ground-truth evaluation (closed-loop outcome matching and classification metrics)
- Canary deployment and automated rollback (planned next milestone)

### Explicit Scope Boundary
- **Do NOT turn this into a generic MLOps platform.** ModelOps Sentinel is intentionally **not** a replacement for MLflow, BentoML, Seldon, Kubeflow, or enterprise feature stores.
- **Prioritize understanding, reliability, and production realism over feature count.** Every component must remain clean, auditable, and interview-defensible.

---

## 2. Locked Architecture

ModelOps Sentinel uses a **lightweight modular asynchronous monolith** architecture:
- **Single codebase, single multi-stage Docker image (`Dockerfile`), two runtime processes** (`API` + `Worker`).
- **No unnecessary microservice splitting.** Inter-module boundaries live cleanly in `app/api/`, `app/services/`, `app/models/`, `app/schemas/`, `app/storage/`, and `app/worker/`.

### Core Architectural Separations

1. **Durable Relational State vs. Ephemeral Telemetry**:
   - **PostgreSQL 16** (with `aiosqlite` compatibility for local Zero-Docker tests) stores durable domain entities, model metadata, versions, deployments, inference logs, ground truth, drift events, and immutable audit logs.
   - **Prometheus** scrapes in-memory atomic counters and histograms via `GET /metrics` into its TSDB. Prometheus time-series metrics are **never** stored as relational rows in PostgreSQL/SQLite.
   - **Redis 7** handles ephemeral inference result caching (5-minute TTL), sliding-window rate limiting, telemetry buffering (`telemetry:buffer`), and `arq` task queuing.
2. **Strict Three-Way Metric Separation**:
   - **`offline_metrics`**: Static pre-deployment validation/test-set benchmarks computed once per `ModelVersion`.
   - **Online serving metrics** (Prometheus `/metrics` and `online_metrics`): Immediate inference-time operational telemetry (RPS, latency percentiles, error rate, cache hits) requiring no ground truth.
   - **Delayed ground-truth performance (`perf_metrics` via `ground_truth`)**: Post-outcome predictive quality (`accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix`) computed out-of-band after real-world labels arrive via `request_id`.
   - **Never mix these three metric types.**
3. **Fail-Open Cache & Queue Resilience**:
   - Redis failures in inference caching (`app/services/inference.py`), rate limiting (`app/core/rate_limit.py`), and job queuing (`app/services/queue.py`) must fail open with circuit breakers and in-memory fallbacks so prediction availability is preserved.

---

## 3. Two-Process Monolithic Design

Both processes are built from the same codebase and container image (`Dockerfile`), sharing PostgreSQL, Redis, and artifact storage (`ARTIFACT_DIR`):

| Process | Entrypoint | Responsibilities | Why Isolated |
| :--- | :--- | :--- | :--- |
| **API Process** | `uvicorn app.main:app --host 0.0.0.0 --port 8000` | HTTP routing (`/api/v1`), JWT auth & RBAC, rate limiting, Pydantic validation, synchronous cached inference, feedback ingestion, job enqueuing, `/metrics` exposition, `/health` & `/ready` probes. | Keeps the ASGI event loop non-blocking and responsive for low-latency I/O. |
| **Worker Process** | `arq app.worker.settings.WorkerSettings` | Background task execution (`async_predict_task`, `process_telemetry_task`, `evaluate_drift_task`, `evaluate_ground_truth_task`), retries (`max_tries=3`), timeouts (`job_timeout=60s`). | Isolates CPU-bound NumPy, SciPy, scikit-learn, and `joblib` deserialization from HTTP serving threads. |

For Zero-Docker development and automated tests, `QueueService` provides `MemoryQueueBackend` replicating `arq` semantics in-process.

---

## 4. Technology Stack & Responsibilities

| Layer | Technology | Responsibility in Repository |
| :--- | :--- | :--- |
| **Web / API** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2, `pydantic-settings` | Async REST endpoints, OpenAPI docs, DTO validation, typed environment config (`app/core/config.py`). |
| **Persistence** | PostgreSQL 16, SQLAlchemy 2.0 Async, `asyncpg`, Alembic, `aiosqlite` | 12 normalized tables (`app/models/`), connection pooling (`app/db/session.py`), dialect-portable `GUID` and `JSONBCompat` (`app/db/base.py`), schema migrations (`migrations/`). |
| **Cache & Queue** | Redis 7, `arq` | SHA-256 inference cache-aside, sliding-window rate limiting, telemetry buffer, distributed async job queue (`app/services/queue.py`, `app/worker/`). |
| **Security** | PyJWT (`HS256`), `bcrypt` (cost 12) | Stateless Bearer JWT authentication, constant-time password verification, RBAC (`admin`, `engineer`, `operator`, `viewer`), audit logging (`app/services/audit.py`). |
| **ML & Statistics** | `scikit-learn`, `SciPy`, `NumPy`, `joblib` | Artifact serialization/deserialization, PSI & KS-test drift detection (`app/services/drift.py`), classification metrics & confusion matrices (`app/services/ground_truth.py`). |
| **Observability** | `prometheus-client`, Prometheus, Grafana | Atomic counters/histograms, dynamic route normalization (`normalize_endpoint`), `X-Request-ID` tracing (`app/core/middleware.py`), pre-provisioned Grafana dashboard (`deploy/`). |
| **Quality & Infra** | Pytest, `pytest-asyncio`, `httpx`, Ruff, Docker, Docker Compose | Async unit/integration tests (`tests/`), static linting (`pyproject.toml`), multi-stage container build (`Dockerfile`). |

---

## 5. Central Differentiator: Safe Model Promotion & Rollback

Safe lifecycle governance is the core differentiator of ModelOps Sentinel:
1. **Immutable Version Artifacts**: Every `ModelVersion` has a unique `(model_id, version_tag)`, SHA-256 binary checksum (`artifact_hash_sha256`), and explicit `input_schema` / `output_schema`.
2. **Finite State Machine (`ModelStatus`)**: Versions progress through `REGISTERED -> VALIDATING -> STAGING -> ACTIVE -> RETIRED` (or `FAILED`). Unvalidated or failed artifacts cannot serve inference traffic (`InferenceEngine` permits only `ACTIVE` or `STAGING`).
3. **Referential Protection on Live Deployments**: The `deployments` table enforces `ondelete="RESTRICT"` on `primary_version_id` and `canary_version_id` so live serving versions cannot be deleted out from under production traffic.
4. **Traceable Audit Trail**: All governance and lifecycle mutations record before/after state payloads in `audit_logs` (`AuditService.log_action`).
5. **Canary & Rollback Readiness**: Deployment routing (`DIRECT`, `CANARY`, `SHADOW`), drift gates (`drift_events`), and delayed ground-truth verification (`perf_metrics`) provide the signals required for safe promotion and automated rollback.

---

## 6. Coding & Complexity Guidelines

- **Style & Linting**: Follow `pyproject.toml` (`target-version = "py310"`, `line-length = 100`, Ruff rules `E, W, F, I, B, C4, UP`; `B008` ignored for FastAPI `Depends`).
- **Async Discipline**:
  - Never block the asyncio event loop with synchronous DB drivers or unguarded heavy computations in API handlers.
  - Use `lazy="selectin"` on SQLAlchemy relationships traversed asynchronously to avoid `MissingGreenlet` errors.
  - Keep `AsyncSession` scoped per request or worker task; never share sessions across concurrent coroutines.
- **Database Portability**: Use `GUID` and `JSONBCompat` from `app/db/base.py` in ORM models so PostgreSQL uses native `UUID`/`JSONB` while SQLite tests run seamlessly.
- **Error Handling & Tracing**:
  - Raise domain errors using `AppException` / `NotFoundError` / `ServiceUnavailableError` (`app/core/errors.py`) so clients receive consistent structured JSON with `request_id`.
  - Propagate `X-Request-ID` via `request_id_ctx` (`contextvars`).
- **Numerical & Statistical Safeguards**:
  - Guard against division by zero (`zero_division=0` in scikit-learn metrics; Laplace smoothing and adaptive bin sizing in PSI; minimum sample checks before drift evaluation).
  - Normalize Prometheus endpoint labels via `normalize_endpoint()` to prevent label cardinality explosion.
- **Simplicity & Modularity**:
  - Keep functions single-purpose with shallow nesting and early returns.
  - Do not duplicate logic across sync and async paths; share service helpers cleanly.
  - Preserve existing docstrings and comments unrelated to your task.

---

## 7. Stage-by-Stage Development Rules

1. **Strict Stage Discipline**: Work strictly on the explicitly requested stage only.
2. **No Automatic Progression**: **STOP** at the end of each stage. Never automatically start implementing the next stage without explicit user instruction.
3. **Explain Technical Decisions Before Implementation**: Before writing non-trivial code or changing architecture, explain the design rationale, tradeoffs, schema/API impacts, and failure modes.
4. **Never Overwrite Working Code Without Approval**: Do not refactor, delete, or alter working implementations from completed stages unless explicitly approved or required to fix a verified bug within scope.
5. **Source Code Is Truth**: Never assume an endpoint, model field, or feature works merely because it appears in a planning doc or schema; verify against actual code.

---

## 8. Testing Requirements

- **Frameworks**: `pytest`, `pytest-asyncio` (`asyncio_mode = "auto"` in `pyproject.toml`), and `httpx.AsyncClient` with `ASGITransport`.
- **Isolation**: Tests run against in-memory SQLite (`sqlite+aiosqlite:///:memory:`) and `MemoryQueueBackend` via fixtures in `tests/conftest.py`, leaving zero dirty state.
- **Required Checks Before Completing Any Code Stage**:
  1. Stage-specific unit and integration tests covering happy paths, edge cases, auth/RBAC enforcement, and error codes.
  2. Full regression suite (`python -m pytest -q`) passing without relaxed or skipped assertions.
  3. Linter (`python -m ruff check .`) passing with zero errors.
  4. When DB models change, verify reversible Alembic migrations (`upgrade` and `downgrade --sql` against PostgreSQL dialect).

---

## 9. Documentation Requirements

- Every completed stage must have a corresponding technical guide in `docs/` (following `docs/03_phase_01_foundation.md` through `docs/11_phase_09_ground_truth.md`) covering:
  - Objective and why the stage exists
  - Architectural flow and core concepts
  - DB schema and API contract changes with accurate examples
  - Files created/modified, commands used, and observed test results
- Keep `README.md` and `docs/PROJECT_STATUS.md` strictly synchronized with verified codebase reality. Never document planned features as implemented.

---

## 10. Git & Backup Guidelines

- **Scoped Staging**: Check `git status` and `git diff` before committing; stage only the files belonging to the current stage or task (never blindly `git add -A` when unrelated edits exist in the working tree).
- **Commit Naming**: Use clear stage-prefixed conventional messages (e.g., `stage-9: ...`, `stage-10: ...`, `docs: ...`).
- **Safety**:
  - Never rewrite published history (`push --force`, `reset --hard`) without explicit approval.
  - Never commit `.env`, secrets, API tokens, local SQLite databases (`modelops.db`), or temporary model artifacts (`artifacts/`).
  - Verify `.gitignore` covers sensitive and generated local files before pushing.
