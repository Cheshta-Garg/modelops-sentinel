"""Automated test suite for Stage 10: Model Deployment Management."""

import asyncio
import importlib.util
import json
import uuid
from pathlib import Path

import joblib
import pytest
import pytest_asyncio
from alembic.migration import MigrationContext
from alembic.operations import Operations
from httpx import AsyncClient
from sklearn.dummy import DummyClassifier
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.security import create_access_token
from app.models.deployment import Deployment
from app.models.enums import (
    ArtifactFormat,
    DeploymentStatus,
    DeploymentStrategy,
    ModelStatus,
    UserRole,
)
from app.models.inference import InferenceRequest
from app.models.model import ModelVersion
from app.models.monitoring import AuditLog
from app.models.user import User
from app.services import inference as inference_module
from app.services.inference import inference_engine
from app.services.queue import queue_service

SWAT_FEATURES = {
    "LIT101": 650.0,
    "FIT101": 2.45,
    "AIT201": 255.0,
    "P101": 1,
    "DPIT301": 19.5,
}


class InMemoryRedisStub:
    """In-memory async Redis stub for fast, deterministic Stage 10 routing & cache tests."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def setex(self, key: str, ttl: int, value: str) -> bool:
        self.store[key] = value
        return True

    async def lpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).insert(0, value)
        return len(self.lists[key])


@pytest_asyncio.fixture(autouse=True)
async def setup_deployment_test_env(test_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch):
    """Isolate queue_service, Redis cache stub, and inference_engine caches per test."""
    redis_stub = InMemoryRedisStub()
    monkeypatch.setattr(inference_module, "get_redis_client", lambda: redis_stub)

    inference_engine.invalidate_model_cache()
    queue_service.set_force_memory(True)
    session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    queue_service.set_session_factory(session_factory)
    await queue_service._memory_queue.clear()
    yield
    queue_service.set_session_factory(None)
    await queue_service._memory_queue.clear()
    inference_engine.invalidate_model_cache()


async def _register_model_with_two_versions(
    async_client: AsyncClient,
    tmp_path: Path,
    name_prefix: str = "deploy_swat",
) -> tuple[str, str, str]:
    """Create a model and upload two distinct STAGING versions (v1.0.0 predicts 0, v2.0.0 predicts 1)."""
    model_name = f"{name_prefix}_{uuid.uuid4().hex[:6]}"
    create_resp = await async_client.post(
        "/api/v1/models",
        json={
            "name": model_name,
            "description": "Stage 10 deployment test model",
            "task_type": "binary_classification",
        },
    )
    assert create_resp.status_code == 201
    model_id = create_resp.json()["id"]

    schema_data = {
        "input_schema": json.dumps(
            {"features": ["LIT101", "FIT101", "AIT201", "P101", "DPIT301"]}
        ),
        "output_schema": json.dumps({"prediction": "int", "confidence": "float"}),
        "artifact_format": "JOBLIB",
    }

    # v1.0.0 -> deterministic constant class 0
    v1_path = tmp_path / "v1_model.joblib"
    clf_v1 = DummyClassifier(strategy="constant", constant=0)
    clf_v1.fit([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], [0, 1])
    joblib.dump(clf_v1, v1_path)

    with open(v1_path, "rb") as f:
        r1 = await async_client.post(
            f"/api/v1/models/{model_id}/versions",
            files={"file": ("v1_model.joblib", f, "application/octet-stream")},
            data={**schema_data, "version_tag": "v1.0.0"},
        )
    assert r1.status_code == 201

    # v2.0.0 -> deterministic constant class 1 (or trained baseline)
    v2_path = tmp_path / "v2_model.joblib"
    clf_v2 = DummyClassifier(strategy="constant", constant=1)
    clf_v2.fit([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], [0, 1])
    joblib.dump(clf_v2, v2_path)

    with open(v2_path, "rb") as f:
        r2 = await async_client.post(
            f"/api/v1/models/{model_id}/versions",
            files={"file": ("v2_model.joblib", f, "application/octet-stream")},
            data={**schema_data, "version_tag": "v2.0.0"},
        )
    assert r2.status_code == 201

    return model_id, "v1.0.0", "v2.0.0"


async def _wait_for_memory_jobs(timeout_s: float = 2.0) -> None:
    """Wait briefly for any queued in-memory worker tasks to complete."""
    deadline = asyncio.get_event_loop().time() + timeout_s
    while asyncio.get_event_loop().time() < deadline:
        pending = [t for t in queue_service._memory_queue._active_tasks.values() if not t.done()]
        if not pending:
            return
        await asyncio.sleep(0.02)


# ------------------------------------------------------------------------------
# 1. Full Deployment
# ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_deployment_and_previous_deactivation(
    async_client: AsyncClient,
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    """Verify full deployment activates target version, deactivates prior deployment, and keeps ModelVersion state separate."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "full_dep")

    # Deploy v1.0.0 as full
    resp1 = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={"strategy": "full", "version_tag": v1},
    )
    assert resp1.status_code == 201
    dep1 = resp1.json()
    assert dep1["strategy"] == "DIRECT"
    assert dep1["requested_strategy"] == "full"
    assert dep1["status"] == "ACTIVE"
    assert dep1["primary_version_tag"] == v1
    assert dep1["traffic_split"] == 100.0
    assert dep1["canary_version_tag"] is None

    # Predict routes to v1.0.0 (prediction == 0)
    pred1 = await async_client.post(
        f"/api/v1/models/{model_id}/predict",
        json={"features": SWAT_FEATURES},
    )
    assert pred1.status_code == 200
    assert pred1.json()["version"] == v1
    assert pred1.json()["prediction"] == 0

    # Deploy v2.0.0 as full -> previous deployment becomes INACTIVE
    resp2 = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={"strategy": "full", "version_tag": v2},
    )
    assert resp2.status_code == 201
    dep2 = resp2.json()
    assert dep2["status"] == "ACTIVE"
    assert dep2["primary_version_tag"] == v2
    assert dep2["previous_deployment_id"] == dep1["id"]

    # ModelVersion statuses remain STAGING (deployment state stays separate from model-version state)
    ver_rows = (
        (
            await db_session.execute(
                select(ModelVersion).where(ModelVersion.model_id == uuid.UUID(model_id))
            )
        )
        .scalars()
        .all()
    )
    assert all(v.status == ModelStatus.STAGING for v in ver_rows)

    # Previous deployment is INACTIVE
    list_resp = await async_client.get(f"/api/v1/models/{model_id}/deployments")
    assert list_resp.status_code == 200
    history = list_resp.json()["history"]
    assert len(history) == 2
    assert list_resp.json()["active_deployment"]["id"] == dep2["id"]
    prev_entry = next(d for d in history if d["id"] == dep1["id"])
    assert prev_entry["status"] == "INACTIVE"

    # Predict now routes to v2.0.0 (prediction == 1), proving version selection happens before cache lookup
    pred2 = await async_client.post(
        f"/api/v1/models/{model_id}/predict",
        json={"features": SWAT_FEATURES},
    )
    assert pred2.status_code == 200
    assert pred2.json()["version"] == v2
    assert pred2.json()["prediction"] == 1

    # Audit log recorded
    audits = (
        (await db_session.execute(select(AuditLog).where(AuditLog.action == "DEPLOYMENT_CREATED")))
        .scalars()
        .all()
    )
    assert len(audits) >= 2


# ------------------------------------------------------------------------------
# 2. Canary Deployment & 5. Traffic Routing Distribution
# ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_canary_deployment_and_traffic_routing_distribution(
    async_client: AsyncClient,
    tmp_path: Path,
) -> None:
    """Verify canary deployment (v1 90% / v2 10%) and observed traffic routing across both versions."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "canary_dep")

    # Configure 90% v1 / 10% v2 canary
    canary_resp = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={
            "strategy": "canary",
            "primary_version_tag": v1,
            "canary_version_tag": v2,
            "primary_traffic_percentage": 90.0,
            "canary_traffic_percentage": 10.0,
        },
    )
    assert canary_resp.status_code == 201
    body = canary_resp.json()
    assert body["strategy"] == "CANARY"
    assert body["requested_strategy"] == "canary"
    assert body["primary_version_tag"] == v1
    assert body["canary_version_tag"] == v2
    assert body["traffic_split"] == 90.0
    assert body["primary_traffic_percentage"] == 90.0
    assert body["canary_traffic_percentage"] == 10.0

    # Re-configure a 50/50 split and execute predictions with identical features
    # to confirm both versions serve traffic and cache keys remain version-isolated.
    split50 = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={
            "strategy": "canary",
            "primary_version_tag": v1,
            "canary_version_tag": v2,
            "canary_traffic_percentage": 50.0,
        },
    )
    assert split50.status_code == 201

    counts = {v1: 0, v2: 0}
    for _ in range(40):
        pred = await async_client.post(
            f"/api/v1/models/{model_id}/predict",
            json={"features": SWAT_FEATURES},
        )
        assert pred.status_code == 200
        res = pred.json()
        counts[res["version"]] += 1
        # Verify prediction matches the selected version's model (v1->0, v2->1), never cross-cached
        expected_pred = 0 if res["version"] == v1 else 1
        assert res["prediction"] == expected_pred

    # With 40 trials at 50/50 split, both versions should appear (no statistical guarantee claimed)
    assert counts[v1] > 0
    assert counts[v2] > 0


# ------------------------------------------------------------------------------
# 3. Shadow Deployment & 9. Shadow Inference Failure Isolation
# ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_shadow_deployment_uses_worker_queue_and_preserves_primary_response(
    async_client: AsyncClient,
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    """Verify shadow deployment returns primary response and executes shadow prediction via worker queue."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "shadow_dep")

    dep_resp = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={
            "strategy": "shadow",
            "primary_version_tag": v1,
            "shadow_version_tag": v2,
        },
    )
    assert dep_resp.status_code == 201
    dep = dep_resp.json()
    assert dep["strategy"] == "SHADOW"
    assert dep["requested_strategy"] == "shadow"
    assert dep["primary_version_tag"] == v1
    assert dep["shadow_version_tag"] == v2
    assert dep["traffic_split"] == 100.0

    # Primary prediction must return v1 (prediction=0)
    pred_resp = await async_client.post(
        f"/api/v1/models/{model_id}/predict",
        json={"features": SWAT_FEATURES},
        headers={"X-Request-ID": "req-shadow-primary-001"},
    )
    assert pred_resp.status_code == 200
    pred_body = pred_resp.json()
    assert pred_body["version"] == v1
    assert pred_body["prediction"] == 0
    assert pred_body["request_id"] == "req-shadow-primary-001"

    await _wait_for_memory_jobs()

    # Verify queue_service ran shadow_predict_task and stored shadow log separately
    jobs = list(queue_service._memory_queue._jobs.values())
    shadow_jobs = [j for j in jobs if j["function"] == "shadow_predict_task"]
    assert len(shadow_jobs) == 1
    assert shadow_jobs[0]["status"] == "complete"
    assert shadow_jobs[0]["result"]["status"] == "SHADOW_COMPLETED"
    assert shadow_jobs[0]["result"]["version"] == v2
    assert shadow_jobs[0]["result"]["prediction"] == 1

    # Verify both primary and shadow InferenceRequest logs exist without colliding request_id
    inf_rows = (
        (
            await db_session.execute(
                select(InferenceRequest).where(
                    InferenceRequest.deployment_id == uuid.UUID(dep["id"])
                )
            )
        )
        .scalars()
        .all()
    )
    req_ids = {r.request_id for r in inf_rows}
    assert "req-shadow-primary-001" in req_ids
    assert "shadow:req-shadow-primary-001" in req_ids


@pytest.mark.asyncio
async def test_shadow_inference_failure_isolation(
    async_client: AsyncClient,
    db_session: AsyncSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify shadow worker failure and queue enqueue failure never break primary inference."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "shadow_fail")

    dep_resp = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={
            "strategy": "shadow",
            "primary_version_tag": v1,
            "shadow_version_tag": v2,
        },
    )
    assert dep_resp.status_code == 201

    # Case A: Shadow artifact missing/corrupt during worker execution
    v2_row = (
        await db_session.execute(
            select(ModelVersion).where(
                ModelVersion.model_id == uuid.UUID(model_id),
                ModelVersion.version_tag == v2,
            )
        )
    ).scalar_one()
    shadow_abs = inference_engine.storage.get_absolute_path(v2_row.artifact_path)
    if shadow_abs.exists():
        shadow_abs.unlink()
    inference_engine.invalidate_model_cache(v2_row.id)

    pred_a = await async_client.post(
        f"/api/v1/models/{model_id}/predict",
        json={"features": SWAT_FEATURES},
        headers={"X-Request-ID": "req-shadow-fail-worker"},
    )
    assert pred_a.status_code == 200
    assert pred_a.json()["version"] == v1
    assert pred_a.json()["prediction"] == 0

    await _wait_for_memory_jobs()
    shadow_jobs = [
        j
        for j in queue_service._memory_queue._jobs.values()
        if j["function"] == "shadow_predict_task"
    ]
    assert len(shadow_jobs) == 1
    assert shadow_jobs[0]["status"] == "complete"
    assert shadow_jobs[0]["result"]["status"] == "SHADOW_FAILED"

    # Case B: Queue enqueue itself raises an exception -> primary response still succeeds
    async def broken_enqueue(*args, **kwargs):
        raise RuntimeError("Simulated Redis queue outage")

    monkeypatch.setattr(queue_service, "enqueue", broken_enqueue)

    pred_b = await async_client.post(
        f"/api/v1/models/{model_id}/predict",
        json={"features": SWAT_FEATURES},
        headers={"X-Request-ID": "req-shadow-fail-enqueue"},
    )
    assert pred_b.status_code == 200
    assert pred_b.json()["version"] == v1
    assert pred_b.json()["prediction"] == 0


# ------------------------------------------------------------------------------
# 4. Invalid Version Deployment & 7. Invalid Traffic Percentage
# ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_version_deployment_rejected(
    async_client: AsyncClient,
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    """Verify deploying non-existent, FAILED, REGISTERED, RETIRED, or duplicate versions fails safely."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "invalid_ver")

    # 1. Missing version tag -> 404
    r_missing = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={"strategy": "full", "version_tag": "v99.0.0"},
    )
    assert r_missing.status_code == 404

    # 2. Same version for primary and canary -> 422
    r_same = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={
            "strategy": "canary",
            "primary_version_tag": v1,
            "canary_version_tag": v1,
            "canary_traffic_percentage": 10.0,
        },
    )
    assert r_same.status_code == 422

    # 3. REGISTERED, FAILED, RETIRED versions -> 400 UNDEPLOYABLE_VERSION_STATUS
    for bad_status, tag in [
        (ModelStatus.REGISTERED, "v3.0.0-reg"),
        (ModelStatus.FAILED, "v4.0.0-fail"),
        (ModelStatus.RETIRED, "v5.0.0-ret"),
    ]:
        bad_ver = ModelVersion(
            model_id=uuid.UUID(model_id),
            version_tag=tag,
            status=bad_status,
            artifact_path=f"/mock/{tag}/model.joblib",
            artifact_format=ArtifactFormat.JOBLIB,
            artifact_hash_sha256="b" * 64,
            input_schema={"features": ["LIT101"]},
            output_schema={"prediction": "int"},
        )
        db_session.add(bad_ver)
        await db_session.commit()

        r_bad = await async_client.post(
            f"/api/v1/models/{model_id}/deploy",
            json={"strategy": "full", "version_tag": tag},
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == "UNDEPLOYABLE_VERSION_STATUS"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {
            "strategy": "canary",
            "primary_version_tag": "v1.0.0",
            "canary_version_tag": "v2.0.0",
            "canary_traffic_percentage": -5.0,
        },
        {
            "strategy": "canary",
            "primary_version_tag": "v1.0.0",
            "canary_version_tag": "v2.0.0",
            "canary_traffic_percentage": 120.0,
        },
        {
            "strategy": "canary",
            "primary_version_tag": "v1.0.0",
            "canary_version_tag": "v2.0.0",
            "canary_traffic_percentage": 0.0,
        },
        {
            "strategy": "canary",
            "primary_version_tag": "v1.0.0",
            "canary_version_tag": "v2.0.0",
            "canary_traffic_percentage": 100.0,
        },
        {
            "strategy": "canary",
            "primary_version_tag": "v1.0.0",
            "canary_version_tag": "v2.0.0",
            "primary_traffic_percentage": 80.0,
            "canary_traffic_percentage": 30.0,
        },
        {
            "strategy": "canary",
            "primary_version_tag": "v1.0.0",
            "canary_version_tag": "v2.0.0",
        },
        {
            "strategy": "full",
            "version_tag": "v1.0.0",
            "primary_traffic_percentage": 80.0,
        },
        {
            "strategy": "shadow",
            "primary_version_tag": "v1.0.0",
            "shadow_version_tag": "v2.0.0",
            "primary_traffic_percentage": 90.0,
        },
    ],
)
async def test_invalid_traffic_percentages_rejected(
    async_client: AsyncClient,
    tmp_path: Path,
    payload: dict,
) -> None:
    """Verify invalid or conflicting traffic percentages are rejected with 422."""
    model_id, _, _ = await _register_model_with_two_versions(async_client, tmp_path, "bad_split")
    resp = await async_client.post(f"/api/v1/models/{model_id}/deploy", json=payload)
    assert resp.status_code == 422


# ------------------------------------------------------------------------------
# 6. Duplicate Deployment Request (Idempotency-Key)
# ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_idempotent_deployment_replay_and_conflict(
    async_client: AsyncClient,
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    """Verify Idempotency-Key replays exact deployment and rejects mismatched payloads with 409."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "idem_dep")

    payload = {
        "strategy": "canary",
        "primary_version_tag": v1,
        "canary_version_tag": v2,
        "canary_traffic_percentage": 10.0,
    }
    headers = {"Idempotency-Key": "deploy-req-key-123"}

    first = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json=payload,
        headers=headers,
    )
    assert first.status_code == 201
    first_body = first.json()
    assert first_body["idempotent_replay"] is False

    # Identical retry with same Idempotency-Key -> 200 OK replay, no duplicate DB row
    replay = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json=payload,
        headers=headers,
    )
    assert replay.status_code == 200
    replay_body = replay.json()
    assert replay_body["idempotent_replay"] is True
    assert replay_body["id"] == first_body["id"]

    # Same Idempotency-Key with DIFFERENT split -> 409 IDEMPOTENCY_KEY_CONFLICT
    conflict = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={**payload, "canary_traffic_percentage": 25.0},
        headers=headers,
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "IDEMPOTENCY_KEY_CONFLICT"

    dep_rows = (
        (
            await db_session.execute(
                select(Deployment).where(Deployment.model_id == uuid.UUID(model_id))
            )
        )
        .scalars()
        .all()
    )
    assert len(dep_rows) == 1


# ------------------------------------------------------------------------------
# 8. Concurrent Deployment Requests
# ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_deployment_requests_maintain_single_active(
    async_client: AsyncClient,
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    """Verify concurrent deploy requests serialize cleanly and leave exactly one ACTIVE deployment."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "conc_dep")

    # Launch 5 concurrent deployment requests switching between full and canary
    requests = [
        async_client.post(
            f"/api/v1/models/{model_id}/deploy",
            json={"strategy": "full", "version_tag": v1},
        ),
        async_client.post(
            f"/api/v1/models/{model_id}/deploy",
            json={
                "strategy": "canary",
                "primary_version_tag": v1,
                "canary_version_tag": v2,
                "canary_traffic_percentage": 10.0,
            },
        ),
        async_client.post(
            f"/api/v1/models/{model_id}/deploy",
            json={"strategy": "full", "version_tag": v2},
        ),
        async_client.post(
            f"/api/v1/models/{model_id}/deploy",
            json={
                "strategy": "shadow",
                "primary_version_tag": v1,
                "shadow_version_tag": v2,
            },
        ),
        async_client.post(
            f"/api/v1/models/{model_id}/deploy",
            json={"strategy": "full", "version_tag": v1},
        ),
    ]
    responses = await asyncio.gather(*requests)
    assert all(r.status_code == 201 for r in responses)

    dep_rows = (
        (
            await db_session.execute(
                select(Deployment).where(Deployment.model_id == uuid.UUID(model_id))
            )
        )
        .scalars()
        .all()
    )
    assert len(dep_rows) == 5
    active_rows = [d for d in dep_rows if d.status == DeploymentStatus.ACTIVE]
    inactive_rows = [d for d in dep_rows if d.status == DeploymentStatus.INACTIVE]
    assert len(active_rows) == 1
    assert len(inactive_rows) == 4


# ------------------------------------------------------------------------------
# 10. Partial Unique Index & Migration 0003 Verification
# ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_partial_unique_index_enforces_single_active_per_model_env(
    db_session: AsyncSession,
    async_client: AsyncClient,
    tmp_path: Path,
) -> None:
    """Verify DB partial unique index rejects two ACTIVE deployments for the same (model, env)."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "idx_dep")
    model_uuid = uuid.UUID(model_id)

    versions = (
        (await db_session.execute(select(ModelVersion).where(ModelVersion.model_id == model_uuid)))
        .scalars()
        .all()
    )
    v1_id = next(v.id for v in versions if v.version_tag == v1)
    v2_id = next(v.id for v in versions if v.version_tag == v2)

    # First ACTIVE deployment in production
    d1 = Deployment(
        model_id=model_uuid,
        environment="production",
        status=DeploymentStatus.ACTIVE,
        strategy=DeploymentStrategy.DIRECT,
        primary_version_id=v1_id,
        traffic_split=100.0,
    )
    # Different environment ('staging') is allowed to have its own ACTIVE deployment
    d_staging = Deployment(
        model_id=model_uuid,
        environment="staging",
        status=DeploymentStatus.ACTIVE,
        strategy=DeploymentStrategy.DIRECT,
        primary_version_id=v2_id,
        traffic_split=100.0,
    )
    # Multiple INACTIVE rows for production are allowed
    d_inactive = Deployment(
        model_id=model_uuid,
        environment="production",
        status=DeploymentStatus.INACTIVE,
        strategy=DeploymentStrategy.DIRECT,
        primary_version_id=v1_id,
        traffic_split=100.0,
    )
    db_session.add_all([d1, d_staging, d_inactive])
    await db_session.commit()

    # Second ACTIVE row in production must fail IntegrityError at DB engine level
    d2_dup_active = Deployment(
        model_id=model_uuid,
        environment="production",
        status=DeploymentStatus.ACTIVE,
        strategy=DeploymentStrategy.DIRECT,
        primary_version_id=v2_id,
        traffic_split=100.0,
    )
    db_session.add(d2_dup_active)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


def test_migration_0003_deduplicates_active_rows_and_downgrades(tmp_path: Path) -> None:
    """Verify actual migration 0003 upgrade() deduplicates ACTIVE rows and downgrade() reverses cleanly."""
    mig_path = (
        Path(__file__).resolve().parents[1]
        / "migrations"
        / "versions"
        / "0003_add_deployment_idempotency_and_active_constraint.py"
    )
    spec = importlib.util.spec_from_file_location("mig_0003", mig_path)
    assert spec is not None and spec.loader is not None
    mig_0003 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig_0003)

    db_file = tmp_path / "mig_test.db"
    sync_engine = create_engine(f"sqlite:///{db_file}")

    with sync_engine.begin() as conn:
        # Simulate pre-0003 deployments table with duplicate ACTIVE rows
        conn.execute(
            text(
                """
                CREATE TABLE deployments (
                    id CHAR(36) PRIMARY KEY,
                    model_id CHAR(36) NOT NULL,
                    environment VARCHAR(50) NOT NULL,
                    status VARCHAR(50) NOT NULL,
                    strategy VARCHAR(50) NOT NULL,
                    primary_version_id CHAR(36) NOT NULL,
                    canary_version_id CHAR(36),
                    traffic_split FLOAT NOT NULL,
                    created_at DATETIME NOT NULL,
                    updated_at DATETIME NOT NULL
                )
                """
            )
        )
        m_id = str(uuid.uuid4())
        v1 = str(uuid.uuid4())
        v2 = str(uuid.uuid4())
        conn.execute(
            text(
                """
                INSERT INTO deployments
                (id, model_id, environment, status, strategy, primary_version_id, canary_version_id, traffic_split, created_at, updated_at)
                VALUES
                (:id1, :m, 'production', 'ACTIVE', 'DIRECT', :v1, NULL, 100.0, '2026-12-01 10:00:00', '2026-12-01 10:00:00'),
                (:id2, :m, 'production', 'ACTIVE', 'DIRECT', :v2, NULL, 100.0, '2026-12-01 11:00:00', '2026-12-01 11:00:00')
                """
            ),
            {
                "id1": "00000000-0000-0000-0000-000000000001",
                "id2": "00000000-0000-0000-0000-000000000002",
                "m": m_id,
                "v1": v1,
                "v2": v2,
            },
        )

        # Execute real migration 0003 upgrade()
        ctx = MigrationContext.configure(conn)
        with Operations.context(ctx):
            mig_0003.upgrade()

        rows = conn.execute(text("SELECT id, status FROM deployments ORDER BY created_at")).fetchall()
        assert rows == [
            ("00000000-0000-0000-0000-000000000001", "INACTIVE"),
            ("00000000-0000-0000-0000-000000000002", "ACTIVE"),
        ]

        # Partial unique index must now reject a second ACTIVE row
        with pytest.raises(IntegrityError):
            with conn.begin_nested():
                conn.execute(
                    text(
                        """
                        INSERT INTO deployments
                        (id, model_id, environment, status, strategy, primary_version_id, canary_version_id, traffic_split, created_at, updated_at)
                        VALUES
                        (:id3, :m, 'production', 'ACTIVE', 'DIRECT', :v1, NULL, 100.0, '2026-12-01 12:00:00', '2026-12-01 12:00:00')
                        """
                    ),
                    {"id3": str(uuid.uuid4()), "m": m_id, "v1": v1},
                )

        # Execute real migration 0003 downgrade()
        with Operations.context(ctx):
            mig_0003.downgrade()

        cols = [r[1] for r in conn.execute(text("PRAGMA table_info(deployments)")).fetchall()]
        assert "idempotency_key" not in cols
        assert "request_hash" not in cols

    sync_engine.dispose()


@pytest.mark.asyncio
async def test_deploy_rbac_enforcement(
    unauthenticated_client: AsyncClient,
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    """Verify VIEWER cannot deploy (403) while ENGINEER can deploy and VIEWER can list deployments."""
    viewer = User(
        id=uuid.uuid4(),
        email="deploy_viewer@modelops.test",
        full_name="Deploy Viewer",
        hashed_password="mock",
        role=UserRole.VIEWER,
        is_active=True,
    )
    engineer = User(
        id=uuid.uuid4(),
        email="deploy_eng@modelops.test",
        full_name="Deploy Engineer",
        hashed_password="mock",
        role=UserRole.ENGINEER,
        is_active=True,
    )
    db_session.add_all([viewer, engineer])
    await db_session.commit()

    viewer_token = create_access_token(
        {"sub": str(viewer.id), "email": viewer.email, "role": viewer.role.value}
    )
    eng_token = create_access_token(
        {"sub": str(engineer.id), "email": engineer.email, "role": engineer.role.value}
    )

    # Create model & version using engineer token
    create_resp = await unauthenticated_client.post(
        "/api/v1/models",
        json={"name": f"rbac_dep_{uuid.uuid4().hex[:6]}", "task_type": "binary_classification"},
        headers={"Authorization": f"Bearer {eng_token}"},
    )
    assert create_resp.status_code == 201
    model_id = create_resp.json()["id"]

    v1_path = tmp_path / "rbac_v1.joblib"
    clf = DummyClassifier(strategy="constant", constant=0)
    clf.fit([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], [0, 1])
    joblib.dump(clf, v1_path)

    with open(v1_path, "rb") as f:
        r_ver = await unauthenticated_client.post(
            f"/api/v1/models/{model_id}/versions",
            files={"file": ("rbac_v1.joblib", f, "application/octet-stream")},
            data={
                "version_tag": "v1.0.0",
                "input_schema": json.dumps(
                    {"features": ["LIT101", "FIT101", "AIT201", "P101", "DPIT301"]}
                ),
                "output_schema": json.dumps({"prediction": "int", "confidence": "float"}),
                "artifact_format": "JOBLIB",
            },
            headers={"Authorization": f"Bearer {eng_token}"},
        )
    assert r_ver.status_code == 201

    r_forbidden = await unauthenticated_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={"strategy": "full", "version_tag": "v1.0.0"},
        headers={"Authorization": f"Bearer {viewer_token}"},
    )
    assert r_forbidden.status_code == 403

    r_ok = await unauthenticated_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={"strategy": "full", "version_tag": "v1.0.0"},
        headers={"Authorization": f"Bearer {eng_token}"},
    )
    assert r_ok.status_code == 201

    r_list = await unauthenticated_client.get(
        f"/api/v1/models/{model_id}/deployments",
        headers={"Authorization": f"Bearer {viewer_token}"},
    )
    assert r_list.status_code == 200
    assert r_list.json()["active_deployment"]["primary_version_tag"] == "v1.0.0"


@pytest.mark.asyncio
async def test_canary_inherits_active_primary_or_requires_active(
    async_client: AsyncClient,
    tmp_path: Path,
) -> None:
    """Verify canary inherits primary from active deployment if omitted, or fails cleanly if none active."""
    model_id, v1, v2 = await _register_model_with_two_versions(async_client, tmp_path, "inherit_dep")

    # Omitting primary_version_tag when no active deployment exists -> 400 MISSING_PRIMARY_VERSION
    r_no_active = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={
            "strategy": "canary",
            "canary_version_tag": v2,
            "canary_traffic_percentage": 10.0,
        },
    )
    assert r_no_active.status_code == 400
    assert r_no_active.json()["error"]["code"] == "MISSING_PRIMARY_VERSION"

    # Deploy v1 full first
    r_full = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={"strategy": "full", "version_tag": v1},
    )
    assert r_full.status_code == 201

    # Now canary with omitted primary_version_tag inherits v1
    r_canary = await async_client.post(
        f"/api/v1/models/{model_id}/deploy",
        json={
            "strategy": "canary",
            "canary_version_tag": v2,
            "canary_traffic_percentage": 10.0,
        },
    )
    assert r_canary.status_code == 201
    assert r_canary.json()["primary_version_tag"] == v1
    assert r_canary.json()["canary_version_tag"] == v2
    assert r_canary.json()["traffic_split"] == 90.0
