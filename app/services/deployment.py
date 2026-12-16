"""Model Deployment Management Service for Stage 10.

Handles:
- Safe deployment creation across `full` (DIRECT), `canary` (CANARY), and `shadow` (SHADOW) strategies.
- Separation between Deployment state (`ACTIVE`, `INACTIVE`, `FAILED_HEALTH_CHECK`) and
  ModelVersion readiness state (`REGISTERED`, `VALIDATING`, `STAGING`, `ACTIVE`, `RETIRED`, `FAILED`).
- Idempotency-Key deduplication with payload hash verification.
- Concurrency serialization via per-(model, environment) async lock, PostgreSQL row locking
  (`SELECT ... FOR UPDATE`), and database partial unique index enforcement.
- Traffic routing selection for synchronous and asynchronous inference.
"""

import asyncio
import hashlib
import json
import random
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppException, NotFoundError
from app.core.logging import get_logger
from app.models.deployment import Deployment
from app.models.enums import DeploymentStatus, DeploymentStrategy, ModelStatus
from app.models.model import Model, ModelVersion
from app.schemas.deployment import DeploymentResponse, DeployRequest
from app.services.audit import AuditService

logger = get_logger(__name__)

DEPLOYABLE_VERSION_STATUSES = (ModelStatus.STAGING, ModelStatus.ACTIVE)

STRATEGY_TO_DB: dict[str, DeploymentStrategy] = {
    "full": DeploymentStrategy.DIRECT,
    "canary": DeploymentStrategy.CANARY,
    "shadow": DeploymentStrategy.SHADOW,
}

DB_TO_REQUESTED_STRATEGY: dict[DeploymentStrategy, Literal["full", "canary", "shadow"]] = {
    DeploymentStrategy.DIRECT: "full",
    DeploymentStrategy.CANARY: "canary",
    DeploymentStrategy.SHADOW: "shadow",
}


@dataclass(frozen=True)
class RoutingDecision:
    """Version selection outcome resolved from an active deployment."""

    deployment_id: uuid.UUID | None
    strategy: DeploymentStrategy | None
    primary_version: ModelVersion
    shadow_version: ModelVersion | None = None


class DeploymentService:
    """Service governing deployment lifecycle, idempotency, concurrency, and traffic routing."""

    def __init__(self) -> None:
        self._deploy_locks: dict[tuple[uuid.UUID, str], asyncio.Lock] = {}

    def _get_lock(self, model_id: uuid.UUID, environment: str) -> asyncio.Lock:
        key = (model_id, environment)
        lock = self._deploy_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._deploy_locks[key] = lock
        return lock

    @staticmethod
    def _compute_request_hash(
        model_id: uuid.UUID,
        environment: str,
        strategy: DeploymentStrategy,
        primary_version_id: uuid.UUID,
        canary_version_id: uuid.UUID | None,
        traffic_split: float,
    ) -> str:
        payload = {
            "model_id": str(model_id),
            "environment": environment,
            "strategy": strategy.value,
            "primary_version_id": str(primary_version_id),
            "canary_version_id": str(canary_version_id) if canary_version_id else None,
            "traffic_split": round(float(traffic_split), 4),
        }
        canonical = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _to_response(
        deployment: Deployment,
        *,
        idempotent_replay: bool = False,
        previous_deployment_id: uuid.UUID | None = None,
    ) -> DeploymentResponse:
        primary_tag = deployment.primary_version.version_tag
        secondary_id = deployment.canary_version_id
        secondary_tag = deployment.canary_version.version_tag if deployment.canary_version else None

        is_shadow = deployment.strategy == DeploymentStrategy.SHADOW
        is_canary = deployment.strategy == DeploymentStrategy.CANARY

        primary_pct = round(float(deployment.traffic_split), 4)
        canary_pct = round(100.0 - primary_pct, 4) if is_canary else 0.0

        return DeploymentResponse(
            id=deployment.id,
            model_id=deployment.model_id,
            environment=deployment.environment,
            status=deployment.status,
            strategy=deployment.strategy,
            requested_strategy=DB_TO_REQUESTED_STRATEGY[deployment.strategy],
            primary_version_id=deployment.primary_version_id,
            primary_version_tag=primary_tag,
            canary_version_id=secondary_id if is_canary else None,
            canary_version_tag=secondary_tag if is_canary else None,
            shadow_version_id=secondary_id if is_shadow else None,
            shadow_version_tag=secondary_tag if is_shadow else None,
            traffic_split=primary_pct,
            primary_traffic_percentage=primary_pct,
            canary_traffic_percentage=canary_pct,
            idempotency_key=deployment.idempotency_key,
            idempotent_replay=idempotent_replay,
            previous_deployment_id=previous_deployment_id,
            created_at=deployment.created_at,
            updated_at=deployment.updated_at,
        )

    @staticmethod
    async def _resolve_deployable_version(
        session: AsyncSession,
        model: Model,
        version_tag: str,
        role_label: str,
    ) -> ModelVersion:
        stmt = select(ModelVersion).where(
            ModelVersion.model_id == model.id,
            ModelVersion.version_tag == version_tag,
        )
        version = (await session.execute(stmt)).scalar_one_or_none()
        if not version:
            raise NotFoundError(
                message=f"Version '{version_tag}' not found for model '{model.name}'."
            )
        if version.status not in DEPLOYABLE_VERSION_STATUSES:
            raise AppException(
                message=(
                    f"{role_label} version '{version.version_tag}' has status "
                    f"'{version.status.value}'. Only STAGING or ACTIVE versions can be deployed."
                ),
                code="UNDEPLOYABLE_VERSION_STATUS",
                status_code=400,
                details={
                    "version_tag": version.version_tag,
                    "status": version.status.value,
                    "allowed_statuses": [s.value for s in DEPLOYABLE_VERSION_STATUSES],
                },
            )
        return version

    async def deploy_model(
        self,
        session: AsyncSession,
        model_id: uuid.UUID,
        payload: DeployRequest,
        idempotency_key: str | None = None,
        user_id: uuid.UUID | None = None,
    ) -> DeploymentResponse:
        """Create or idempotently replay a deployment for a registered model."""
        clean_idem_key = idempotency_key.strip() if idempotency_key else None
        if idempotency_key is not None and not clean_idem_key:
            raise AppException(
                message="Idempotency-Key header must not be blank.",
                code="INVALID_IDEMPOTENCY_KEY",
                status_code=400,
            )

        lock = self._get_lock(model_id, payload.environment)
        async with lock:
            # 1. Fetch and optionally row-lock parent Model (PostgreSQL)
            model_stmt = select(Model).where(Model.id == model_id)
            if session.bind is not None and session.bind.dialect.name == "postgresql":
                model_stmt = model_stmt.with_for_update()

            model = (await session.execute(model_stmt)).scalar_one_or_none()
            if not model:
                raise NotFoundError(message=f"Model with id '{model_id}' was not found.")

            # 2. Fetch any current active deployment for (model_id, environment)
            active_stmt = select(Deployment).where(
                Deployment.model_id == model_id,
                Deployment.environment == payload.environment,
                Deployment.status == DeploymentStatus.ACTIVE,
            )
            if session.bind is not None and session.bind.dialect.name == "postgresql":
                active_stmt = active_stmt.with_for_update()
            active_deployments = (await session.execute(active_stmt)).scalars().all()
            current_active = active_deployments[0] if active_deployments else None

            # 3. Resolve primary & candidate (canary/shadow) versions
            db_strategy = STRATEGY_TO_DB[payload.strategy]

            if payload.primary_version_tag is not None:
                primary_version = await self._resolve_deployable_version(
                    session, model, payload.primary_version_tag, "Primary"
                )
            else:
                if not current_active:
                    raise AppException(
                        message=(
                            f"Cannot start '{payload.strategy}' deployment without an active "
                            "deployment or explicit primary_version_tag."
                        ),
                        code="MISSING_PRIMARY_VERSION",
                        status_code=400,
                    )
                primary_version = current_active.primary_version

            candidate_version: ModelVersion | None = None
            if payload.canary_version_tag is not None:
                candidate_version = await self._resolve_deployable_version(
                    session,
                    model,
                    payload.canary_version_tag,
                    "Shadow" if payload.strategy == "shadow" else "Canary",
                )
                if candidate_version.id == primary_version.id:
                    raise AppException(
                        message="Primary and candidate versions must be distinct.",
                        code="DUPLICATE_DEPLOYMENT_VERSIONS",
                        status_code=422,
                    )

            effective_split = float(payload.traffic_split or 100.0)
            req_hash = self._compute_request_hash(
                model_id=model.id,
                environment=payload.environment,
                strategy=db_strategy,
                primary_version_id=primary_version.id,
                canary_version_id=candidate_version.id if candidate_version else None,
                traffic_split=effective_split,
            )

            # 4. Idempotency check before mutating state
            if clean_idem_key is not None:
                idem_stmt = select(Deployment).where(
                    Deployment.model_id == model.id,
                    Deployment.idempotency_key == clean_idem_key,
                )
                existing_idem = (await session.execute(idem_stmt)).scalar_one_or_none()
                if existing_idem is not None:
                    if existing_idem.request_hash != req_hash:
                        raise AppException(
                            message=(
                                f"Idempotency-Key '{clean_idem_key}' was already used with "
                                "different deployment parameters."
                            ),
                            code="IDEMPOTENCY_KEY_CONFLICT",
                            status_code=409,
                        )
                    logger.info(
                        f"Idempotent deployment replay: model={model.name} key={clean_idem_key} "
                        f"deployment_id={existing_idem.id}"
                    )
                    return self._to_response(existing_idem, idempotent_replay=True)

            # 5. Deactivate any prior ACTIVE deployments for (model_id, environment)
            previous_id: uuid.UUID | None = None
            before_payload: dict[str, Any] | None = None
            if current_active is not None:
                previous_id = current_active.id
                before_payload = {
                    "deployment_id": str(current_active.id),
                    "strategy": current_active.strategy.value,
                    "status": current_active.status.value,
                    "primary_version_id": str(current_active.primary_version_id),
                    "canary_version_id": (
                        str(current_active.canary_version_id)
                        if current_active.canary_version_id
                        else None
                    ),
                    "traffic_split": current_active.traffic_split,
                }
            for prev_dep in active_deployments:
                prev_dep.status = DeploymentStatus.INACTIVE

            # Flush deactivation before inserting the new ACTIVE row so the partial unique
            # index uq_deployments_active_model_env is satisfied atomically.
            await session.flush()

            # 6. Create new ACTIVE Deployment record (independent of ModelVersion.status)
            new_deployment = Deployment(
                model_id=model.id,
                environment=payload.environment,
                status=DeploymentStatus.ACTIVE,
                strategy=db_strategy,
                primary_version_id=primary_version.id,
                canary_version_id=candidate_version.id if candidate_version else None,
                traffic_split=effective_split,
                idempotency_key=clean_idem_key,
                request_hash=req_hash,
            )
            session.add(new_deployment)

            try:
                await session.flush()
            except IntegrityError as exc:
                await session.rollback()
                # Check if a concurrent request with the same Idempotency-Key won the race
                if clean_idem_key is not None:
                    race_stmt = select(Deployment).where(
                        Deployment.model_id == model.id,
                        Deployment.idempotency_key == clean_idem_key,
                    )
                    race_row = (await session.execute(race_stmt)).scalar_one_or_none()
                    if race_row is not None:
                        if race_row.request_hash != req_hash:
                            raise AppException(
                                message=(
                                    f"Idempotency-Key '{clean_idem_key}' was already used with "
                                    "different deployment parameters."
                                ),
                                code="IDEMPOTENCY_KEY_CONFLICT",
                                status_code=409,
                            ) from exc
                        return self._to_response(race_row, idempotent_replay=True)

                raise AppException(
                    message="Concurrent deployment conflict detected; please retry.",
                    code="DEPLOYMENT_CONFLICT",
                    status_code=409,
                ) from exc

            await session.commit()
            await session.refresh(new_deployment)

            await AuditService.log_action(
                session=session,
                action="DEPLOYMENT_CREATED",
                entity_type="DEPLOYMENT",
                entity_id=new_deployment.id,
                user_id=user_id,
                payload_before=before_payload,
                payload_after={
                    "deployment_id": str(new_deployment.id),
                    "environment": new_deployment.environment,
                    "strategy": new_deployment.strategy.value,
                    "status": new_deployment.status.value,
                    "primary_version_tag": primary_version.version_tag,
                    "canary_version_tag": candidate_version.version_tag if candidate_version else None,
                    "traffic_split": new_deployment.traffic_split,
                },
            )

            logger.info(
                f"Deployment created: model={model.name} env={new_deployment.environment} "
                f"strategy={new_deployment.strategy.value} primary={primary_version.version_tag} "
                f"candidate={candidate_version.version_tag if candidate_version else None} "
                f"split={new_deployment.traffic_split}"
            )
            return self._to_response(
                new_deployment,
                idempotent_replay=False,
                previous_deployment_id=previous_id,
            )

    @staticmethod
    async def list_deployments(
        session: AsyncSession,
        model_id: uuid.UUID,
        environment: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Retrieve active deployment and deployment history for a model."""
        model = (await session.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()
        if not model:
            raise NotFoundError(message=f"Model with id '{model_id}' was not found.")

        stmt = select(Deployment).where(Deployment.model_id == model_id)
        if environment:
            stmt = stmt.where(Deployment.environment == environment.strip().lower())
        stmt = stmt.order_by(desc(Deployment.created_at)).limit(limit)

        rows = (await session.execute(stmt)).scalars().all()
        responses = [DeploymentService._to_response(row) for row in rows]
        active = next((r for r in responses if r.status == DeploymentStatus.ACTIVE), None)

        return {
            "model_id": model.id,
            "model_name": model.name,
            "active_deployment": active,
            "history": responses,
        }

    @staticmethod
    async def get_active_deployment(
        session: AsyncSession,
        model_id: uuid.UUID,
        environment: str = "production",
    ) -> Deployment | None:
        """Fetch the currently ACTIVE Deployment for (model_id, environment), if configured."""
        stmt = (
            select(Deployment)
            .where(
                Deployment.model_id == model_id,
                Deployment.environment == environment,
                Deployment.status == DeploymentStatus.ACTIVE,
            )
            .order_by(desc(Deployment.created_at))
            .limit(1)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    @staticmethod
    def select_version_from_deployment(
        deployment: Deployment,
        rng_value: float | None = None,
    ) -> RoutingDecision:
        """Resolve primary/canary/shadow version according to active deployment strategy."""
        primary = deployment.primary_version
        secondary = deployment.canary_version

        if deployment.strategy == DeploymentStrategy.CANARY and secondary is not None:
            draw = (rng_value if rng_value is not None else random.random()) * 100.0
            chosen = primary if draw < deployment.traffic_split else secondary
            return RoutingDecision(
                deployment_id=deployment.id,
                strategy=deployment.strategy,
                primary_version=chosen,
                shadow_version=None,
            )

        if deployment.strategy == DeploymentStrategy.SHADOW and secondary is not None:
            return RoutingDecision(
                deployment_id=deployment.id,
                strategy=deployment.strategy,
                primary_version=primary,
                shadow_version=secondary,
            )

        return RoutingDecision(
            deployment_id=deployment.id,
            strategy=deployment.strategy,
            primary_version=primary,
            shadow_version=None,
        )


# Singleton service instance
deployment_service = DeploymentService()
