"""WeightWatcher: polls the broadcast dir, advances ``Policy``, notifies
observers (dispatcher → off-policy cancel). Standalone async task; the
orchestrator's barrier bounds the in-flight lead."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.types import Policy, VersionObserver
from prime_rl.utils.async_utils import safe_cancel
from prime_rl.utils.client import InferencePool
from prime_rl.utils.logger import format_time, get_logger
from prime_rl.utils.pathing import get_broadcast_dir, get_step_path, wait_for_path
from prime_rl.utils.utils import get_latest_ckpt_step


class WeightWatcher:
    """``await watcher.start()`` to drive the polling loop until ``stop()``."""

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        policy: Policy,
        inference: InferencePool,
        observers: list[VersionObserver],
        lora_name: str | None,
        ckpt_step: int = 0,
        poll_interval: float = 1.0,
    ) -> None:
        self.config = config
        self.policy = policy
        self.inference = inference
        self.observers = observers
        self.lora_name = lora_name
        self.ckpt_step = ckpt_step
        self.pending_notified_step = ckpt_step
        self.poll_interval = poll_interval

        self.last_update_weights_time: float = 0.0
        self.last_wait_for_ckpt_time: float = 0.0
        self.update_count: int = 0

        self.task: asyncio.Task | None = None
        self.membership_task: asyncio.Task | None = None
        self.execution_pool = inference if getattr(inference, "allocation_owned", False) is True else None
        self.update_lock = self.execution_pool.publication_lock if self.execution_pool is not None else asyncio.Lock()
        self.stopped = asyncio.Event()

    async def start(self) -> None:
        self.task = asyncio.current_task()
        if self.execution_pool is not None:
            self.membership_task = asyncio.create_task(self.execution_pool.run_membership(), name="policy-membership")
        try:
            while not self.stopped.is_set():
                if self.membership_task is not None and self.membership_task.done():
                    await self.membership_task
                    raise RuntimeError("Policy membership supervision ended unexpectedly")
                # Live offers are mandatory and need no durable publication to be discovered.
                offer = self.execution_pool.transfer_offer() if self.execution_pool is not None else None
                if offer is not None:
                    await self.apply_policy_update(offer["step"], offer)
                next_step = self.compute_next_ckpt_step()
                if next_step > self.ckpt_step:
                    await self.apply_policy_update(next_step)
                if self.execution_pool is None:
                    await asyncio.sleep(self.poll_interval)
                else:
                    await self.execution_pool.wait_offer(self.poll_interval)
        except asyncio.CancelledError:
            return

    async def stop(self) -> None:
        self.stopped.set()
        if self.task is not None:
            await safe_cancel(self.task)
            self.task = None
        if self.membership_task is not None:
            await safe_cancel(self.membership_task)
            self.membership_task = None

    def compute_next_ckpt_step(self) -> int:
        """Next checkpoint to adopt — at least ``policy.version`` (we stay
        one step ahead of the trainer) plus anything fresher already
        published in ``broadcasts/``."""
        if self.execution_pool is not None:
            latest = self.execution_pool.latest_publication(self.ckpt_step)
            return self.ckpt_step if latest is None else latest["step"]
        broadcast_dir = get_broadcast_dir(self.config.output_dir)
        latest_ckpt_step = get_latest_ckpt_step(broadcast_dir) or 0
        return max(self.policy.version, latest_ckpt_step)

    async def apply_policy_update(self, next_step: int, offer: dict | None = None) -> None:
        if self.execution_pool is not None and offer is None:
            # Unlike the legacy path, never wait for an absent s+1 while
            # holding the lock needed to acknowledge STOP(s)/membership holds.
            if not self.execution_pool.permits_publication(next_step):
                return
            artifact = self.execution_pool.publication(next_step)
            if artifact is None:
                return
        async with self.update_lock:
            if next_step <= self.ckpt_step:
                # Another caller raced us — bail without re-applying
                return
            if offer is not None and self.execution_pool.decline_stale_offer(offer):
                return  # stale, expired or superseded live offer: no observer, pause or engine mutation

            if offer is not None:
                weights_path = Path()  # no directory: this version arrives on the transfer communicator
            elif self.execution_pool is not None:
                if not self.execution_pool.permits_publication(next_step):
                    return
                artifact = self.execution_pool.publication(next_step)
                if artifact is None:
                    return
                weights_path = Path(artifact["path"])
            else:
                broadcast_dir = get_broadcast_dir(self.config.output_dir)
                weights_path = get_step_path(broadcast_dir, next_step)
            stable_marker = weights_path / "STABLE"
            if self.execution_pool is None and not stable_marker.exists():
                get_logger().info(
                    f"Orchestrator paused: waiting for trainer to broadcast checkpoint {next_step}. "
                    "Training is progressing normally."
                )
                t0 = time.perf_counter()
                await wait_for_path(stable_marker)
                self.last_wait_for_ckpt_time = time.perf_counter() - t0
                get_logger().info(
                    f"Orchestrator resumed: checkpoint {next_step} ready (after {format_time(self.last_wait_for_ckpt_time)})"
                )

            # Drain off-policy rollouts BEFORE pausing the inference engines.
            # Aborting a rollout triggers vLLM's KV-connector cleanup (NIXL's
            # ``_reqs_not_processed``), which is only propagated to the workers
            # while the engine is stepping. If we drain after resume instead,
            # the aborts race with the flush of KV transfers that completed
            # during the pause and trip ``assert req_id in self.requests`` in
            # the decode scheduler's ``_update_from_kv_xfer_finished`` — killing
            # the engine and cascading to every DP rank. Draining first lets the
            # aborts settle under normal stepping. ``on_new_version`` (below)
            # still runs post-update for observers that need the live version.
            if self.execution_pool is None or next_step > self.pending_notified_step:
                for observer in self.observers:
                    try:
                        await observer.on_version_pending(next_step)
                    except Exception as exc:
                        if self.execution_pool is not None:
                            raise
                        get_logger().warning(
                            f"Observer {type(observer).__name__}.on_version_pending({next_step}) raised: {exc!r}"
                        )
                # A superseded adoption retries the same cut. Its live rollouts
                # already aged once, before pausing; retrying is not a new version.
                self.pending_notified_step = next_step

            get_logger().debug(f"Updating weights to step {next_step}")
            t1 = time.perf_counter()
            if offer is None:
                updated = await self.inference.update_weights(weights_path, lora_name=self.lora_name, step=next_step)
            else:
                updated = await self.execution_pool.adopt_transfer(offer)
            if self.execution_pool is not None and updated is False:
                return  # Superseded grant: retain the cut until current-owner adoption settles.
            self.last_update_weights_time = time.perf_counter() - t1
            self.update_count += 1
            get_logger().debug(f"Updated weights to step {next_step} in {format_time(self.last_update_weights_time)}")

            self.ckpt_step = next_step
            self.policy.version = next_step
            if self.lora_name is not None:
                self.inference.update_model_name(self.lora_name)
                self.policy.model_name = self.lora_name

            for observer in self.observers:
                try:
                    await observer.on_new_version(next_step)
                except Exception as exc:
                    if self.execution_pool is not None:
                        raise
                    get_logger().warning(
                        f"Observer {type(observer).__name__}.on_new_version({next_step}) raised: {exc!r}"
                    )
            if self.execution_pool is not None:
                self.execution_pool.publication_settled(next_step)

    def gauges(self) -> dict[str, float]:
        return {
            "watcher/policy_version": float(self.policy.version),
            "watcher/update_count": float(self.update_count),
            "watcher/last_update_weights_time": self.last_update_weights_time,
            "watcher/last_wait_for_ckpt_time": self.last_wait_for_ckpt_time,
        }
