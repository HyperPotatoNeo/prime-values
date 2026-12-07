"""Adversarial live-transfer membership: the real pool and serving gates over the real channel
records, with scripted engines and a scripted trainer (no GPUs, no vLLM)."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from prime_rl.utils.elastic_execution.pool import PolicyMembershipPool
from prime_rl.utils.elastic_execution.serving import ServingFenceError, ServingOperationGate
from prime_rl.utils.elastic_execution.storage import artifact_manifest, atomic_json, read_json, sha256_file
from prime_rl.utils.elastic_execution.transfer import (
    PROTOCOL,
    SCHEMA_VERSION,
    WIRE,
    channel_dir,
    committed_cohort,
    epoch_descriptor,
    epoch_path,
    live_artifact,
    step_path,
)

IDENTITY = dict(run_uid="run", attempt_uid="attempt")
WRITER = dict(**IDENTITY, term=1, generation=0)
BOTH = {"a": "routable", "b": "routable"}


class Response:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class Engine:
    """server.py's /elastic_control dispatch over a real gate, with a scripted worker outcome."""

    def __init__(self, harness, record):
        self.harness, self.uid = harness, record["unit_uid"]
        self.paused, self.closed = False, False
        self.receive = None  # None: ok; str: clean worker failure; Exception: quarantined worker
        self.join_error, self.joined = None, []
        self.train_clients = self.eval_clients = [SimpleNamespace(base_url=record["base_url"])]
        self.admin_clients = [self]
        self.gate = ServingOperationGate(
            {
                **harness.context,
                "pod_uid": record["pod_uid"],
                "incarnation": record["incarnation"],
                "serving_identity": {key: record[key] for key in ("base_model", "tokenizer", "dtype", "runtime")},
            },
            harness.base["path"],
        )
        self.gate.transfer_protocol = PROTOCOL

    async def operate(self, data):
        action = data["action"]
        if action == "pause":
            self.paused = True
        elif action == "resume":
            self.paused = False
        else:
            assert self.paused, "adoption requires a settled pause"
            if data["artifact"].get("transport") == "nccl":
                assert data["transfer"]["namespace"] == self.gate.transfer["namespace"]
                self.harness.calls.append((self.uid, "receive"))
                if isinstance(self.receive, Exception):
                    raise self.receive
                return self.receive
            action = "label" if data["artifact"]["kind"] == "base" else "load"
        self.harness.calls.append((self.uid, action))

    async def form(self, descriptor, unit_uid):
        if self.join_error is not None:
            raise self.join_error
        self.joined.append(descriptor["namespace"])

    async def post(self, path, *, json, timeout):
        assert path == "/elastic_control"
        if json["action"] == "transfer_join":
            self.last_join_command = json
            result = await self.gate.join(json, self.form)
        else:
            result = await self.gate.run(json, self.operate)
        return Response({"status": "ok", **(result or {})})

    async def get(self, path, *, timeout):
        if path == "/health":
            return Response({})
        assert path == "/weight_info"
        return Response({"elastic_execution": self.gate.attestation, "transfer_protocol": self.gate.transfer_protocol})

    async def stop(self):
        self.closed = True


class Harness:
    def __init__(self, root, transfer_protocol=PROTOCOL):
        self.root = root
        self.control = root / "control"
        self.control.mkdir()
        self.publications = root / "canonical" / "policy-publications"
        self.publications.mkdir(parents=True)
        self.context = dict(
            **WRITER,
            control_dir=str(self.control),
            canonical_dir=str(root / "canonical"),
            scratch_dir=str(root / "scratch"),
            deadline=time.time() + 120,
            # The supervisor's live-transfer binding (roles.py sets it on the orchestrator and on every
            # inference unit). Without it the pool is file-only and never ACKs the protocol.
            transfer_protocol=transfer_protocol,
        )
        self.grant(1)
        self.channel = channel_dir(self.control, 0)
        self.channel.mkdir(parents=True)
        self.calls, self.engines = [], {}
        self.base = self.artifact(0, "base")
        self.pool = PolicyMembershipPool(self.context, "model", self.engine)

    def grant(self, term):
        atomic_json(self.control / "authority.json", dict(schema_version=1, **IDENTITY, term=term))

    def engine(self, record):
        self.engines[record["unit_uid"]] = Engine(self, record)
        return self.engines[record["unit_uid"]]

    def artifact(self, step, kind="full", **extra):
        payload = self.root / f"artifact-{kind}-{step}"
        payload.mkdir()
        (payload / "weights.bin").write_bytes(f"weights-{step}".encode())
        identity = dict(**WRITER, step=step, kind=kind, base_model="model")
        manifest_path = self.root / f"manifest-{kind}-{step}.json"
        atomic_json(manifest_path, artifact_manifest(payload, ["weights.bin"], identity=identity), immutable=True)
        return dict(
            schema_version=1,
            **identity,
            path=str(payload),
            manifest_path=str(manifest_path),
            sha256=sha256_file(manifest_path),
            **extra,
        )

    def publish(self, step, **extra):
        record = self.artifact(step, **extra)
        atomic_json(self.publications / f"step_{step}.json", record)
        return record

    def member(self, uid, state):
        return dict(
            unit_uid=uid,
            pod_uid=f"pod-{uid}",
            incarnation=f"process-{uid}",
            base_url=f"http://{uid}/v1",
            admin_url=f"http://{uid}",
            base_model="model",
            tokenizer="tokenizer",
            dtype="bfloat16",
            runtime="runtime-digest",
            state=state,
            artifact=self.base,
            transfer_ranks=1,
        )

    async def commit(self, states, revision=0, **extra):
        record = dict(
            schema_version=1,
            **WRITER,
            revision=revision,
            operation_id=f"membership-{revision}",
            members=[self.member(uid, state) for uid, state in states.items()],
            publication_hold=False,
            closed_step=None,
        )
        record.update(extra)
        atomic_json(self.control / "policy-membership.json", record)
        await self.pool.reconcile()

    def ack(self):
        return read_json(self.pool.ack_path)

    def cohort(self):
        return committed_cohort(self.control, IDENTITY, term=self.pool.term)

    def form_epoch(self, number):
        """The trainer's descriptor for the currently committed fanout."""
        descriptor = epoch_descriptor(
            writer={**IDENTITY, "term": self.pool.writer_term, "generation": self.pool.generation},
            cohort=self.cohort(),
            epoch=number,
            host="127.0.0.1",
            port=1,
            binding={"formation_timeout": 30.0},
            nonce=f"nonce{number}",
        )
        atomic_json(epoch_path(self.channel, number), descriptor)
        return descriptor

    async def join(self):
        task = self.pool.transfer_task
        self.pool.transfer_scan_at = 0.0
        self.pool._poll_transfer_epoch()
        assert self.pool.transfer_task is not task, "the pool did not start joining the newest epoch"
        await self.pool.transfer_task

    def offer(self, step, descriptor, **changes):
        cohort = self.cohort()
        record = dict(
            schema_version=SCHEMA_VERSION,
            protocol=PROTOCOL,
            wire=WIRE,
            **{key: descriptor[key] for key in WRITER},
            step=step,
            transfer_id=f"transfer-{step}",
            epoch=descriptor["epoch"],
            namespace=descriptor["namespace"],
            cohort_key=descriptor["cohort_key"],
            membership_term=cohort.term,
            membership_revision=cohort.revision,
            members=[uid for uid, *_ in cohort.members],
            base_model="model",
            dtype="bfloat16",
            decision_deadline=time.time() + 30,
            op_timeout=2.0,
            abort_grace=1.0,
        )
        record.update(changes)
        atomic_json(step_path(self.channel, step, "offer"), record)
        return record

    def declined(self, step, descriptor, **changes):
        offer = self.offer(step, descriptor, **changes)
        assert self.pool.transfer_offer() is None
        answer = read_json(step_path(self.channel, step, "ready"))
        assert answer["status"] == "DECLINED" and answer["transfer_id"] == offer["transfer_id"]
        return offer, answer["reason"]

    async def trainer(self, offer, decision, result, decision_id, on_ready):
        ready = step_path(self.channel, offer["step"], "ready")
        while not ready.exists():
            await asyncio.sleep(0.005)
        if read_json(ready)["status"] != "READY":
            return
        if on_ready is not None:
            on_ready()
        ids = dict(schema_version=SCHEMA_VERSION, **{key: offer[key] for key in WRITER}, step=offer["step"])
        # Both spellings of the decision: valid before and after the producer/consumer field fix.
        atomic_json(
            step_path(self.channel, offer["step"], "decision"),
            {**ids, "transfer_id": decision_id or offer["transfer_id"], "decision": decision, "status": decision},
        )
        if decision == "SEND" and result is not None:
            atomic_json(
                step_path(self.channel, offer["step"], "result"),
                {**ids, "transfer_id": offer["transfer_id"], "status": result},
            )

    async def live(
        self, step, descriptor, *, decision="SEND", result="COMPLETE", decision_id=None, on_ready=None, **changes
    ):
        """One offer through the pool's own entry points, against a scripted trainer."""
        offer = self.offer(step, descriptor, **changes)
        assert self.pool.transfer_offer() == offer
        trainer = asyncio.create_task(self.trainer(offer, decision, result, decision_id, on_ready))
        try:
            async with self.pool.publication_lock:
                return offer, await self.pool.adopt_transfer(offer)
        finally:
            trainer.cancel()
            await asyncio.gather(trainer, return_exceptions=True)

    async def control_engine(self, uid, artifact, action):
        """One direct engine command, as a confused or replaying caller would send it."""
        request = self.pool._transfer_request("probe")
        await self.pool._control(uid, self.pool.members[uid], artifact, request, action, None)

    async def joined_fanout(self, states=BOTH):
        await self.commit(states)
        descriptor = self.form_epoch(1)
        await self.join()
        self.calls.clear()
        return descriptor

    def attested(self, uid):
        return self.engines[uid].gate.attestation["artifact"]


@pytest.fixture
def s(tmp_path):
    return Harness(tmp_path)


def test_live_offer_pauses_receives_attests_then_resumes_the_whole_fanout(s):
    async def check():
        descriptor = await s.joined_fanout()
        assert s.engines["a"].joined == s.engines["b"].joined == [descriptor["namespace"]]
        offer, adopted = await s.live(1, descriptor)
        live = live_artifact(offer)
        assert adopted is True and s.pool.latest_artifact == live and s.pool.pending_artifact is None
        ready = read_json(step_path(s.channel, 1, "ready"))
        assert (ready["status"], ready["members"], ready["transfer_id"]) == ("READY", ["a", "b"], offer["transfer_id"])
        assert [action for _, action in s.calls] == ["pause"] * 2 + ["receive"] * 2 + ["resume"] * 2
        assert {uid for uid, _ in s.calls[2:4]} == {uid for uid, _ in s.calls[4:]} == {"a", "b"}
        assert all(not s.engines[uid].paused and s.attested(uid) == live for uid in "ab")
        # A second transfer claiming the delivered step is a conflict, not another receive.
        s.calls.clear()
        with pytest.raises(ServingFenceError, match="Conflicting same-step"):
            await s.control_engine("a", live_artifact({**offer, "transfer_id": "another-attempt"}), "adopt")
        assert s.calls == [] and not s.engines["a"].paused and s.attested("a") == live

    asyncio.run(check())


@pytest.mark.parametrize("fault", ["receiver_failed", "trainer_vanished"])
def test_clean_failure_stays_paused_and_unattested_until_the_same_step_file(s, fault):
    async def check():
        descriptor = await s.joined_fanout()
        if fault == "receiver_failed":
            s.engines["b"].receive = "failed: nothing reached the model"
            offer, adopted = await s.live(1, descriptor, result="ABORTED")
        else:  # SEND was recorded and the trainer never reported a result
            offer, adopted = await s.live(1, descriptor, result=None, op_timeout=0.2, abort_grace=0.1)
        live = live_artifact(offer)
        assert adopted is False and s.pool.transfer_fallback == 1 and s.pool.transfer_epoch is None
        assert not any(action == "resume" for _, action in s.calls)
        assert all(s.engines[uid].paused and s.attested(uid) is None for uid in "ab")
        assert all(s.engines[uid].gate.transfer is None for uid in "ab")
        with pytest.raises(ServingFenceError, match="unsettled live transfer"):
            await s.control_engine("a", s.base, "resume")
        with pytest.raises(ServingFenceError, match="already attempted"):
            await s.control_engine("a", live, "adopt")
        assert s.engines["a"].paused and s.attested("a") is None
        published = s.publish(1, materializes={"transfer_id": live["transfer_id"], "sha256": live["sha256"]})
        async with s.pool.publication_lock:
            assert await s.pool.update_weights(None, step=1) is True
        assert sorted(call for call in s.calls if call[1] == "load") == [("a", "load"), ("b", "load")]
        assert all(not s.engines[uid].paused and s.attested(uid) == published for uid in "ab")
        assert s.pool.transfer_fallback is None and s.pool.latest_artifact == published

    asyncio.run(check())


@pytest.mark.parametrize("fault", ["quarantined", "complete_but_partial"])
def test_partial_update_is_never_resumed(s, fault):
    async def check():
        descriptor = await s.joined_fanout()
        if fault == "quarantined":
            s.engines["b"].receive = RuntimeError("Live policy transfer left this engine unloadable")
        else:
            s.engines["b"].receive = "failed: this worker holds no usable communicator"
        with pytest.raises(RuntimeError, match="partially updated"):
            await s.live(1, descriptor, result="ABORTED" if fault == "quarantined" else "COMPLETE")
        assert not any(action == "resume" for _, action in s.calls)
        assert all(s.engines[uid].paused for uid in "ab") and s.attested("b") is None
        assert s.pool.latest_artifact is None and s.pool.pending_artifact is not None
        if fault == "quarantined":
            with pytest.raises(ServingFenceError, match="restart this incarnation"):
                await s.control_engine("b", s.base, "pause")
        else:
            assert s.attested("a")["transport"] == "nccl"  # attested, yet held: its peer is not

    asyncio.run(check())


@pytest.mark.parametrize("decision", ["WITHDRAWN", "stale"])
def test_withdrawn_or_stale_decision_resumes_only_the_held_policy(s, decision):
    async def check():
        descriptor = await s.joined_fanout()
        if decision == "WITHDRAWN":
            offer, adopted = await s.live(1, descriptor, decision="WITHDRAWN")
        else:  # a SEND that answers some other transfer of this step
            offer, adopted = await s.live(
                1, descriptor, decision_id="older-transfer", decision_deadline=time.time() + 1.0
            )
        assert adopted is False and s.pool.latest_artifact is None
        assert [action for _, action in s.calls] == ["pause"] * 2 + ["resume"] * 2
        assert all(not s.engines[uid].paused and s.attested(uid) == s.base for uid in "ab")
        s.calls.clear()
        with pytest.raises(ServingFenceError, match="decided offer"):
            await s.control_engine("a", live_artifact(offer), "adopt")
        assert s.calls == [] and s.attested("a") == s.base

    asyncio.run(check())


def test_superseded_owner_neither_receives_nor_resumes(s):
    async def check():
        descriptor = await s.joined_fanout()
        _, adopted = await s.live(1, descriptor, on_ready=lambda: s.grant(2))
        assert adopted is False and s.pool.latest_artifact is None
        assert [action for _, action in s.calls] == ["pause"] * 2
        assert all(s.engines[uid].paused and s.attested(uid) == s.base for uid in "ab")

    asyncio.run(check())


def test_partially_joined_epoch_is_declined_and_cannot_be_adopted_around_the_pool(s, monkeypatch):
    monkeypatch.setattr("prime_rl.utils.logger.get_logger", lambda: SimpleNamespace(warning=lambda *a, **k: None))

    async def check():
        await s.commit(BOTH)
        s.engines["b"].join_error = ValueError("rank 2 never reached the store")
        descriptor = s.form_epoch(1)
        await s.join()
        assert s.pool.transfer_epoch is None and s.engines["b"].gate.transfer is None
        assert s.engines["a"].joined == [descriptor["namespace"]]
        s.calls.clear()
        offer, reason = s.declined(1, descriptor)
        assert "joined by the whole fanout" in reason and s.calls == []
        task = s.pool.transfer_task
        s.pool.transfer_scan_at = 0.0
        s.pool._poll_transfer_epoch()  # one attempt per epoch: a rank registers once
        assert s.pool.transfer_task is task and len(s.engines["a"].joined) == 1
        atomic_json(
            step_path(s.channel, 1, "decision"),
            dict(
                schema_version=SCHEMA_VERSION,
                **WRITER,
                step=1,
                transfer_id=offer["transfer_id"],
                decision="SEND",
                status="SEND",
            ),
        )
        with pytest.raises(ServingFenceError, match="decided offer"):
            await s.control_engine("b", live_artifact(offer), "adopt")
        assert s.calls == [] and s.attested("b") == s.base

    asyncio.run(check())


def test_growth_reforms_the_cohort_on_a_new_epoch_of_the_same_writer(s):
    async def check():
        first = await s.joined_fanout({"a": "routable"})
        _, adopted = await s.live(1, first)
        assert adopted is True
        # The newcomer cannot load a live-only policy: unacknowledged until a file publication.
        await s.commit({"a": "routable", "b": "prepared"}, 1)
        assert s.ack()["revision"] == 0 and "b" not in s.pool.members
        assert not any(uid == "b" for uid, _ in s.calls)
        s.publish(2)
        async with s.pool.publication_lock:
            assert await s.pool.update_weights(None, step=2) is True
        await s.pool.reconcile()
        ack = s.ack()
        assert (ack["revision"], ack["prepared"], ack["fanout"]) == (1, ["b"], ["a"])
        assert s.cohort().transitional
        assert "committed and stable" in s.declined(3, first)[1]
        await s.commit(BOTH, 2)
        assert s.ack()["fanout"] == ["a", "b"] and s.cohort().key != first["cohort_key"]
        assert "another communicator epoch or cohort" in s.declined(4, first)[1]
        # The same trainer (term, generation, channel) forms epoch 2 over the grown fanout.
        second = s.form_epoch(2)
        await s.join()
        assert (second["world_size"], [m["rank_offset"] for m in second["members"]]) == (3, [0, 1])
        assert s.engines["a"].joined == [first["namespace"], second["namespace"]]
        assert s.engines["b"].joined == [second["namespace"]]
        s.calls.clear()
        offer, adopted = await s.live(5, second)
        assert adopted is True
        assert sorted(uid for uid, action in s.calls if action == "receive") == ["a", "b"]
        assert all(not s.engines[uid].paused and s.attested(uid) == live_artifact(offer) for uid in "ab")

    asyncio.run(check())


def test_retained_engines_join_epoch_one_of_the_next_trainer_generation(s):
    async def check():
        await s.commit(BOTH)
        previous = s.form_epoch(2)
        await s.join()
        retained = dict(s.engines)
        old_command = retained["a"].last_join_command
        assert all(engine.joined == [previous["namespace"]] for engine in retained.values())

        await s.commit(BOTH, revision=1, generation=1)
        assert s.ack()["generation"] == 1 and s.engines == retained
        s.channel = channel_dir(s.control, 1)
        s.channel.mkdir()
        current = s.form_epoch(1)
        await s.join()
        assert all(engine.joined == [previous["namespace"], current["namespace"]] for engine in retained.values())

        engine = retained["a"]
        await engine.gate.join(engine.last_join_command, engine.form)
        with pytest.raises(ServingFenceError):
            await engine.gate.join(old_command, engine.form)
        assert engine.joined == [previous["namespace"], current["namespace"]]
        offer, adopted = await s.live(1, current)
        assert adopted and offer["generation"] == 1
        assert all(not engine.paused and s.attested(uid) == live_artifact(offer) for uid, engine in retained.items())

    asyncio.run(check())


def test_same_step_takeover_renames_the_live_policy_through_its_certified_publication(s):
    async def check():
        descriptor = await s.joined_fanout()
        offer, adopted = await s.live(1, descriptor)
        live = live_artifact(offer)
        assert adopted is True
        published = s.publish(1, materializes={"transfer_id": live["transfer_id"], "sha256": live["sha256"]})
        s.grant(2)
        s.calls.clear()
        await s.commit(BOTH, 1, term=2, writer_term=1)
        ack = s.ack()
        assert (ack["term"], ack["revision"]) == (2, 1) and s.pool.latest_artifact == published
        assert not any(action in ("load", "receive") for _, action in s.calls)  # renamed, never reloaded
        for uid in "ab":
            assert not s.engines[uid].paused and s.attested(uid) == published
            assert s.engines[uid].gate.attestation["term"] == 2
        # A fresh unit under the new owner gets the same version from the durable file.
        await s.commit({**BOTH, "c": "routable"}, 2, term=2, writer_term=1)
        assert ("c", "load") in s.calls and s.attested("c") == published and s.ack()["revision"] == 2

    asyncio.run(check())


@pytest.mark.parametrize("certificate", ["missing", "other_transfer", "other_digest"])
def test_uncertified_same_step_file_cannot_replace_a_delivered_live_policy(s, certificate):
    async def check():
        descriptor = await s.joined_fanout()
        offer, _ = await s.live(1, descriptor)
        live = live_artifact(offer)
        binding = {
            "missing": {},
            "other_transfer": {"materializes": {"transfer_id": "other", "sha256": live["sha256"]}},
            "other_digest": {"materializes": {"transfer_id": live["transfer_id"], "sha256": "0" * 64}},
        }[certificate]
        s.publish(1, **binding)
        s.calls.clear()
        with pytest.raises(ServingFenceError, match="Conflicting same-step"):
            async with s.pool.publication_lock:
                await s.pool.update_weights(None, step=1)
        assert s.calls == []
        assert all(not s.engines[uid].paused and s.attested(uid) == live for uid in "ab")

    asyncio.run(check())


def test_pool_without_the_supervisor_binding_never_goes_live(tmp_path):
    """ctx.transfer_protocol is the only switch: capable engines alone never open the channel."""
    s = Harness(tmp_path, transfer_protocol=None)

    async def check():
        await s.commit(BOTH)
        assert s.ack()["fanout"] == ["a", "b"] and "transfer_protocol" not in s.ack()
        assert s.cohort() is None  # the trainer's own read: every update stays on file
        atomic_json(epoch_path(s.channel, 1), {"epoch": 1})
        atomic_json(step_path(s.channel, 1, "offer"), {"step": 1, "transfer_id": "transfer-1"})
        s.pool.transfer_scan_at = 0.0
        s.pool._poll_transfer_epoch()
        assert s.pool.transfer_task is None and s.pool.transfer_offer() is None
        assert not step_path(s.channel, 1, "ready").exists()  # not scanned, so not even declined
        assert all(s.engines[uid].gate.transfer is None and s.attested(uid) == s.base for uid in "ab")

    asyncio.run(check())


# --- result visibility after the fanout's adopts returned ---------------------------------------
# The engines' real gates read the result through serving.py; only the pool's own read is scripted.
# The barrier is state, not time: it arms once every fanout engine's receive has returned.


def _pool_result_view(s, monkeypatch, step, on_first_read):
    from pathlib import Path

    from prime_rl.utils.elastic_execution import pool as pool_module

    real, path, seen = pool_module.read_json, step_path(s.channel, step, "result"), []

    def view(target, *args, **kwargs):
        received = sum(action == "receive" for _, action in s.calls)
        if not seen and received == len(s.engines) and Path(target) == path:
            seen.append(path.exists())  # what was durably there when the pool first looked
            on_first_read(path)
            raise FileNotFoundError(str(path))
        return real(target, *args, **kwargs)

    monkeypatch.setattr(pool_module, "read_json", view)
    return seen


def test_complete_transfer_survives_a_pool_view_that_trails_the_engines(s, monkeypatch):
    """Every gate saw COMPLETE and attested; the pool's first look at the same record misses it."""

    async def check():
        descriptor = await s.joined_fanout()
        seen = _pool_result_view(s, monkeypatch, 1, lambda path: None)
        offer, adopted = await s.live(1, descriptor, op_timeout=0.5, abort_grace=0.25)
        live = live_artifact(offer)
        assert seen == [True]  # the record was durable; only the pool's view was late
        assert adopted is True and s.pool.latest_artifact == live and s.pool.pending_artifact is None
        assert [action for _, action in s.calls] == ["pause"] * 2 + ["receive"] * 2 + ["resume"] * 2
        assert all(not s.engines[uid].paused and s.attested(uid) == live for uid in "ab")

    asyncio.run(check())


@pytest.mark.parametrize("late", ["COMPLETE", "ABORTED"])
def test_result_written_after_every_engine_failed_cleanly_still_decides_the_step(s, monkeypatch, late):
    """Clean receive failures return before the trainer's result exists. COMPLETE means no file
    will follow, so the pool must fail closed; ABORTED must still be served by the same-step file."""

    async def check():
        descriptor = await s.joined_fanout()
        for uid in "ab":
            s.engines[uid].receive = "failed: nothing reached the model"

        def produce(path):  # the trainer finishes only after the pool's first look
            atomic_json(
                path,
                dict(schema_version=SCHEMA_VERSION, **WRITER, step=1, transfer_id="transfer-1", status=late),
            )

        seen = _pool_result_view(s, monkeypatch, 1, produce)
        run = s.live(1, descriptor, result=None, op_timeout=0.5, abort_grace=0.25)
        if late == "COMPLETE":
            with pytest.raises(RuntimeError, match="partially updated"):
                await run
            assert seen == [False]
            assert s.pool.transfer_fallback is None and s.pool.latest_artifact is None
            assert s.pool.pending_artifact is not None
            assert not any(action == "resume" for _, action in s.calls)
            assert all(s.engines[uid].paused and s.attested(uid) is None for uid in "ab")
            return
        offer, adopted = await run
        live = live_artifact(offer)
        assert seen == [False]
        assert adopted is False and s.pool.transfer_fallback == 1 and s.pool.transfer_epoch is None
        assert not any(action == "resume" for _, action in s.calls)
        assert all(s.engines[uid].paused and s.attested(uid) is None for uid in "ab")
        published = s.publish(1, materializes={"transfer_id": live["transfer_id"], "sha256": live["sha256"]})
        async with s.pool.publication_lock:
            assert await s.pool.update_weights(None, step=1) is True
        assert sorted(call for call in s.calls if call[1] == "load") == [("a", "load"), ("b", "load")]
        assert all(not s.engines[uid].paused and s.attested(uid) == published for uid in "ab")
        assert s.pool.transfer_fallback is None and s.pool.latest_artifact == published

    asyncio.run(check())
