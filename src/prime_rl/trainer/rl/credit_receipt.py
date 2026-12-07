"""Rank-local observations of the policy operands used for one optimizer update."""

from bisect import bisect_right
from itertools import accumulate
from math import isfinite
from pathlib import Path
from uuid import uuid4
from zlib import crc32

import numpy as np
import torch
import torch.distributed as dist

from prime_rl.rollout_audit.journal import AuditJournal
from prime_rl.transport.types import PackedAuditIdentity


def _elastic_batch_fields(batch):
    return {
        **{key: batch[key] for key in ("run_uid", "attempt_uid", "term", "generation")},
        "batch_sha256": batch["sha256"],
    }


class ElasticCreditJournal(AuditJournal):
    """Remember this DP worker's most recently written optimizer evidence for a checkpoint fence."""

    def __init__(self, directory, session, owner, *, restored_step):
        super().__init__(directory, session, owner)
        self.restored_step = restored_step
        self.last_optimizer = None

    def write(self, record):
        super().write(record)
        if record["kind"] == "optimizer":
            self.last_optimizer = {
                key: record[key]
                for key in (
                    "source",
                    "shipment",
                    "step",
                    "optimizer_step",
                    "rank",
                    "run_uid",
                    "attempt_uid",
                    "term",
                    "generation",
                    "branch_id",
                    "batch_sha256",
                )
            }

    def _check_cut(self, step, batch):
        if batch is None or self.last_optimizer is None or step != batch.get("step"):
            raise ValueError("No optimizer receipt for this checkpoint cut")
        fields = {"optimizer_step": step, **_elastic_batch_fields(batch)}
        if any(self.last_optimizer[key] != value for key, value in fields.items()):
            raise ValueError("Optimizer receipt differs from this checkpoint cut")

    def sync_checkpoint(self, step, batch):
        if self.last_optimizer is None and step == self.restored_step:
            # Recertifying an inherited cut creates no update in this trainer incarnation.
            return
        self._check_cut(step, batch)
        self.sync()

    def completed(self, step, batch):
        self._check_cut(step, batch)
        self.write({**self.last_optimizer, "kind": "completion"})


def trainer_audit_journal(output_dir: Path, dataloader, world, elastic=None):
    # The same source shipment can be replayed after a crash. Bind every writer to
    # this trainer invocation independently of the lifetime of its transport files.
    session = [uuid4().hex if world.is_master else None]
    dist.broadcast_object_list(session, src=0)
    if dataloader.dp_representative:
        args = (output_dir / "rollout_credit_audit", session[0], f"rank-{dataloader.dp_rank}")
        if elastic is not None:
            journal = ElasticCreditJournal(*args, restored_step=elastic.completed_step)
            elastic.credit_journal = journal
            return journal
        return AuditJournal(*args)
    return None


class PolicyCreditReceipt:
    """Built only by the rank reading each distinct DP shard, on the logical loss axes."""

    def __init__(self):
        self.identity: PackedAuditIdentity | None = None
        self.source_step: int | None = None
        self.roles: dict[str, dict] = {}
        self.untagged_rl = 0
        self.nonunit_rl = 0
        self.local_ce = 0
        self.local_ref_kl = 0

    def _role(self, owner):
        return self.roles.setdefault(
            owner,
            dict(id=owner, positive=0, negative=0, zero=0, adv_sum=0.0, truncated=0, token_crc32=0, adv_crc32=0),
        )

    def observe(self, batch):
        identity, source_step = batch.get("audit_identity"), batch.get("run_step")
        if identity is None or not identity.source or not identity.shipment or source_step is None:
            raise ValueError("Missing rollout credit identity on an audited policy microbatch")
        if self.identity is not None and (identity != self.identity or source_step != self.source_step):
            raise ValueError("A policy update mixed rollout credit shipments")
        self.identity, self.source_step = identity, source_step

        # These are the CPU copies used to construct the compute_loss operands.
        # Binary-prefix compression changes model inputs; both complete logical
        # branches (and their distinct signed advantages) reach this point.
        mask = batch["loss_mask"].view(-1)
        if batch["rl_weights"] is not None:
            weights = batch["rl_weights"].view(-1)
            mask = mask & (weights != 0)
            self.nonunit_rl += int((mask & (weights != 1)).sum())
        token_ids = batch["input_ids"].view(-1).numpy()
        advantages = batch["advantages"].view(-1)
        if batch["ce_weights"] is not None:
            self.local_ce += int(torch.count_nonzero(batch["ce_weights"]))
        if batch["ref_kl_weights"] is not None:
            self.local_ref_kl += int(torch.count_nonzero(batch["ref_kl_weights"]))

        for owner, count in (batch.get("credit_truncated") or {}).items():
            if not owner or count <= 0:
                raise ValueError("Invalid truncated rollout credit count")
            self._role(owner)["truncated"] += count
        judge_weights = batch.get("judge_loss_weights")
        sequence_ends = list(accumulate(batch["sequence_lengths"])) if judge_weights is not None else None
        accounted = 0
        end = 0
        for span in batch.get("credit_spans") or ():
            if not (end <= span.start < span.end <= mask.numel()) or not span.id:
                raise ValueError("Invalid packed rollout credit interval")
            end = span.end
            values = advantages[span.start : end][mask[span.start : end]]
            signed_sum = float(values.sum(dtype=torch.float64))
            if not isfinite(signed_sum):
                raise ValueError("Nonfinite eligible policy advantage")
            role = self._role(span.id)
            if sequence_ends is not None:
                sequence = bisect_right(sequence_ends, span.start)
                if span.end > sequence_ends[sequence]:
                    raise ValueError("Rollout credit interval crosses a policy sequence boundary")
                weight = judge_weights[sequence]
                if weight is not None:
                    role["judge_loss_weight"] = weight
            positive, negative = int((values > 0).sum()), int((values < 0).sum())
            role["positive"] += positive
            role["negative"] += negative
            zeros = values.numel() - positive - negative
            role["zero"] += zeros
            # Hash actual sampled tokens even when their policy component is disabled.
            # Boolean selection owns the advantage buffer, so canonicalizing -0 cannot
            # change a loss operand. Both codecs take contiguous little-endian bytes.
            tokens = np.ascontiguousarray(token_ids[span.start : end], dtype="<i8")
            value_bytes = np.ascontiguousarray(values.numpy(), dtype="<f4")
            if zeros:
                value_bytes[value_bytes == 0] = 0
            role["token_crc32"] = crc32(tokens, role["token_crc32"])
            role["adv_crc32"] = crc32(value_bytes, role["adv_crc32"])
            role["adv_sum"] += signed_sum
            accounted += values.numel()
        self.untagged_rl += int(mask.sum()) - accounted

    def commit(
        self,
        journal,
        *,
        optimizer_step,
        rank,
        world_size,
        cp_size,
        denominators,
        rl_stream_counts=None,
        elastic_batch=None,
        branch_id=None,
        optimizer_returned_ns=None,
    ):
        if self.identity is None:
            raise ValueError("Cannot certify an optimizer update without observed policy records")
        if self.source_step != optimizer_step:
            raise ValueError("Rollout credit shipment disagrees with the completed optimizer cursor")
        record = dict(
            kind="commit",
            source=self.identity.source,
            shipment=self.identity.shipment,
            step=self.source_step,
            optimizer_step=optimizer_step,
            rank=rank,
            world_size=world_size,
            cp_size=cp_size,
            denominators=list(denominators),
            roles=list(self.roles.values()),
            untagged_rl=self.untagged_rl,
            nonunit_rl=self.nonunit_rl,
            local_ce=self.local_ce,
            local_ref_kl=self.local_ref_kl,
        )
        if rl_stream_counts is not None:
            record["denominators_scope"] = "pooled RL, CE, ref_KL coverage counts, clamped to one"
            record["rl_stream_counts"] = dict(rl_stream_counts)
            record["rl_objective"] = "actor token mean + per-sequence weighted judge token mean"
        if optimizer_returned_ns is not None:
            record["optimizer_returned_ns"] = optimizer_returned_ns
        if elastic_batch is not None:
            if elastic_batch["step"] != self.source_step:
                raise ValueError("Rollout credit shipment disagrees with the completed canonical cursor")
            record.update(_elastic_batch_fields(elastic_batch), kind="optimizer")
            record["branch_id"] = branch_id or elastic_batch["attempt_uid"]
        journal.write(record)
