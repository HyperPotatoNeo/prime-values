import hashlib
import json

import pytest

from prime_rl.rollout_audit import AuditJournal, reconcile
from prime_rl.rollout_audit.__main__ import main


def role(turn, name, pos=0, neg=0, zero=0, truncated=0):
    return dict(
        id=f"g:0:{turn}",
        role=name,
        positive=pos,
        negative=neg,
        zero=zero,
        truncated=truncated,
        token_crc32=340 + turn,
        adv_crc32=700 + turn,
        adv_sum=(pos - neg) * 0.5,
    )


def records():
    identity = dict(run_uid="run", attempt_uid="attempt", branch_id="branch")
    roles = [role(0, "proposer", pos=3), role(1, "adversary", neg=2), role(2, "ally", truncated=2)]

    def arrival(slot, role_rows):
        q = 1 - slot
        for r in role_rows:
            r.update(
                sampled=r["positive"] + r["negative"] + r["zero"] + r["truncated"],
                reward=1 - q if r["role"] == "adversary" else q,
                eligible=True,
                resolved_siblings=2,
            )
        return dict(
            kind="arrival",
            group="g",
            slot=slot,
            dispatched=True,
            trainable=True,
            rewards=dict(proposer=q, ally=q, adversary=1 - q),
            turns=[{"role": r["role"], "sampled": r["sampled"]} for r in role_rows],
        )

    excluded = [dict(role(0, "proposer", neg=1), id="g:1:0")]
    source = [
        dict(kind="start", **identity),
        dict(kind="issue", group="g", slots=2),
        arrival(0, roles),
        arrival(1, excluded),
        dict(kind="cohort", group="g", slots=[0, 1], baseline="mean", advantage_mode="centered", train_critic=True),
        dict(kind="issue", group="in-progress", slots=1),
        dict(
            kind="shipment",
            step=7,
            shipment="send",
            episodes=[
                dict(group="g", slot=0, roles=roles, drop=None),
                dict(group="g", slot=1, roles=excluded, drop="repetition"),
            ],
        ),
    ]
    common = dict(
        kind="optimizer",
        source="src",
        shipment="send",
        step=7,
        optimizer_step=7,
        world_size=2,
        cp_size=2,
        denominators=[10, 1, 1],
        nonunit_rl=0,
        term=1,
        generation=3,
        batch_sha256="a" * 64,
        **identity,
    )
    commits = [
        dict(common, rank=0, roles=[roles[0].copy()], local_ce=0),
        dict(common, rank=1, roles=[r.copy() for r in roles[1:]], local_ce=0),
        dict(common, kind="completion", rank=0),
    ]
    return (
        [dict(r, session="src", schema_version=1) for r in source],
        [dict(r, session="tr", schema_version=1) for r in commits],
    )


def check(source, commits, **kwargs):
    return reconcile(source, commits, source_session="src", trainer_session="tr", **kwargs)


def test_complete_dp_shards_report_logical_tokens_and_leave_unfinished_sibling_pending():
    source, commits = records()
    result = check(source, commits, require_steps=[7])
    assert result.errors == [] and result.pending == {"siblings": 1, "shipments": []}
    assert result.updates[0]["rl_tokens"] == 5 and result.updates[0]["truncated_tokens"] == 2
    assert result.updates[0]["denominator"] == [10, 1, 1]
    unfinished = check(source, [])
    assert unfinished.as_dict()["status"] == "pending" and unfinished.pending["shipments"] == [7]
    assert [e["code"] for e in check(source, [], require_steps=[7]).errors] == ["missing_commit"]


def test_duplicate_sibling_missing_arrival_and_duplicate_packed_owner():
    source, commits = records()
    source[3] = source[2].copy()
    commits[1]["roles"].append(commits[0]["roles"][0])
    codes = {e["code"] for e in check(source, commits).errors}
    assert {"duplicate_sibling", "missing_arrival", "duplicate_role"} <= codes


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("mask", "wrong_role_credit"),
        ("tokens", "wrong_turn_content"),
        ("order", "wrong_turn_content"),
        ("weight", "nonunit_duel_weight"),
        ("route", "unexpected_duel_loss_route"),
        ("sign", "wrong_role_credit"),
        ("magnitude", "wrong_advantage_sum"),
        ("lost_clip", "missing_role"),
        ("wrong_clip", "wrong_truncation"),
        ("drop", "ineligible_consumed"),
        ("unowned", "unattributed_rl_tokens"),
        ("scale", "wrong_denominator"),
    ],
)
def test_corrupt_policy_operands(change, code):
    source, commits = records()
    actual = commits[1]["roles"]
    if change == "mask":
        actual[0]["negative"] -= 1
    elif change == "tokens":
        actual[0]["token_crc32"] ^= 1
    elif change == "order":
        actual[0]["adv_crc32"] ^= 1
    elif change == "weight":
        commits[0]["nonunit_rl"] = 1
    elif change == "route":
        commits[0]["local_ref_kl"] = 1
    elif change == "sign":
        actual[0].update(positive=2, negative=0, adv_sum=1.0)
    elif change == "magnitude":
        actual[0]["adv_sum"] = -0.75
    elif change == "lost_clip":
        actual.pop()
    elif change == "wrong_clip":
        actual[1]["truncated"] -= 1
    elif change == "drop":
        actual.append(source[-1]["episodes"][1]["roles"][0].copy())
    elif change == "unowned":
        commits[1]["untagged_rl"] = 2
    elif change == "scale":
        for row in commits:
            row["denominators"] = [5, 2, 1]
    assert code in [e["code"] for e in check(source, commits).errors]


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("session", "previous-process", "stale_session"),
        ("source", "previous-source", "stale_shipment"),
        ("shipment", "previous-send", "stale_shipment"),
        ("attempt_uid", "old", "stale_attempt"),
        ("generation", 2, "conflicting_rank_receipts"),
        ("batch_sha256", "b" * 64, "conflicting_rank_receipts"),
        ("rank", 0, "duplicate_or_foreign_rank"),
    ],
)
def test_stale_resume_or_duplicate_shard_cannot_complete_current_update(field, value, code):
    source, commits = records()
    commits[1][field] = value
    codes = {e["code"] for e in check(source, commits, require_steps=[7]).errors}
    assert code in codes
    if field in {"rank", "session", "shipment", "source"}:
        assert "incomplete_rank_set" in codes
    assert check(source, records()[1], generation=2).errors[0]["code"] == "stale_generation"


def test_rank_partition_is_required_in_production():
    source, commits = records()
    union = dict(commits[0], kind="committed_union", roles=commits[0]["roles"] + commits[1]["roles"], local_ce=0)
    assert check(source, [union], allow_archived_union=True).errors == []
    assert check(source, [union]).errors[0]["code"] == "invalid_trainer_record"


def test_checkpoint_reference_and_incarnation_selection(tmp_path, capsys):
    source, commits = records()
    for name, session, owner, rows in [
        ("src", "src", "source", source),
        ("tr", "tr", "rank-0", [commits[0], commits[2]]),
        ("tr", "tr", "rank-1", [commits[1]]),
    ]:
        log = AuditJournal(tmp_path / name, session, owner)
        for row in rows:
            log.write(row)
        log.close()
    args = ["--source", str(tmp_path / "src"), "--trainer", str(tmp_path / "tr"), "--require-step", "7"]
    batch = {k: commits[0][k] for k in ("run_uid", "attempt_uid", "term", "generation", "step")}
    batch["sha256"] = commits[0]["batch_sha256"]
    manifest = tmp_path / "elastic_manifest.json"

    def save():
        data = json.dumps(dict(schema_version=1, step=7, next_step=8, identity=batch, consumed_batch=batch)).encode()
        manifest.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    digest = save()
    selected = args + ["--checkpoint-manifest", str(manifest), "--checkpoint-sha256"]
    assert main(selected + [digest]) == 0
    assert json.loads(capsys.readouterr().out)["checkpoint"]["step"] == 7
    batch["sha256"] = "c" * 64
    new_digest = save()
    assert main(selected + [digest]) == 1
    assert "digest mismatch" in capsys.readouterr().out
    assert main(selected + [new_digest]) == 1
    assert "checkpoint_mismatch" in capsys.readouterr().out
    AuditJournal(tmp_path / "tr", "old", "rank-0").close()
    assert main(args) == 1 and "Select its session" in capsys.readouterr().out
    assert main(args + ["--trainer-session", "tr"]) == 0
    with pytest.raises(FileExistsError):
        AuditJournal(tmp_path / "tr", "tr", "rank-0")
    with (tmp_path / "tr" / "tr" / "rank-0.jsonl").open("a") as stream:
        stream.write('{"kind"')
    assert main(args + ["--trainer-session", "tr"]) == 0
    assert "incomplete_journals" in capsys.readouterr().out
    assert main(args[:4] + ["--trainer-session", "tr"]) == 2
    assert main(args + ["--trainer-session", "tr", "--require-closed"]) == 1
    with (tmp_path / "tr" / "tr" / "rank-0.jsonl").open("a") as stream:
        stream.write("\n")
    assert main(args + ["--trainer-session", "tr"]) == 1
    assert "invalid audit record" in capsys.readouterr().out


def next_step(step):
    source, commits = records()
    group = str(step)
    for row in source[1:]:
        if "group" in row:
            row["group"] = group if row["group"] == "g" else f"pending-{group}"
        for episode in row.get("episodes", []):
            episode["group"] = group
            for turn in episode["roles"]:
                turn["id"] = turn["id"].replace("g:", group + ":")
    for row in [source[-1], *commits]:
        row.update(step=step, shipment=f"send-{step}")
    for row in commits:
        row["optimizer_step"] = step
        for turn in row.get("roles", []):
            turn["id"] = turn["id"].replace("g:", group + ":")
    return source[1:], commits


@pytest.mark.parametrize("elastic", [False, True])
def test_cli_checks_optimizer_order_within_each_selected_rank_journal(tmp_path, capsys, elastic):
    source, first = records()
    more, second = next_step(8)
    if not elastic:
        source[0] = dict(kind="start")
    journal = AuditJournal(tmp_path / "src", "src", "source")
    for row in source + more:
        journal.write(row)
    journal.close()
    for rank in range(2):
        journal = AuditJournal(tmp_path / "tr", "tr", f"rank-{rank}")
        for row in first + second:
            if row["rank"] != rank or (not elastic and row["kind"] == "completion"):
                continue
            if not elastic:
                identity = ("run_uid", "attempt_uid", "branch_id", "generation", "term", "batch_sha256")
                row = {**{k: v for k, v in row.items() if k not in identity}, "kind": "commit"}
            journal.write(row)
        journal.close()

    args = ["--source", str(tmp_path / "src"), "--trainer", str(tmp_path / "tr")]
    assert main(args) == 0
    assert [update["step"] for update in json.loads(capsys.readouterr().out)["updates"]] == [7, 8]
    rank_one = tmp_path / "tr/tr/rank-1.jsonl"
    lines = rank_one.read_bytes().splitlines(keepends=True)
    assert len(lines) == 2
    rank_one.write_bytes(lines[1] + lines[0])
    for selection in ([], ["--require-step", "7", "--require-step", "8"]):
        assert main(args + selection) == 1
        assert json.loads(capsys.readouterr().out)["errors"] == [
            dict(code="reused_or_reversed_optimizer_step", rank=1, after=8, actual=7)
        ]
    assert main(args + ["--require-step", "8"]) == 0
    assert [update["step"] for update in json.loads(capsys.readouterr().out)["updates"]] == [8]


def test_archive_unions_have_no_rank_writer_order():
    source, first = records()
    more, second = next_step(8)
    unions = []
    for rank_zero, rank_one, _ in (second, first):
        union = dict(rank_zero, kind="committed_union", roles=rank_zero["roles"] + rank_one["roles"])
        del union["rank"]
        unions.append(union)
    result = check(source + more, unions, allow_archived_union=True)
    assert result.as_dict()["status"] == "ok"
    assert [(row["step"], row["evidence"]) for row in result.updates] == [(7, "archived_union"), (8, "archived_union")]
    for mixed in ([unions[1], *first], [*first, unions[1]]):
        assert check(source, mixed, allow_archived_union=True).as_dict()["status"] == "invalid"
    unions[1]["optimizer_step"] = 8
    assert "wrong_optimizer_step" in {e["code"] for e in check(source, unions[1:], allow_archived_union=True).errors}


def test_missing_entire_later_shipment_remains_pending():
    source, commits = records()
    more, _ = next_step(8)
    result = check(source + more, commits)
    assert result.as_dict()["status"] == "pending" and result.pending["shipments"] == [8]


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_launcher_propagates_opt_in_and_true_packer_limit_for_both_engines(backend):
    from prime_rl.configs.rl import RLConfig

    def config(**shared):
        return RLConfig.model_validate(
            dict(
                trainer={"model": {"seq_len": 4096}},
                orchestrator={
                    "seq_len": 2048,
                    "batch_size": 2,
                    "group_size": 2,
                    "max_inflight_rollouts": 2,
                    "train": {
                        "env": [
                            {"name": "duel", "env": {"taskset": {"id": "reverse-text"}}, "algo": {"type": "duel_rl"}}
                        ]
                    },
                },
                inference={"backend": backend},
                weight_broadcast={"type": "nccl"},
                deployment={"type": "single_node", "num_train_gpus": 1, "num_infer_gpus": 2},
                **shared,
            )
        )

    disabled = config()
    assert all(
        "rollout_credit_audit" not in scope.model_dump()
        for scope in (disabled, disabled.trainer, disabled.orchestrator)
    )
    enabled = config(rollout_credit_audit=True)
    with pytest.raises(ValueError, match="one policy run"):
        config(rollout_credit_audit=True, bench=True)
    assert enabled.trainer.rollout_credit_audit and enabled.orchestrator.rollout_credit_audit
    assert enabled.orchestrator.rollout_credit_audit_seq_len == 4096
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.trainer import TrainerConfig

    assert OrchestratorConfig.model_validate(enabled.orchestrator.model_dump()).rollout_credit_audit_seq_len == 4096
    assert TrainerConfig.model_validate(enabled.trainer.model_dump()).rollout_credit_audit


@pytest.mark.parametrize(
    "field,value", [("baseline", "unknown"), ("advantage_mode", "unknown"), ("train_critic", "false")]
)
def test_unknown_cohort_semantics_cannot_certify_credit(field, value):
    source, commits = records()
    next(row for row in source if row["kind"] == "cohort")[field] = value
    assert check(source, commits).as_dict()["status"] == "invalid"


def test_closed_source_requires_every_issued_slot_and_unique_trace():
    source, commits = records()
    src = dict(schema_version=1, session="src")
    source[2]["trace"] = source[3]["trace"] = "same-result"
    result = check(source + [dict(src, kind="end")], commits)
    assert {"missing_disposition", "duplicate_trace"} == {error["code"] for error in result.errors}
    source[3]["trace"] = "different-result"
    assert "missing_source_end" in {e["code"] for e in check(source, commits, require_closed=True).errors}
    source.extend([dict(src, kind="drop", group="in-progress", slot=0, reason="cancelled"), dict(src, kind="end")])
    assert check(source, commits, require_closed=True).as_dict()["status"] == "ok"


def test_fixed_trainer_cannot_commit_a_previous_source_step():
    source, commits = records()
    source[0] = dict(kind="start", schema_version=1, session="src")
    commits.pop()
    for record in commits:
        record["kind"] = "commit"
        record["optimizer_step"] = 8
    assert "wrong_optimizer_step" in {e["code"] for e in check(source, commits).errors}


def test_retained_source_checks_only_requested_generation_window():
    source, commits = records()
    more, _ = next_step(8)
    source.extend(more)
    assert check(source, commits).as_dict()["status"] == "pending"
    assert check(source, commits, require_steps=[7]).as_dict()["status"] == "ok"
    assert "missing_commit" in {e["code"] for e in check(source, commits, require_steps=[8]).errors}


def test_group_spanning_shipments_keeps_cohort_and_checks_unselected_source():
    source, commits = records()
    first = source[-1]
    sibling = first["episodes"].pop()
    sibling["drop"] = None
    source.append(dict(first, step=8, shipment="next", episodes=[sibling]))
    later = [dict(r, step=8, optimizer_step=8, shipment="next", denominators=[2, 1, 1]) for r in commits]
    later[0]["roles"] = [sibling["roles"][0].copy()]
    later[1]["roles"] = []
    # One rank's journal may be read entirely before another rank's.
    trainer_rows = [commits[1], later[1], commits[0], commits[2], later[0], later[2]]
    full = check(source, trainer_rows).as_dict()
    selected = check(source, trainer_rows, require_steps=[8]).as_dict()
    assert full["status"] == selected["status"] == "ok"
    assert selected["updates"] == [full["updates"][1]]
    assert selected["updates"][0]["rl_tokens"] == 1

    first["episodes"][0]["roles"][0]["adv_sum"] = 0.0
    bad_source = check(source, trainer_rows, require_steps=[8])
    assert bad_source.errors == [{"code": "wrong_expected_advantage", "id": "g:0:0"}]


def test_closed_group_keeps_duplicate_history_across_later_groups():
    source, commits = records()
    source[2]["trace"] = "trace-from-shipped-group"
    stamp = dict(schema_version=1, session="src")
    source.extend(
        [
            dict(stamp, kind="drop", group="in-progress", slot=0, reason="cancelled"),
            dict(stamp, kind="cohort", group="in-progress", slots=[]),
        ]
    )
    assert check(source + [dict(stamp, kind="end")], commits, require_closed=True).as_dict()["status"] == "ok"

    source.extend(
        [
            source[2],
            dict(source[2], group="in-progress"),
            dict(stamp, kind="drop", group="g", slot=0, reason="late"),
            source[4],
        ]
    )
    assert {e["code"] for e in check(source, commits, require_steps=[7]).errors} == {
        "arrival_after_disposition",
        "duplicate_sibling",
        "duplicate_trace",
        "duplicate_disposition",
        "invalid_source_record",
    }


def test_invalid_dispositions_do_not_close_a_group_before_its_shipment():
    source, commits = records()
    source[1]["slots"] = 3
    drop = dict(source[0], kind="drop", group="g", slot=2, reason="cancelled")
    source[4:4] = [drop]
    source[-1:-1] = [drop, dict(drop, slot=3), dict(drop, group="unissued", slot=0)]
    result = check(source, commits, require_steps=[7])
    assert result.errors == [
        {"code": "duplicate_disposition", "group": "g", "slot": 2},
        {"code": "unissued_sibling", "group": "g", "slot": 3},
        {"code": "unissued_sibling", "group": "unissued", "slot": 0},
    ]
    assert result.pending == {"siblings": 1, "shipments": []}
    assert result.updates[0]["rl_tokens"] == 5


@pytest.mark.parametrize("within_shipment", [False, True])
def test_zero_advantage_drop_rejects_nonzero_signal_before_truncation(within_shipment):
    source, commits = records()
    sibling = source[-1]["episodes"][1]
    sibling["roles"][0].update(negative=0, truncated=1, adv_sum=0.0)
    sibling.update(drop="zero_advantage", nonzero_before_truncation=True)
    if not within_shipment:
        source[-1]["episodes"].pop()
        source.append(dict(source[0], **sibling, kind="drop", reason="zero_advantage"))
    assert check(source, commits, require_steps=[7]).errors == [
        {"code": "incorrect_zero_advantage_drop", "group": "g", "slot": 1}
    ]


def test_interior_missing_update_fails_the_full_session():
    source, commits = records()
    more, empty = next_step(9)
    source.extend(more)
    assert "missing_optimizer_interval" in {e["code"] for e in check(source, commits + empty).errors}
    assert not check(source, commits + empty, require_steps=[7, 9]).errors


def test_source_grades_and_turns_must_agree_with_real_arrivals():
    source, commits = records()
    source[2]["rewards"]["proposer"] = None
    source[-1]["episodes"][0]["roles"].pop()
    commits[1]["roles"].pop()
    codes = {e["code"] for e in check(source, commits).errors}
    assert {"wrong_source_turns", "wrong_role_eligibility", "wrong_expected_policy_membership"} <= codes


def test_settled_sibling_cannot_contribute_to_a_later_cohort():
    source, commits = records()
    group = "in-progress"
    source.extend(
        [
            dict(source[2], group=group),
            dict(source[0], kind="drop", group=group, slot=0, reason="no_samples"),
            dict(source[4], group=group, slots=[0]),
        ]
    )
    assert "invalid_cohort_member" in {error["code"] for error in check(source, commits, require_steps=[7]).errors}


def test_cancelled_or_empty_shipment_cannot_certify_an_optimizer_step():
    source, commits = records()
    source[2]["reward_exclude"] = True
    assert "ineligible_shipment" in {e["code"] for e in check(source, commits).errors}
    del source[2]["reward_exclude"]
    source[2].update(dispatched=False, error="cancelled")
    codes = {e["code"] for e in check(source, commits).errors}
    assert {"invalid_cohort_member", "ineligible_shipment"} <= codes
    source[-1]["episodes"] = []
    assert "empty_shipment" in {e["code"] for e in check(source, commits).errors}


def test_partially_written_last_shard_is_pending_until_requested():
    source, commits = records()
    partial = check(source, commits[:1])
    assert not partial.errors and partial.as_dict()["status"] == "pending"
    assert partial.pending["ranks"][7] == {"received": [0], "world_size": 2}
    assert "incomplete_rank_set" in {e["code"] for e in check(source, commits[:1], require_steps=[7]).errors}


def test_corrupt_world_size_does_not_allocate_missing_rank_ids():
    source, commits = records()
    commits[0]["world_size"] = 10**12
    result = check(source, commits[:1], require_steps=[7])
    assert {"incomplete_rank_set", "missing_commit"} == {e["code"] for e in result.errors}


def test_corrupt_group_size_reports_missing_dispositions_with_bounded_detail():
    source, commits = records()
    source[5]["slots"] = 10**12
    source.extend([dict(source[0], kind="cohort", group="in-progress", slots=[]), dict(source[0], kind="end")])
    errors = check(source, commits).errors
    assert errors[-2:] == [
        {"code": "premature_cohort", "group": "in-progress", "more_missing_slots": True},
        {
            "code": "missing_disposition",
            "group": "in-progress",
            "slots": list(range(128)),
            "more_missing_slots": True,
        },
    ]


def test_elastic_optimizer_needs_cursor_or_checkpoint_to_certify_step():
    source, commits = records()
    marker = commits.pop()
    crash = check(source, commits)
    assert crash.as_dict()["status"] == "pending" and crash.pending["elastic_completion"] == [7]
    assert "missing_commit" in {e["code"] for e in check(source, commits, require_steps=[7]).errors}
    checkpoint = dict(
        step=7, receipt={k: marker[k] for k in ("run_uid", "attempt_uid", "term", "generation", "batch_sha256")}
    )
    assert check(source, commits, checkpoint=checkpoint).as_dict()["status"] == "ok"
    assert "stale_completion" in {e["code"] for e in check(source, commits + [dict(marker, generation=2)]).errors}


def test_elastic_completion_follows_its_own_optimizer():
    source, first = records()
    more, second = next_step(8)
    early = check(source, [first[2], *first[:2]])
    assert early.errors == [dict(code="out_of_order_completion", step=7, preceding_optimizer=None)]
    late = check(source + more, first[:2] + second[:2] + [first[2], second[2]])
    assert late.errors == [dict(code="out_of_order_completion", step=7, preceding_optimizer=8)]


def test_late_sibling_cannot_validate_a_premature_cohort():
    source, commits = records()
    source[1]["slots"] = 3
    source.append(dict(source[2], slot=2))
    source.append(dict(kind="drop", group="g", slot=2, reason="late", schema_version=1, session="src"))
    assert "premature_cohort" in {e["code"] for e in check(source, commits, require_steps=[7]).errors}
