import asyncio
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from nemotron_rl import judges as module


class Raw:
    def __init__(self, text, finish_reason="stop"):
        self.choices = [SimpleNamespace(text=text, finish_reason=finish_reason)]
        self.output_text = text

    def model_dump(self, mode):
        return {"choices": [vars(c) for c in self.choices], "output_text": self.output_text}


class Reply(Raw):
    """A completed Responses API reply with the raw status/output fields the SDK dumps."""

    def __init__(self, text):
        super().__init__(text)
        self.choices = []

    def model_dump(self, mode):
        message = dict(
            type="message",
            id="msg_test",
            role="assistant",
            status="completed",
            content=[dict(type="output_text", text=self.output_text, annotations=[])],
        )
        return dict(
            id="resp_test",
            object="response",
            status="completed",
            error=None,
            incomplete_details=None,
            output=[message],
        )


class Client:
    def __init__(self, texts):
        self.texts = iter(texts)
        self.calls = []
        self.completions = self
        self.responses = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        item = next(self.texts)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, Raw) else Raw(item)


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages)


GOOD = '</think>{"verdict":"correct","material_errors":[],"rationale":"valid"}<|im_end|>'
BAD = '</think>{"verdict":"incorrect","material_errors":["gap"],"rationale":"invalid"}<|im_end|>'
# Final JSON whose string holds unescaped LaTeX backslashes (\( \s \l \) are invalid JSON escapes).
LATEX = r'{"verdict":"correct","material_errors":[],"rationale":"By \(\sum_i a_i \le n\) the bound holds."}'


class JournalTests(unittest.IsolatedAsyncioTestCase):
    def archived_qwen(self, directory, texts):
        client = Client(texts)
        judge = module.Judge(
            role="qwen", client=client, root=directory, rubric="r", tokenizer=Tokenizer(), verdict_format="tag"
        )
        root = Path(directory) / hashlib.sha256(b"id").hexdigest() / "qwen"
        root.mkdir(parents=True)
        spec = dict(
            role="qwen",
            model="Qwen/Qwen3.5-4B",
            rubric="r",
            payload=module.legacy_payload("p", "f"),
            budget=65536,
            verdict_format="tag",
        )
        (root / "input.json").write_text(json.dumps(spec))
        return root, client, judge

    async def test_archived_completed_tag_result_replays_after_all_original_fields_match(self):
        with tempfile.TemporaryDirectory() as d:
            root, client, judge = self.archived_qwen(d, [])
            record = dict(score=0, status="resolved", samples=2, elapsed_seconds=17)
            (root / "result.json").write_text(json.dumps(record))
            original = (root / "input.json").read_bytes()
            self.assertEqual(await judge.judge("id", "p", "f"), record)
            judge.judge_profile = module.JudgeProfile.PROOF_VALIDITY_V2
            self.assertEqual(await judge.judge("id", "p", "f"), record)
            judge.judge_profile = module.JudgeProfile.LEGACY
            for field in json.loads(original):
                changed = {**json.loads(original), field: "changed"}
                (root / "input.json").write_text(json.dumps(changed))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "different input/config"):
                    await judge.judge("id", "p", "f")
            self.assertEqual(client.calls, [])

    async def test_original_proof_profile_replays_paired_journals_and_preserves_sol_uncertainty(self):
        with tempfile.TemporaryDirectory() as d:
            qroot, qclient, qwen = self.archived_qwen(d, [])
            qwen.judge_profile = module.JudgeProfile.PROOF_VALIDITY_V2
            sol_client = Client(['{"verdict":"uncertain","rationale":"undecided","material_errors":[]}'])
            sol = module.Judge(
                role="sol",
                client=sol_client,
                root=d,
                rubric="s",
                judge_profile="proof_validity_v2",
                reasoning_effort="high",
            )
            sroot = qroot.parent / "sol"
            sroot.mkdir()
            spec = dict(
                role="sol",
                model=sol.model,
                rubric="s",
                payload=module.legacy_payload("p", "f"),
                budget=65536,
                verdict_format="json",
            )
            before = json.dumps(spec)
            (sroot / "input.json").write_text(before)
            qresult = {"score": 1, "status": "resolved", "samples": 1}
            sresult = {"score": 0, "status": "resolved", "samples": 1}
            (qroot / "result.json").write_text(json.dumps(qresult))
            (sroot / "result.json").write_text(json.dumps(sresult))
            pair = await asyncio.gather(qwen.judge("id", "p", "f"), sol.judge("id", "p", "f"))
            self.assertEqual(pair, [qresult, sresult])
            self.assertFalse(qclient.calls or sol_client.calls)
            with self.assertRaisesRegex(ValueError, "different input"):
                await sol.judge("id", "p", "changed proof")
            (sroot / "result.json").unlink()
            resumed = await sol.judge("id", "p", "f")
            self.assertEqual((resumed["status"], resumed["score"]), ("unresolved_verdict", None))
            self.assertEqual(len(sol_client.calls), 1)
            self.assertEqual((sroot / "input.json").read_text(), before)

    async def test_fresh_qwen_retries_four_complete_verdict_conversations(self):
        with tempfile.TemporaryDirectory() as directory:
            client = Client(["unfinished"] * 8)
            judge = module.Judge(
                role="qwen", client=client, root=directory, rubric="r", tokenizer=Tokenizer(), verdict_format="tag"
            )
            result = await judge.judge("id", "p", "f")
            self.assertEqual((result["status"], result["samples"], result["followups"]), ("unresolved_verdict", 4, 4))
            self.assertEqual([c["max_tokens"] for c in client.calls], [65536, 2048] * 4)
            self.assertEqual(len({c["seed"] for c in client.calls}), 8)

    async def test_interrupted_historical_tag_keeps_four_initial_seeds_parser_and_retry_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root, client, judge = self.archived_qwen(
                d,
                [
                    "</think><verdict>uncertain</verdict>",
                    "unfinished",
                    Raw("</think><verdict>correct</verdict><|im_end|>", "length"),
                ],
            )
            original = (root / "input.json").read_bytes()
            # First request completed before the crash, with no usable verdict.
            (root / "sample-0-attempt-0-outcome.json").write_text(json.dumps({"verdict": None}))
            # The next transport request is in flight; never issue a replacement.
            interrupted = root / "sample-1-attempt-0-intent.json"
            interrupted.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
                await judge.judge("id", "p", "f")
            self.assertEqual(client.calls, [])
            # An operator reconciles the in-flight request as a transient failure.
            (root / "sample-1-attempt-0-outcome.json").write_text(
                json.dumps(
                    {
                        "error": "APITimeoutError",
                        "transient": True,
                        "retry_delay_seconds": 0,
                    }
                )
            )
            result = await judge.judge("id", "p", "f")
            self.assertEqual((result["score"], result["samples"], result.get("followups", 0)), (1, 4, 0))
            self.assertEqual([c["seed"] for c in client.calls], [module.request_seed("id", i) for i in [1, 2, 3]])
            self.assertTrue(all(c["max_tokens"] == 65536 for c in client.calls))
            self.assertFalse(list(root.glob("*-final-*")))
            self.assertEqual((root / "input.json").read_bytes(), original)

    async def test_sol_wire_request_disables_cache_and_replays_verdict(self):
        import httpx
        from openai import AsyncOpenAI

        requests = []
        text = LATEX
        self.assertEqual(module.parse_verdict(text), (None, "missing_final_json"))

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "id": "resp_test",
                    "object": "response",
                    "created_at": 0,
                    "model": "fixture-judge",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_test",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": text, "annotations": []}],
                        }
                    ],
                },
            )

        with tempfile.TemporaryDirectory() as d:
            async with AsyncOpenAI(
                api_key="test-only",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            ) as client:
                judge = module.Judge(role="sol", client=client, root=d, rubric="rubric")
                result = await judge.judge("trace", "problem", "final")
                self.assertEqual(result["score"], 1)
                self.assertEqual(result["status"], "resolved")
                self.assertEqual(await judge.judge("trace", "problem", "final"), result)
            self.assertEqual(len(requests), 1)
            self.assertEqual(
                requests[0],
                {
                    "model": "fixture-judge",
                    "input": [
                        {"role": "system", "content": "rubric"},
                        {
                            "role": "user",
                            "content": json.dumps(dict(problem="problem", submitted_final="final")),
                        },
                    ],
                    "reasoning": {"effort": "medium"},
                    "max_output_tokens": 65536,
                    "service_tier": "default",
                    "store": False,
                    "prompt_cache_options": {"mode": "explicit"},
                },
            )
            intent = next(Path(d).glob("*/sol/sample-0-attempt-0-intent.json"))
            self.assertEqual(json.loads(intent.read_text()), requests[0])

    async def test_selected_effort_reaches_wire_and_binds_journal_while_high_replays_legacy(self):
        reply = '{"verdict":"correct","material_errors":[],"rationale":"ok"}'

        def sol(client, root, **effort):
            return module.Judge(role="sol", client=client, root=root, rubric="r", **effort)

        with tempfile.TemporaryDirectory() as d:
            legacy_root, medium_root = Path(d) / "legacy", Path(d) / "medium"
            # A journal written before effort was selectable: high on the wire, no field in input.json.
            legacy = Client([Reply(reply)])
            first = await sol(legacy, legacy_root, reasoning_effort="high").judge("id", "p", "f")
            self.assertNotIn("reasoning_effort", json.loads(next(legacy_root.glob("*/sol/input.json")).read_text()))
            self.assertEqual(legacy.calls[0]["reasoning"], {"effort": "high"})
            explicit_high = sol(Client([]), legacy_root, reasoning_effort="high")
            self.assertEqual(await explicit_high.judge("id", "p", "f"), first)
            # A different effort can never adopt the high journal's verdict.
            with self.assertRaisesRegex(ValueError, "different input"):
                await sol(Client([]), legacy_root).judge("id", "p", "f")

            medium = Client([Reply(reply)])
            judge = sol(medium, medium_root)
            result = await judge.judge("id", "p", "f")
            self.assertEqual(result["score"], 1)
            expected = module.sol_request("fixture-judge", "r", judge.render_payload("p", "f"), 65536)
            self.assertEqual(medium.calls, [expected])
            self.assertEqual(expected["reasoning"], {"effort": "medium"})
            intent = next(medium_root.glob("*/sol/sample-0-attempt-0-intent.json"))
            self.assertEqual(json.loads(intent.read_text()), expected)
            recorded = json.loads(next(medium_root.glob("*/sol/input.json")).read_text())
            self.assertEqual(recorded["reasoning_effort"], "medium")
            self.assertEqual(await judge.judge("id", "p", "f"), result)
            with self.assertRaisesRegex(ValueError, "different input"):
                await sol(Client([]), medium_root, reasoning_effort="high").judge("id", "p", "f")
            self.assertEqual(len(medium.calls), 1)

            for bad in (dict(role="sol", reasoning_effort="extreme"), dict(role="qwen", reasoning_effort="medium")):
                with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                    module.Judge(client=None, root=d, rubric="r", **bad)

    async def test_qwen_json_and_tag_keep_strict_original_readers(self):
        def forbidden(text):
            raise AssertionError("Qwen must not use the Sol verdict reader")

        json_text = "</think>" + LATEX + "<|im_end|>"
        tag_text = r"</think>By \(\sum_i a_i \le n\) the bound holds.<verdict>correct</verdict><|im_end|>"
        with tempfile.TemporaryDirectory() as d, patch.object(module, "parse_sol_verdict", forbidden):
            qwen_json = Client([json_text] * 4)
            judge = module.Judge(role="qwen", client=qwen_json, root=d, rubric="r", tokenizer=Tokenizer())
            await judge.judge("json", "p", "f")
            outcome = json.loads(next(Path(d).glob("*/qwen/sample-0-attempt-0-outcome.json")).read_text())
            strict = module.parse_verdict(module.qwen_verdict.completion_text(json_text).partition("</think>")[2])
            self.assertEqual((outcome["verdict"], outcome["parse_error"]), strict)

        with tempfile.TemporaryDirectory() as d, patch.object(module, "parse_sol_verdict", forbidden):
            qwen_tag = Client([tag_text] * 8)
            judge = module.Judge(
                role="qwen", client=qwen_tag, root=d, rubric="r", tokenizer=Tokenizer(), verdict_format="tag"
            )
            await judge.judge("tag", "p", "f")
            outcome = json.loads(next(Path(d).glob("*/qwen/sample-0-attempt-0-outcome.json")).read_text())
            strict = module.qwen_verdict.read_tag(tag_text, "stop", followup=False)
            self.assertEqual((outcome["verdict"], outcome["parse_error"]), strict)

    async def test_retry_format_but_not_reject_and_replay_without_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            client = Client(["malformed", BAD, GOOD])
            judge = module.Judge(role="qwen", client=client, root=d, rubric="rubric", tokenizer=Tokenizer())
            result = await judge.judge("trace", "problem", "final")
            self.assertEqual(
                {k: result[k] for k in ("score", "status", "samples")}, dict(score=0, status="resolved", samples=2)
            )
            self.assertEqual(len(client.calls), 2)
            self.assertNotEqual(client.calls[0]["seed"], client.calls[1]["seed"])
            self.assertEqual(await judge.judge("trace", "problem", "final"), result)
            self.assertEqual(len(client.calls), 2)
            with self.assertRaises(ValueError):
                await judge.judge("trace", "changed", "final")

    async def test_four_total_samples_and_sol_never_resamples(self):
        with tempfile.TemporaryDirectory() as d:
            client = Client(["malformed"] * 4)
            result = await module.Judge(role="qwen", client=client, root=d, rubric="r", tokenizer=Tokenizer()).judge(
                "id", "p", "f"
            )
            self.assertEqual(result["samples"], 4)
            self.assertIsNone(result["score"])
            sol = Client(["malformed"])
            result = await module.Judge(role="sol", client=sol, root=d, rubric="r").judge("id", "p", "f")
            self.assertEqual(result["samples"], 1)
            self.assertEqual(len(sol.calls), 1)
            self.assertNotIn("temperature", sol.calls[0])

    async def test_transport_budget_retry_after_and_replay(self):
        error = RuntimeError("temporary")
        error.status_code = 429
        error.response = SimpleNamespace(headers={"retry-after": "7"})
        with tempfile.TemporaryDirectory() as d, patch.object(module.asyncio, "sleep", new_callable=AsyncMock) as sleep:
            client = Client([error] * 3)
            judge = module.Judge(role="qwen", client=client, root=d, rubric="r", tokenizer=Tokenizer())
            result = await judge.judge("trace", "p", "f")
            self.assertEqual(result["status"], "transport_exhausted")
            self.assertEqual(len(client.calls), 3)
            self.assertEqual(client.calls[0], client.calls[2])
            self.assertEqual([c.args for c in sleep.call_args_list], [(7.0,), (7.0,)])
            self.assertEqual(await judge.judge("trace", "p", "f"), result)
            self.assertEqual(len(client.calls), 3)

    async def test_oracle_permanent_api_failure_once_transient_three_attempts_unresolved_and_replay(self):
        import httpx
        from openai import AsyncOpenAI

        # (status, provider error body, HTTP calls): permanent failures are journaled once.
        cases = [
            (401, dict(message="bad key", type="invalid_request_error", code="invalid_api_key"), 1),
            (403, dict(message="forbidden", type="invalid_request_error", code=None), 1),
            (429, dict(message="quota", type="insufficient_quota", code="insufficient_quota"), 1),
            (429, dict(message="slow down", type="requests", code="rate_limit_exceeded"), 3),
            (503, dict(message="overloaded", type="server_error", code=None), 3),
        ]
        for status, body, calls in cases:
            requests = []

            def respond(request, status=status, body=body):
                requests.append(json.loads(request.content))
                return httpx.Response(status, json={"error": body})

            with (
                self.subTest(status=status, code=body["code"]),
                tempfile.TemporaryDirectory() as d,
                patch.object(module.asyncio, "sleep", new_callable=AsyncMock) as sleep,
            ):
                async with AsyncOpenAI(
                    api_key="test-only",
                    max_retries=0,
                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
                ) as client:
                    judge = module.Judge(
                        role="sol", client=client, root=d, rubric="r", api_failure_unresolved=True, completed_only=True
                    )
                    result = await judge.judge("t", "p", "f")
                    # No reward: a distinguished API failure, never a verdict or a zero.
                    unresolved = ("transport_exhausted", None, 1)
                    self.assertEqual((result["status"], result["score"], result["samples"]), unresolved)
                    self.assertEqual(len(requests), calls)
                    self.assertEqual(sleep.await_count, calls - 1)
                    root = next(Path(d).glob("*/sol"))
                    outcomes = sorted(root.glob("sample-0-attempt-*-outcome.json"))
                    self.assertEqual(len(outcomes), calls)
                    last = json.loads(outcomes[-1].read_text())
                    self.assertEqual((last["status_code"], last["transient"]), (status, calls == 3))
                    self.assertEqual(await judge.judge("t", "p", "f"), result)
                    # Replay the journaled attempts after a crash before the summary write.
                    (root / "result.json").unlink()
                    replay = await judge.judge("t", "p", "f")
                    self.assertEqual((replay["status"], replay["score"], replay["samples"]), unresolved)
                    self.assertEqual(len(requests), calls)
                    with self.assertRaises(ValueError):
                        await module.Judge(role="sol", client=client, root=d, rubric="r").judge("t", "p", "f")

        # Programmer errors carry no HTTP status: raised, then fatal on replay, never retried.
        with tempfile.TemporaryDirectory() as d:
            client = Client([TypeError("bad request construction")])
            judge = module.Judge(
                role="sol", client=client, root=d, rubric="r", api_failure_unresolved=True, completed_only=True
            )
            with self.assertRaises(TypeError):
                await judge.judge("t", "p", "f")
            with self.assertRaisesRegex(RuntimeError, "non-transient"):
                await judge.judge("t", "p", "f")
            self.assertEqual(len(client.calls), 1)

    async def test_oracle_reads_only_completed_text_replies_observer_unchanged(self):
        import httpx
        from openai import AsyncOpenAI

        good = '{"verdict":"correct","rationale":"valid","material_errors":[]}'
        text = dict(type="output_text", text=good, annotations=[])
        refusal = dict(type="refusal", refusal=good)

        def envelope(status="completed", message_status="completed", content=(text,), **extra):
            message = dict(
                type="message", id="msg_test", role="assistant", status=message_status, content=list(content)
            )
            return dict(
                id="resp_test",
                object="response",
                created_at=0,
                model="fixture-judge",
                status=status,
                output=[message],
                **extra,
            )

        cases = {
            "completed": (envelope(), 1, None),
            "incomplete": (
                envelope("incomplete", "incomplete", incomplete_details={"reason": "max_output_tokens"}),
                None,
                module.INCOMPLETE_RESPONSE,
            ),
            "failed": (
                envelope("failed", error={"code": "server_error", "message": "failed"}),
                None,
                module.INCOMPLETE_RESPONSE,
            ),
            "partial_message": (envelope(message_status="incomplete"), None, module.INCOMPLETE_RESPONSE),
            "refusal_beside_json": (envelope(content=(text, refusal)), None, module.REFUSED_RESPONSE),
            "refusal_only": (envelope(content=(refusal,)), None, module.REFUSED_RESPONSE),
        }
        for name, (body, score, error) in cases.items():
            transport = httpx.MockTransport(lambda request, body=body: httpx.Response(200, json=body))
            with self.subTest(case=name), tempfile.TemporaryDirectory() as d:
                async with AsyncOpenAI(
                    api_key="test-only", max_retries=0, http_client=httpx.AsyncClient(transport=transport)
                ) as client:
                    oracle = module.Judge(
                        role="sol", client=client, root=d, rubric="r", api_failure_unresolved=True, completed_only=True
                    )
                    result = await oracle.judge("oracle", "p", "f")
                    self.assertEqual(result["score"], score)
                    self.assertEqual(result["status"], "resolved" if score is not None else "unresolved_verdict")
                    outcome = json.loads(next(Path(d).glob("*/sol/sample-0-attempt-0-outcome.json")).read_text())
                    self.assertEqual(outcome["parse_error"], error)
                    # The archived optional observer keeps its original reader on the same reply.
                    observer = module.Judge(role="sol", client=client, root=Path(d) / "observer", rubric="r")
                    await observer.judge("observer", "p", "f")
                    seen = json.loads(
                        next((Path(d) / "observer").glob("*/sol/sample-0-attempt-0-outcome.json")).read_text()
                    )
                    sdk_text = "".join(p["text"] for p in body["output"][0]["content"] if p["type"] == "output_text")
                    original = (
                        module.parse_sol_verdict(sdk_text)
                        if module.completed_response(seen["raw"])
                        else module.parse_verdict(sdk_text)
                    )
                    self.assertEqual((seen["verdict"], seen["parse_error"]), tuple(original))

    async def test_permanent_failure_is_not_retried(self):
        error = RuntimeError("denied")
        error.status_code = 401
        with tempfile.TemporaryDirectory() as d:
            client = Client([error])
            judge = module.Judge(role="sol", client=client, root=d, rubric="r")
            with self.assertRaises(RuntimeError):
                await judge.judge("trace", "p", "f")
            with self.assertRaises(RuntimeError):
                await judge.judge("trace", "p", "f")
            self.assertEqual(len(client.calls), 1)

    async def test_queued_request_has_no_ambiguous_dispatch_intent(self):
        import hashlib

        gate = asyncio.Event()
        entered = asyncio.Event()

        class WaitingClient(Client):
            async def create(self, **kwargs):
                entered.set()
                await gate.wait()
                return await super().create(**kwargs)

        with tempfile.TemporaryDirectory() as d:
            client = WaitingClient([BAD, GOOD])
            judge = module.Judge(role="qwen", client=client, root=d, rubric="r", tokenizer=Tokenizer(), concurrency=1)
            first = asyncio.create_task(judge.judge("first", "p", "f"))
            await entered.wait()
            second = asyncio.create_task(judge.judge("second", "p", "f"))
            await asyncio.sleep(0)
            root = Path(d) / hashlib.sha256(b"second").hexdigest() / "qwen"
            self.assertTrue((root / "input.json").exists())
            self.assertFalse((root / "sample-0-attempt-0-intent.json").exists())
            await asyncio.sleep(0.02)
            gate.set()
            results = await asyncio.gather(first, second)
            self.assertGreaterEqual(results[1]["queue_seconds"], 0.02)
            self.assertLess(results[1]["service_seconds"], results[1]["elapsed_seconds"])
            self.assertEqual(await judge.judge("second", "p", "f"), results[1])

    async def test_ambiguous_intent_blocks_replay(self):
        with tempfile.TemporaryDirectory() as d:
            import hashlib

            root = Path(d) / hashlib.sha256(b"id").hexdigest() / "qwen"
            root.mkdir(parents=True)
            (root / "sample-0-attempt-0-intent.json").write_text("{}")
            c = Client([])
            with self.assertRaises(RuntimeError):
                await module.Judge(role="qwen", client=c, root=d, rubric="r", tokenizer=Tokenizer()).judge(
                    "id", "p", "f"
                )
            self.assertEqual(c.calls, [])


if __name__ == "__main__":
    unittest.main()
