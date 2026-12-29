import json
import logging
import threading
import time
from uuid import UUID

from botocore.exceptions import ClientError

from llm_worker.clickhouse import LLMInput, LLMResult
from llm_worker.config import BedrockConfig
from llm_worker.executor import (
    FLUSH,
    BatchExecutor,
    Deferred,
    DeferralReason,
    FlushPoint,
)
from llm_worker.providers.base import ErrorDisposition, LLMProvider, LLMResponse
from llm_worker.providers.bedrock import BedrockProvider
from llm_worker.throttle import ThrottleGate

BATCH_1 = UUID("00000000-0000-0000-0000-000000000001")
ROW_1 = UUID("00000000-0000-0000-0000-000000000011")


def _make_input(
    batch_id=BATCH_1,
    row_id=ROW_1,
    model_id="model-1",
    prompt="hello",
    params="{}",
    tool_config="",
    age_seconds=0,
):
    return LLMInput(
        batch_id, row_id, model_id, prompt, params, tool_config, age_seconds
    )


class _Retryable(Exception):
    pass


class _Fatal(Exception):
    pass


class _Auth(Exception):
    pass


class _Throttled(Exception):
    pass


_DISPOSITIONS = {
    _Retryable: ErrorDisposition.RETRY,
    _Throttled: ErrorDisposition.THROTTLED,
    _Auth: ErrorDisposition.ABORT_BATCH,
    _Fatal: ErrorDisposition.FAIL_ROW,
}


class FakeProvider(LLMProvider):
    """A provider whose behavior is driven entirely by the test, so the executor
    is exercised independently of any real backend."""

    def __init__(self, complete_fn=None):
        self.calls = 0
        self._complete_fn = complete_fn or (
            lambda request: LLMResponse({"output_text": "ok"}, 0, 0)
        )

    def complete(self, request) -> LLMResponse:
        self.calls += 1
        return self._complete_fn(request)

    def classify_error(self, exc: BaseException) -> ErrorDisposition:
        return _DISPOSITIONS.get(type(exc), ErrorDisposition.FAIL_ROW)


def _executor(
    provider,
    max_workers=3,
    retry_max_attempts=1,
    retry_max_backoff=0,
    throttle_gate=None,
    stop_event=None,
    max_row_age_seconds=600,
):
    return BatchExecutor(
        provider,
        max_workers,
        retry_max_attempts,
        retry_max_backoff,
        # Short pauses so throttled tests don't sit out the production default.
        throttle_gate=throttle_gate or ThrottleGate(0.01, 0.01),
        stop_event=stop_event or threading.Event(),
        max_row_age_seconds=max_row_age_seconds,
    )


class TestInvoke:
    def test_successful_call(self):
        result = _executor(FakeProvider()).invoke(_make_input())

        assert result.status == "complete"
        assert result.error == ""
        assert json.loads(result.response) == {"output_text": "ok"}

    def test_serializes_provider_output(self):
        provider = FakeProvider(
            lambda *a: LLMResponse(
                {"output_text": "x", "tool_uses": [{"cat": "err"}]}, 5, 7
            )
        )

        result = _executor(provider).invoke(_make_input())

        assert json.loads(result.response) == {
            "output_text": "x",
            "tool_uses": [{"cat": "err"}],
        }

    def test_invalid_params_json(self):
        provider = FakeProvider()

        result = _executor(provider).invoke(_make_input(params="not json"))

        assert result.status == "failed"
        assert "Invalid JSON" in result.error
        assert provider.calls == 0

    def test_invalid_tool_config_json(self):
        provider = FakeProvider()

        result = _executor(provider).invoke(_make_input(tool_config="not json"))

        assert result.status == "failed"
        assert "Invalid JSON" in result.error
        assert provider.calls == 0

    def test_malformed_tool_config_fails_row_not_loop(self):
        # Valid JSON, but the toolSpec is missing its required "name" key.
        # build_request -> _normalize_tools -> _normalize_tool raises ValueError
        # via spec.get("name"); that must not escape invoke() -- the row should
        # come back failed instead.
        provider = FakeProvider()
        tool_config = json.dumps({"tools": [{"toolSpec": {"description": "x"}}]})

        result = _executor(provider).invoke(_make_input(tool_config=tool_config))

        assert result.status == "failed"
        assert provider.calls == 0

    def test_preserves_batch_and_row_id(self):
        b = UUID("00000000-0000-0000-0000-000000000099")
        r = UUID("00000000-0000-0000-0000-000000000042")

        result = _executor(FakeProvider()).invoke(_make_input(batch_id=b, row_id=r))

        assert result.batch_id == b
        assert result.row_id == r

    def test_aborted_when_event_set(self):
        provider = FakeProvider()
        abort_event = threading.Event()
        abort_event.set()

        result = _executor(provider).invoke(_make_input(), abort_event=abort_event)

        assert result.status == "failed"
        assert result.error == "Batch aborted"
        assert provider.calls == 0

    def test_provider_failure_fails_row(self):
        def boom(*a):
            raise _Fatal("backend down")

        result = _executor(FakeProvider(boom)).invoke(_make_input())

        assert result.status == "failed"
        assert result.error == "Internal error (_Fatal)"


class TestRetry:
    def test_retries_then_succeeds(self):
        calls = {"n": 0}

        def flaky(*a):
            calls["n"] += 1
            if calls["n"] < 3:
                raise _Retryable("transient")
            return LLMResponse({"output_text": "done"}, 0, 0)

        provider = FakeProvider(flaky)
        result = _executor(provider, retry_max_attempts=5).invoke(_make_input())

        assert result.status == "complete"
        assert provider.calls == 3

    def test_fails_after_max_retries(self):
        def always(*a):
            raise _Retryable("transient")

        provider = FakeProvider(always)
        result = _executor(provider, retry_max_attempts=3).invoke(_make_input())

        assert result.status == "failed"
        assert provider.calls == 3

    def test_throttled_row_is_deferred_without_using_retries(self):
        def always(*a):
            raise _Throttled("slow down")

        provider = FakeProvider(always)
        result = _executor(provider, retry_max_attempts=5).invoke(_make_input())

        assert result == Deferred(BATCH_1, ROW_1, "model-1")
        assert provider.calls == 1

    def test_bedrock_throttling_defers_row(self, mocker):
        boto = mocker.Mock()
        boto.converse.side_effect = ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "slow down"}},
            "Converse",
        )
        provider = BedrockProvider(BedrockConfig(region="us-east-1"), boto_client=boto)

        result = _executor(provider, retry_max_attempts=5).invoke(_make_input())

        assert result == Deferred(BATCH_1, ROW_1, "model-1")
        assert boto.converse.call_count == 1

    def test_no_retry_on_fail_row(self):
        def always(*a):
            raise _Fatal("permanent")

        provider = FakeProvider(always)
        result = _executor(provider, retry_max_attempts=3).invoke(_make_input())

        assert result.status == "failed"
        assert provider.calls == 1

    def test_no_retry_on_abort(self):
        def always(*a):
            raise _Auth("denied")

        provider = FakeProvider(always)
        result = _executor(provider, retry_max_attempts=3).invoke(
            _make_input(), abort_event=threading.Event()
        )

        assert result.status == "failed"
        assert provider.calls == 1


class TestAbort:
    def test_abort_disposition_sets_event(self):
        def always(*a):
            raise _Auth("denied")

        abort_event = threading.Event()
        _executor(FakeProvider(always)).invoke(_make_input(), abort_event=abort_event)

        assert abort_event.is_set()

    def test_abort_disposition_without_event_does_not_crash(self):
        def always(*a):
            raise _Auth("denied")

        result = _executor(FakeProvider(always)).invoke(_make_input())

        assert result.status == "failed"

    def test_non_abort_failure_does_not_set_event(self):
        def always(*a):
            raise _Fatal("permanent")

        abort_event = threading.Event()
        _executor(FakeProvider(always), retry_max_attempts=1).invoke(
            _make_input(), abort_event=abort_event
        )

        assert not abort_event.is_set()

    def test_batch_aborts_on_abort_disposition(self):
        call_count = {"n": 0}

        def side_effect(*a):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise _Auth("denied")
            return LLMResponse({"output_text": "ok"}, 0, 0)

        provider = FakeProvider(side_effect)
        inputs = [_make_input(row_id=UUID(int=i)) for i in range(5)]

        results = _executor(provider, max_workers=1).process_batch(inputs)

        assert len(results) == 5
        failed = [r for r in results if r.status == "failed"]
        assert len(failed) >= 2
        assert provider.calls < len(inputs)

    def test_partitions_rows_when_abort_happens_with_concurrent_in_flight_calls(self):
        # max_workers=2: two calls are genuinely in flight together. Both must
        # clear invoke()'s abort_event check (and reach the provider) before
        # either resolves, so this proves the abort disposition doesn't race
        # ahead of a call that was already in flight when it happened.
        #
        # Row 1 is held until row 0's invoke() has returned, i.e. until abort_event
        # is set. Without that hold, row 1 can finish while row 0 is still between
        # raising and abort_event.set(); the loop then submits rows 2-4, which run
        # to completion instead of being reported aborted.
        lock = threading.Lock()
        both_started = threading.Event()
        abort_signalled = threading.Event()
        started = {"n": 0}

        def side_effect(request):
            with lock:
                started["n"] += 1
                if started["n"] == 2:
                    both_started.set()
            both_started.wait(timeout=5)
            if request.model_id == "abort-me":
                raise _Auth("denied")
            abort_signalled.wait(timeout=5)
            return LLMResponse({"output_text": "ok"}, 0, 0)

        provider = FakeProvider(side_effect)
        executor = _executor(provider, max_workers=2)
        real_invoke = executor.invoke

        def invoke(input_row, abort_event=None, **kwargs):
            try:
                return real_invoke(input_row, abort_event, **kwargs)
            finally:
                if input_row.model_id == "abort-me":
                    abort_signalled.set()

        executor.invoke = invoke
        inputs = [
            _make_input(row_id=UUID(int=0), model_id="abort-me"),
            _make_input(row_id=UUID(int=1), model_id="ok"),
            _make_input(row_id=UUID(int=2), model_id="ok"),
            _make_input(row_id=UUID(int=3), model_id="ok"),
            _make_input(row_id=UUID(int=4), model_id="ok"),
        ]

        results: list = []
        worker = threading.Thread(
            target=lambda: results.extend(executor.process_batch_iter(inputs))
        )
        worker.start()
        assert both_started.wait(timeout=5)
        worker.join(timeout=5)

        assert not worker.is_alive()
        assert len(results) == len(inputs)
        row_ids = [r.row_id for r in results]
        assert len(set(row_ids)) == len(inputs)  # every row yielded exactly once
        assert set(row_ids) == {i.row_id for i in inputs}  # none lost

        by_row = {r.row_id: r for r in results}
        assert by_row[UUID(int=0)].status == "failed"
        assert "denied" in by_row[UUID(int=0)].error
        assert by_row[UUID(int=1)].status == "complete"
        # Every row reached a terminal status (the exactly-once checks above already
        # guarantee none were lost or duplicated).
        assert all(r.status in ("complete", "failed") for r in results)
        # Row 1 can't finish before abort_event is set, so the first completion the
        # loop sees is row 0 with the abort already signalled: rows 2-4 are never
        # submitted and are always reported aborted.
        for i in (2, 3, 4):
            assert by_row[UUID(int=i)].status == "failed"
            assert by_row[UUID(int=i)].error == "Batch aborted"


class TestProcessBatch:
    def test_processes_all_rows(self):
        provider = FakeProvider()
        inputs = [_make_input(row_id=UUID(int=i)) for i in range(5)]

        results = _executor(provider).process_batch(inputs)

        assert len(results) == 5
        assert all(r.status == "complete" for r in results)

    def test_mixed_success_and_failure(self):
        call_count = {"n": 0}

        def side_effect(*a):
            call_count["n"] += 1
            if call_count["n"] % 2 == 0:
                raise _Fatal("fail")
            return LLMResponse({"output_text": "ok"}, 0, 0)

        provider = FakeProvider(side_effect)
        inputs = [_make_input(row_id=UUID(int=i)) for i in range(4)]

        results = _executor(provider, max_workers=1).process_batch(inputs)

        assert len(results) == 4
        assert len([r for r in results if r.status == "complete"]) == 2
        assert len([r for r in results if r.status == "failed"]) == 2

    def test_empty_input(self):
        provider = FakeProvider()

        assert _executor(provider).process_batch([]) == []
        assert provider.calls == 0

    def test_limits_in_flight_work_to_max_workers(self):
        started = 0
        peak = 0
        lock = threading.Lock()
        release = threading.Event()

        def side_effect(*a):
            nonlocal started, peak
            with lock:
                started += 1
                peak = max(peak, started)
            release.wait(timeout=0.1)
            with lock:
                started -= 1
            return LLMResponse({"output_text": "ok"}, 0, 0)

        executor = _executor(FakeProvider(side_effect), max_workers=2)
        inputs = [_make_input(row_id=UUID(int=i)) for i in range(5)]
        worker = threading.Thread(
            target=lambda: list(executor.process_batch_iter(inputs))
        )
        worker.start()
        time.sleep(0.02)
        release.set()
        worker.join(timeout=1)

        assert peak <= 2


class TestFlushPoint:
    """A stopping worker gets one flush point while a slow call is in flight,
    so it can write the results it already holds."""

    @staticmethod
    def _stream(executor, inputs):
        """Run the page on a thread, recording each item and when it arrived."""
        items: list = []
        arrived = threading.Condition()

        def consume():
            for item in executor.process_batch_iter(inputs):
                with arrived:
                    items.append(item)
                    arrived.notify_all()

        thread = threading.Thread(target=consume)
        thread.start()
        return thread, items, arrived

    @staticmethod
    def _wait_for(items, arrived, predicate, timeout):
        with arrived:
            return arrived.wait_for(lambda: predicate(items), timeout=timeout)

    def test_fires_while_a_slow_call_is_in_flight(self):
        release = threading.Event()
        stop_event = threading.Event()

        def complete(request):
            if "slow" in str(request):
                release.wait(timeout=5)
            return LLMResponse({"output_text": "ok"}, 0, 0)

        executor = _executor(
            FakeProvider(complete), max_workers=2, stop_event=stop_event
        )
        inputs = [
            _make_input(row_id=UUID(int=1), prompt="quick"),
            _make_input(row_id=UUID(int=2), prompt="slow"),
        ]
        thread, items, arrived = self._stream(executor, inputs)
        try:
            assert self._wait_for(items, arrived, lambda i: len(i) == 1, 2)
            stop_event.set()

            assert self._wait_for(items, arrived, lambda i: FLUSH in i, 1.5)
            assert not release.is_set()  # the slow call is still in flight
        finally:
            release.set()
            thread.join(timeout=5)

        assert items.count(FLUSH) == 1
        assert [type(i) for i in items] == [LLMResult, FlushPoint, LLMResult]

    def test_fires_while_a_call_drains_after_an_abort(self):
        release = threading.Event()
        slow_started = threading.Event()
        stop_event = threading.Event()

        def complete(request):
            if "slow" in str(request):
                slow_started.set()
                release.wait(timeout=5)
                return LLMResponse({"output_text": "ok"}, 0, 0)
            slow_started.wait(timeout=5)
            raise _Auth("denied")  # aborts the batch

        executor = _executor(
            FakeProvider(complete), max_workers=2, stop_event=stop_event
        )
        inputs = [
            _make_input(row_id=UUID(int=1), prompt="abort"),
            _make_input(row_id=UUID(int=2), prompt="slow"),
            _make_input(row_id=UUID(int=3), prompt="never sent"),
        ]
        thread, items, arrived = self._stream(executor, inputs)
        try:
            assert self._wait_for(items, arrived, lambda i: len(i) == 1, 2)
            time.sleep(0.2)  # the abort ends the main loop; the slow call drains
            stop_event.set()

            assert self._wait_for(items, arrived, lambda i: FLUSH in i, 1.5)
            assert not release.is_set()
        finally:
            release.set()
            thread.join(timeout=5)

        assert items.count(FLUSH) == 1

    def test_does_not_fire_unless_the_worker_is_stopping(self):
        inputs = [_make_input(row_id=UUID(int=i)) for i in range(3)]

        items = list(_executor(FakeProvider()).process_batch_iter(inputs))

        assert FLUSH not in items

    def test_process_batch_returns_only_row_outcomes(self):
        stop_event = threading.Event()
        stop_event.set()
        inputs = [_make_input(row_id=UUID(int=i)) for i in range(3)]

        outcomes = _executor(FakeProvider(), stop_event=stop_event).process_batch(
            inputs
        )

        assert len(outcomes) == 3
        assert not any(isinstance(o, FlushPoint) for o in outcomes)


_OUTPUT_FORMAT = {
    "type": "json_schema",
    "name": "evaluation_result",
    "schema": {"type": "object", "properties": {}, "additionalProperties": False},
}
_TOOL = {"name": "evaluation_result", "description": "d", "input_schema": {}}


class TestInvalidRequestProfileCombinations:
    """build_request rejects these with ValueError, and the executor fails only that
    row with the message, without calling the provider or crashing the batch."""

    def test_output_format_with_tools_fails_the_row(self):
        provider = FakeProvider()
        row = _make_input(
            tool_config=json.dumps({"output_format": _OUTPUT_FORMAT, "tools": [_TOOL]})
        )

        result = _executor(provider).invoke(row)

        assert result.status == "failed"
        assert "both output_format and tools" in result.error
        assert provider.calls == 0

    def test_thinking_with_a_forced_tool_fails_the_row(self):
        provider = FakeProvider()
        row = _make_input(
            params=json.dumps({"thinking": "adaptive"}),
            tool_config=json.dumps(
                {"tools": [_TOOL], "tool_choice": {"name": "evaluation_result"}}
            ),
        )

        result = _executor(provider).invoke(row)

        assert result.status == "failed"
        assert "forced tool choice" in result.error
        assert provider.calls == 0

    def test_other_rows_in_the_batch_still_complete(self):
        provider = FakeProvider()
        bad = _make_input(
            row_id=UUID("00000000-0000-0000-0000-000000000012"),
            tool_config=json.dumps({"output_format": _OUTPUT_FORMAT, "tools": [_TOOL]}),
        )

        results = list(_executor(provider).process_batch_iter([bad, _make_input()]))

        assert sorted(r.status for r in results) == ["complete", "failed"]


class TestThrottle:
    def test_throttle_starts_a_pause_for_the_model(self):
        def always(*a):
            raise _Throttled("slow down")

        gate = ThrottleGate(30.0, 30.0)
        _executor(FakeProvider(always), throttle_gate=gate).invoke(_make_input())

        # A new throttle now belongs to the running pause.
        assert gate.on_throttle("model-1", call_started_at=gate.now()) is None
        assert gate.on_throttle("model-2", call_started_at=gate.now()) == 30.0

    def test_prefixed_and_bare_ids_share_a_pause(self):
        def always(*a):
            raise _Throttled("slow down")

        gate = ThrottleGate(30.0, 30.0)
        _executor(FakeProvider(always), throttle_gate=gate).invoke(
            _make_input(model_id="mc:model-1")
        )

        # The throttle on "mc:model-1" started the pause for "model-1".
        assert gate.on_throttle("model-1", call_started_at=gate.now()) is None

    def test_model_paused_reports_the_models_pause(self):
        gate = ThrottleGate(30.0, 30.0)
        gate.on_throttle("model-1", call_started_at=gate.now())
        executor = _executor(FakeProvider(), throttle_gate=gate)

        assert executor.model_paused("model-1")
        assert executor.model_paused("mc:model-1")
        assert not executor.model_paused("model-2")

    def test_a_paused_model_logs_its_deferrals_at_debug(self, caplog):
        caplog.set_level(logging.DEBUG, logger="llm_worker.executor")
        gate = ThrottleGate(30.0, 30.0)
        gate.on_throttle("model-1", call_started_at=gate.now())

        _executor(FakeProvider(), throttle_gate=gate).invoke(_make_input())

        (record,) = [r for r in caplog.records if r.getMessage() == "row_deferred"]
        assert record.levelno == logging.DEBUG
        assert record.reason == "model_paused"

    def test_success_is_reported_to_the_gate(self, mocker):
        gate = mocker.Mock(spec=ThrottleGate)
        gate.remaining_pause.return_value = 0.0
        gate.now.return_value = 5.0
        gate.max_pause = 0.0

        _executor(FakeProvider(), throttle_gate=gate).invoke(_make_input())

        gate.on_success.assert_called_once_with("model-1", 5.0)

    def test_every_retry_attempt_checks_the_gate(self, mocker):
        def always(*a):
            raise _Retryable("transient")

        gate = mocker.Mock(spec=ThrottleGate)
        gate.remaining_pause.return_value = 0.0
        gate.now.return_value = 0.0
        gate.max_pause = 0.0

        result = _executor(
            FakeProvider(always), retry_max_attempts=3, throttle_gate=gate
        ).invoke(_make_input())

        assert result.status == "failed"
        assert gate.remaining_pause.call_count == 3
        # Only throttles are reported to the gate, not other errors.
        gate.on_throttle.assert_not_called()

    def test_model_paused_between_retry_attempts_defers_the_row(self, mocker):
        def always(*a):
            raise _Retryable("transient")

        gate = mocker.Mock(spec=ThrottleGate)
        # Not paused for the first attempt, paused by the second.
        gate.remaining_pause.side_effect = [0.0, 5.0]
        gate.now.return_value = 0.0
        gate.max_pause = 0.0
        provider = FakeProvider(always)

        result = _executor(
            provider, retry_max_attempts=3, throttle_gate=gate
        ).invoke(_make_input())

        assert result == Deferred(
            BATCH_1, ROW_1, "model-1", reason=DeferralReason.MODEL_PAUSED
        )
        assert provider.calls == 1

    def test_abort_wins_over_deferral(self):
        abort_event = threading.Event()

        def abort_then_throttle(*a):
            abort_event.set()  # another row's auth failure aborted the batch
            raise _Throttled("slow down")

        result = _executor(FakeProvider(abort_then_throttle)).invoke(
            _make_input(), abort_event=abort_event
        )

        assert result.status == "failed"
        assert result.error == "Batch aborted"

    def test_stopping_defers_without_calling(self):
        stop_event = threading.Event()
        stop_event.set()
        provider = FakeProvider()

        result = _executor(provider, stop_event=stop_event).invoke(_make_input())

        assert result == Deferred(
            BATCH_1, ROW_1, "model-1", reason=DeferralReason.STOPPING
        )
        assert provider.calls == 0

    def test_stopping_cuts_a_retry_backoff_short(self):
        stop_event = threading.Event()

        def fail_then_stop(*a):
            stop_event.set()  # SIGTERM arrives during the first attempt
            raise _Retryable("transient")

        provider = FakeProvider(fail_then_stop)
        started = time.monotonic()
        result = _executor(
            provider, retry_max_attempts=3, retry_max_backoff=30, stop_event=stop_event
        ).invoke(_make_input())

        assert result == Deferred(
            BATCH_1, ROW_1, "model-1", reason=DeferralReason.STOPPING
        )
        assert provider.calls == 1
        assert time.monotonic() - started < 0.5  # first backoff would be 1s

    def test_abort_wins_over_a_deferral_earlier_in_the_page(self):
        def throttle_then_auth_fail(request):
            if request.prompt == "first":
                raise _Throttled("slow down")
            raise _Auth("bad credentials")

        row_1, row_2 = UUID(int=1), UUID(int=2)
        # Row 2 is for another model, so row 1's throttle doesn't pause it.
        inputs = [
            _make_input(row_id=row_1, prompt="first"),
            _make_input(row_id=row_2, prompt="second", model_id="model-2"),
        ]

        # One worker, so row 1 is deferred before row 2 aborts the batch.
        outcomes = _executor(
            FakeProvider(throttle_then_auth_fail), max_workers=1
        ).process_batch(inputs)

        by_row = {o.row_id: o for o in outcomes}
        assert len(outcomes) == 2
        assert not any(isinstance(o, Deferred) for o in outcomes)
        assert by_row[row_1].status == "failed"
        assert by_row[row_1].error == "Batch aborted"
        assert by_row[row_2].status == "failed"
        assert by_row[row_2].error == "Provider denied access (_Auth)"

    def test_abort_turns_paused_rows_into_aborted_results(self):
        gate = ThrottleGate(3.0, 3.0)
        gate.on_throttle("model-1", call_started_at=gate.now())
        called_models = []

        def auth_fail_on_model_2(request):
            called_models.append(request.model_id)
            # The model-1 rows are deferred before this auth failure aborts
            # the batch.
            time.sleep(0.1)
            raise _Auth("bad credentials")

        inputs = [
            _make_input(row_id=UUID(int=1), model_id="model-1"),
            _make_input(row_id=UUID(int=2), model_id="model-1"),
            _make_input(row_id=UUID(int=3), model_id="model-2"),
        ]

        started = time.monotonic()
        outcomes = _executor(
            FakeProvider(auth_fail_on_model_2), throttle_gate=gate
        ).process_batch(inputs)

        by_row = {o.row_id: o for o in outcomes}
        assert time.monotonic() - started < 1
        assert called_models == ["model-2"]
        assert by_row[UUID(int=1)].error == "Batch aborted"
        assert by_row[UUID(int=2)].error == "Batch aborted"
        assert by_row[UUID(int=3)].error == "Provider denied access (_Auth)"

    def test_throttled_deferral_carries_reason_and_error_code(self):
        def always(*a):
            raise _Throttled("slow down")

        provider = FakeProvider(always)
        provider.error_code = lambda exc: "TooManyRequests"

        result = _executor(provider).invoke(_make_input())

        assert isinstance(result, Deferred)
        assert result.reason is DeferralReason.THROTTLED
        assert result.error_code == "TooManyRequests"

    def test_deferrals_with_different_reasons_are_not_equal(self):
        # The reason decides what happens to the row in an aborted batch, so
        # a test comparing deferrals must see it.
        throttled = Deferred(BATCH_1, ROW_1, "model-1", DeferralReason.THROTTLED)
        stopping = Deferred(BATCH_1, ROW_1, "model-1", DeferralReason.STOPPING)

        assert throttled != stopping

    def test_row_stopped_after_an_abort_stays_deferred(self):
        stop_event = threading.Event()

        def fail_or_abort(request):
            if request.prompt == "retrying":
                raise _Retryable("transient")  # then sits in a retry backoff
            time.sleep(0.05)
            raise _Auth("bad credentials")

        row_1, row_2 = UUID(int=1), UUID(int=2)
        inputs = [
            _make_input(row_id=row_1, prompt="retrying"),
            _make_input(row_id=row_2, prompt="aborting"),
        ]
        executor = _executor(
            FakeProvider(fail_or_abort),
            max_workers=2,
            retry_max_attempts=3,
            retry_max_backoff=30,
            stop_event=stop_event,
        )
        # SIGTERM arrives after the abort, while row 1 is still in its backoff,
        # so row 1's outcome reaches the loop that drains in-flight rows.
        threading.Timer(0.3, stop_event.set).start()

        outcomes = executor.process_batch(inputs)

        by_row = {o.row_id: o for o in outcomes}
        assert len(outcomes) == 2
        # A row left behind by a stopping worker isn't written as aborted.
        assert isinstance(by_row[row_1], Deferred)
        assert by_row[row_1].reason is DeferralReason.STOPPING
        assert by_row[row_2].error == "Provider denied access (_Auth)"

    def test_batch_yields_each_row_once_with_deferrals(self):
        def throttle_odd_rows(request):
            if request.prompt.endswith(("1", "3")):
                raise _Throttled("slow down")
            return LLMResponse({"output_text": "ok"}, 0, 0)

        inputs = [
            _make_input(row_id=UUID(int=i), model_id=f"model-{i}", prompt=f"p{i}")
            for i in range(4)
        ]

        outcomes = _executor(FakeProvider(throttle_odd_rows)).process_batch(inputs)

        by_row = {o.row_id: o for o in outcomes}
        assert len(outcomes) == 4
        assert by_row[UUID(int=1)] == Deferred(BATCH_1, UUID(int=1), "model-1")
        assert by_row[UUID(int=3)] == Deferred(BATCH_1, UUID(int=3), "model-3")
        assert by_row[UUID(int=0)].status == "complete"
        assert by_row[UUID(int=2)].status == "complete"


class TestThrottleRowAge:
    @staticmethod
    def _always_throttled(*a):
        raise _Throttled("slow down")

    def test_row_well_under_the_limit_is_deferred(self):
        executor = _executor(
            FakeProvider(self._always_throttled),
            max_workers=1,
            throttle_gate=ThrottleGate(0.01, 0.01),
        )

        result = executor.invoke(_make_input(age_seconds=500))

        assert result == Deferred(BATCH_1, ROW_1, "model-1")

    def test_row_whose_age_plus_max_pause_reaches_the_limit_fails(self):
        # A fixed clock keeps the row's age exact: 590 + 10 == 600.
        gate = ThrottleGate(10.0, 10.0, clock=_FakeClock())
        executor = _executor(
            FakeProvider(self._always_throttled), max_workers=1, throttle_gate=gate
        )

        result = executor.invoke(_make_input(age_seconds=590))

        assert result.status == "failed"
        assert result.error == "throttled and older than 600 seconds"

    def test_row_just_under_the_limit_is_deferred(self):
        # 589 + 10 == 599, one second short of the limit.
        gate = ThrottleGate(10.0, 10.0, clock=_FakeClock())
        executor = _executor(
            FakeProvider(self._always_throttled), max_workers=1, throttle_gate=gate
        )

        result = executor.invoke(_make_input(age_seconds=589))

        assert result == Deferred(BATCH_1, ROW_1, "model-1")

    def test_age_limit_only_applies_to_throttles(self):
        def always(*a):
            raise _Fatal("bad request")

        executor = _executor(
            FakeProvider(always), max_workers=1, throttle_gate=ThrottleGate(0.01, 0.01)
        )

        result = executor.invoke(_make_input(age_seconds=10_000))

        assert result.error == "Internal error (_Fatal)"


class _FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestThrottleRowAgeIsCurrent:
    @staticmethod
    def _always_throttled(*a):
        raise _Throttled("slow down")

    def test_row_that_ages_past_the_limit_while_in_flight_fails(self):
        clock = _FakeClock()
        gate = ThrottleGate(1.0, 1.0, clock=clock)

        def advance_then_throttle(request):
            clock.advance(20)
            raise _Throttled("slow down")

        executor = _executor(
            FakeProvider(advance_then_throttle), max_workers=1, throttle_gate=gate
        )

        result = executor.invoke(_make_input(age_seconds=590))

        assert result.status == "failed"
        assert result.error == "throttled and older than 600 seconds"

    def test_row_age_includes_time_behind_other_rows_in_the_page(self):
        clock = _FakeClock()
        gate = ThrottleGate(1.0, 1.0, clock=clock)

        def slow_then_throttle(request):
            if request.prompt == "first":
                clock.advance(20)  # the second row waits behind this call
                return LLMResponse({"output_text": "ok"}, 0, 0)
            raise _Throttled("slow down")

        inputs = [
            _make_input(row_id=UUID(int=1), prompt="first"),
            _make_input(row_id=UUID(int=2), prompt="second", age_seconds=590),
        ]
        executor = _executor(
            FakeProvider(slow_then_throttle), max_workers=1, throttle_gate=gate
        )

        outcomes = executor.process_batch(inputs)

        by_row = {o.row_id: o for o in outcomes}
        # 590 at fetch, plus 20 held, plus the 1s max pause, reaches 600.
        assert by_row[UUID(int=2)].status == "failed"
        assert by_row[UUID(int=2)].error == "throttled and older than 600 seconds"

    def test_row_near_the_limit_fails_instead_of_deferring(self):
        executor = _executor(
            FakeProvider(self._always_throttled),
            max_workers=1,
            throttle_gate=ThrottleGate(60.0, 60.0),
        )

        result = executor.invoke(_make_input(age_seconds=550))

        assert result.status == "failed"
        assert result.error == "throttled and older than 600 seconds"

    def test_old_row_defers_during_a_pause_then_gets_its_call_on_a_later_turn(self):
        clock = _FakeClock()
        gate = ThrottleGate(0.2, 0.2, clock=clock)
        gate.on_throttle("model-1", call_started_at=clock())
        provider = FakeProvider()
        executor = _executor(provider, max_workers=1, throttle_gate=gate)

        first = executor.invoke(_make_input(age_seconds=700))
        clock.advance(0.25)
        later = executor.invoke(_make_input(age_seconds=700))

        assert first == Deferred(
            BATCH_1, ROW_1, "model-1", reason=DeferralReason.MODEL_PAUSED
        )
        assert later.status == "complete"
        assert provider.calls == 1

    def test_old_row_is_deferred_not_failed_while_model_paused(self):
        gate = ThrottleGate(60.0, 60.0)
        gate.on_throttle("model-1", call_started_at=gate.now())
        provider = FakeProvider()
        executor = _executor(provider, max_workers=1, throttle_gate=gate)

        # Far past the row-age limit, but a paused model never fails a row
        # that hasn't had a call.
        result = executor.invoke(_make_input(age_seconds=10_000))

        assert result == Deferred(
            BATCH_1, ROW_1, "model-1", reason=DeferralReason.MODEL_PAUSED
        )
        assert provider.calls == 0

    def test_paused_model_deferral_does_not_block(self):
        gate = ThrottleGate(30.0, 30.0)
        gate.on_throttle("model-1", call_started_at=gate.now())
        provider = FakeProvider()
        inputs = [
            _make_input(row_id=UUID(int=i), model_id="model-1") for i in range(3)
        ] + [_make_input(row_id=UUID(int=9), model_id="model-2")]

        started = time.monotonic()
        outcomes = _executor(
            provider, max_workers=1, throttle_gate=gate
        ).process_batch(inputs)

        by_row = {o.row_id: o for o in outcomes}
        assert time.monotonic() - started < 1
        assert all(
            by_row[UUID(int=i)].reason is DeferralReason.MODEL_PAUSED
            for i in range(3)
        )
        # The one thread wasn't held by the paused rows, so model-2 ran.
        assert by_row[UUID(int=9)].status == "complete"
        assert provider.calls == 1

    def test_old_row_throttled_after_its_pause_fails_after_one_call(self):
        gate = ThrottleGate(0.05, 0.05)
        gate.on_throttle("model-1", call_started_at=gate.now())
        time.sleep(0.06)  # the pause is over by the time the row runs
        provider = FakeProvider(self._always_throttled)
        executor = _executor(provider, max_workers=1, throttle_gate=gate)

        result = executor.invoke(_make_input(age_seconds=700))

        assert result.status == "failed"
        assert result.error == "throttled and older than 600 seconds"
        assert provider.calls == 1

    def test_page_of_old_rows_fails_no_row_without_a_call(self):
        sent = set()
        lock = threading.Lock()

        def throttle_first_call(request):
            with lock:
                first = not sent
                sent.add(request.prompt)
            if first:
                raise _Throttled("slow down")
            return LLMResponse({"output_text": "ok"}, 0, 0)

        inputs = [
            _make_input(row_id=UUID(int=i), prompt=f"p{i}", age_seconds=700)
            for i in range(100)
        ]
        executor = _executor(
            FakeProvider(throttle_first_call),
            max_workers=20,
            throttle_gate=ThrottleGate(0.05, 0.05),
        )

        outcomes = executor.process_batch(inputs)

        failed = [
            o for o in outcomes if isinstance(o, LLMResult) and o.status == "failed"
        ]
        prompts = {o.row_id: f"p{o.row_id.int}" for o in outcomes}
        assert len(outcomes) == 100
        assert len(failed) == 1
        assert all(prompts[o.row_id] in sent for o in failed)

    def test_old_row_still_gets_a_call_when_the_model_is_not_paused(self):
        provider = FakeProvider()
        executor = _executor(
            provider, max_workers=1, throttle_gate=ThrottleGate(2.0, 2.0)
        )

        result = executor.invoke(_make_input(age_seconds=10_000))

        assert result.status == "complete"
        assert provider.calls == 1
