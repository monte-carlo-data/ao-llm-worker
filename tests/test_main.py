import logging
import signal
import threading
import time
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from clickhouse_connect.driver.exceptions import ClickHouseError, OperationalError

from llm_worker.clickhouse import LLMInput, LLMResult, PendingBatch
from llm_worker.config import BedrockConfig
from llm_worker.executor import FLUSH, BatchExecutor, Deferred, DeferralReason
from tests.service_helpers import OneTenantService, run_batch_to_end
from llm_worker.main import (
    CLOSE_OUT_RETRY_SECONDS,
    DEADLINE_PASSED_ERROR,
    BATCH_STATE_RETENTION_SECONDS,
    WORKER_INFO_REPUBLISH_SECONDS,
    BatchTurn,
    WORKER_INFO_RETRY_SECONDS,
    TenantTurn,
    TurnStatus,
    WorkerInfo,
    run,
    tenant_client_factory,
)
from llm_worker.providers.base import LLMResponse
from llm_worker.throttle import ThrottleGate

BATCH_1 = UUID("00000000-0000-0000-0000-000000000001")
BATCH_2 = UUID("00000000-0000-0000-0000-000000000002")
BATCH_3 = UUID("00000000-0000-0000-0000-000000000003")
WORKER_INFO = WorkerInfo("aws", "bedrock", ("output_format", "thinking"))


def _pending(*batch_ids: UUID) -> list[PendingBatch]:
    return [PendingBatch(b, -100, True) for b in batch_ids]


def _make_service(ch_mock=None, executor_mock=None, poll_interval: float = 1):
    ch = ch_mock or MagicMock()
    executor = executor_mock or MagicMock()
    if isinstance(executor, MagicMock):
        executor.model_paused.return_value = False
    if not hasattr(executor, "process_batch_iter"):
        executor.process_batch_iter = MagicMock(return_value=iter(()))
    return OneTenantService(
        ch,
        executor,
        poll_interval,
        worker_info=WORKER_INFO,
        stop_event=threading.Event(),
    )


class TestSignalHandling:
    def test_initial_state(self):
        service = _make_service()
        assert service._should_stop is False

    def test_stop(self):
        service = _make_service()
        service.stop()
        assert service._should_stop is True

    def test_signal_handler(self):
        service = _make_service()
        service._handle_signal(signal.SIGTERM, None)
        assert service._should_stop is True

    def test_signal_sets_shared_stop_event(self):
        stop_event = threading.Event()
        service = OneTenantService(
            MagicMock(), MagicMock(), 1, worker_info=WORKER_INFO, stop_event=stop_event
        )
        service._handle_signal(signal.SIGTERM, None)
        assert stop_event.is_set()


class TestPollingLoop:
    def test_processes_pending_batch(self):
        ch = MagicMock()
        call_count = 0

        def get_pending():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _pending(BATCH_1)
            signal.raise_signal(signal.SIGTERM)
            return []

        ch.get_pending_batches.side_effect = get_pending
        ch.get_batch_rows.return_value = []
        ch.get_batch_counts.return_value = (0, 0, 0)
        service = _make_service(ch_mock=ch)

        service.run()

        assert ch.get_batch_rows.call_count == 1
        assert ch.get_batch_rows.call_args[0][0] == BATCH_1

    def test_sleeps_when_no_batches(self):
        ch = MagicMock()
        call_count = 0

        def get_pending():
            nonlocal call_count
            call_count += 1
            if call_count >= 3:
                signal.raise_signal(signal.SIGTERM)
            return []

        ch.get_pending_batches.side_effect = get_pending
        service = _make_service(ch_mock=ch, poll_interval=0.1)

        start = time.time()
        service.run()
        elapsed = time.time() - start

        assert elapsed >= 0.15

    def test_each_pass_works_the_earliest_batch_left(self):
        ch = MagicMock()
        call_count = 0

        def get_pending():
            nonlocal call_count
            call_count += 1
            # The query's order, which isn't batch id order.
            if call_count == 1:
                return _pending(BATCH_2, BATCH_1)
            if call_count == 2:
                return _pending(BATCH_1)  # the first pass completed batch 2
            signal.raise_signal(signal.SIGTERM)
            return []

        ch.get_pending_batches.side_effect = get_pending
        ch.get_batch_rows.return_value = []
        ch.get_batch_counts.return_value = (0, 0, 0)
        service = _make_service(ch_mock=ch)

        service.run()

        assert ch.get_batch_rows.call_count == 2
        batch_ids = [call[0][0] for call in ch.get_batch_rows.call_args_list]
        assert batch_ids == [BATCH_2, BATCH_1]

    def test_continues_after_error(self):
        ch = MagicMock()
        call_count = 0

        def get_pending():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ClickHouseError("connection lost")
            if call_count >= 3:
                signal.raise_signal(signal.SIGTERM)
            return []

        ch.get_pending_batches.side_effect = get_pending
        service = _make_service(ch_mock=ch, poll_interval=0.1)

        service.run()

        assert call_count >= 3

    def test_an_unexpected_error_starting_a_pass_is_isolated(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.main")
        ch = MagicMock()
        service = _make_service(ch_mock=ch, poll_interval=0.01)

        def get_pending():
            if ch.get_pending_batches.call_count >= 2:
                service.stop()
            raise RuntimeError("bug")

        ch.get_pending_batches.side_effect = get_pending

        service.run()

        errors = [r for r in caplog.records if r.getMessage() == "tenant_error"]
        assert len(errors) == 2
        assert errors[0].database == "tenant_a"
        assert errors[0].error_type == "RuntimeError"

    def test_continues_after_error_during_batch(self):
        ch = MagicMock()
        executor = MagicMock()
        call_count = 0

        def get_pending():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return _pending(BATCH_1)
            if call_count >= 3:
                signal.raise_signal(signal.SIGTERM)
            return []

        ch.get_pending_batches.side_effect = get_pending
        ch.get_batch_rows.side_effect = ClickHouseError("connection lost")
        service = _make_service(ch_mock=ch, executor_mock=executor, poll_interval=0.1)

        service.run()

        assert call_count >= 3

    def test_sigterm_stops_between_batches(self):
        ch = MagicMock()
        ch.get_pending_batches.return_value = _pending(BATCH_1, BATCH_2, BATCH_3)

        def get_rows(batch_id):
            signal.raise_signal(signal.SIGTERM)
            return []

        ch.get_batch_rows.side_effect = get_rows
        ch.get_batch_counts.return_value = (0, 0, 0)
        service = _make_service(ch_mock=ch)

        service.run()

        assert ch.get_batch_rows.call_count == 1


class TestBatchWrites:
    def test_a_batch_run_to_its_end_writes_completed_results(self):
        ch = MagicMock()
        executor = MagicMock()
        result = LLMResult(BATCH_1, UUID(int=1), '{"output_text":"ok"}', "complete", "")
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        ch.get_batch_counts.return_value = (1, 1, 0)
        executor.process_batch_iter.return_value = iter([result])
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        ch.write_results.assert_called_once_with([result])

    def test_retries_result_write_on_clickhouse_error(self):
        ch = MagicMock()
        executor = MagicMock()
        result = LLMResult(BATCH_1, UUID(int=1), '{"output_text":"ok"}', "complete", "")
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        ch.get_batch_counts.return_value = (1, 1, 0)
        executor.process_batch_iter.return_value = iter([result])
        ch.write_results.side_effect = [ClickHouseError("connection lost"), None]
        service = _make_service(ch_mock=ch, executor_mock=executor, poll_interval=0.01)

        run_batch_to_end(service, BATCH_1)

        assert ch.write_results.call_count == 2

    def test_no_retry_on_non_clickhouse_error(self):
        ch = MagicMock()
        executor = MagicMock()
        result = LLMResult(BATCH_1, UUID(int=1), '{"output_text":"ok"}', "complete", "")
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        ch.get_batch_counts.return_value = (1, 1, 0)
        executor.process_batch_iter.return_value = iter([result])
        ch.write_results.side_effect = RuntimeError("bug")
        service = _make_service(ch_mock=ch, executor_mock=executor, poll_interval=0.01)

        with pytest.raises(RuntimeError, match="bug"):
            run_batch_to_end(service, BATCH_1)

        assert ch.write_results.call_count == 1


class TestDeferredRows:
    def _deferred(self, n):
        return Deferred(BATCH_1, UUID(int=n), "model-1")

    def _complete(self, n):
        return LLMResult(BATCH_1, UUID(int=n), '{"output_text":"ok"}', "complete", "")

    def test_writes_only_completed_rows_from_a_page(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock(), MagicMock()], []]
        ch.get_batch_counts.return_value = (2, 1, 0)
        executor.process_batch_iter.return_value = iter(
            [self._complete(1), self._deferred(2)]
        )
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        ch.write_results.assert_called_once_with([self._complete(1)])

    def test_deferred_turn_does_not_mark_batch_complete(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        ch.get_batch_counts.return_value = (1, 0, 0)
        executor.process_batch_iter.return_value = iter([self._deferred(1)])
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        ch.write_batch_status.assert_not_called()
        ch.write_results.assert_not_called()

    def test_deferred_page_ends_the_turn_without_refetching(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock()], [MagicMock()], []]
        ch.get_batch_counts.return_value = (2, 0, 0)
        executor.process_batch_iter.return_value = iter([self._deferred(1)])
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        assert ch.get_batch_rows.call_count == 1

    def test_batch_without_deferrals_is_still_marked_complete(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        ch.get_batch_counts.return_value = (1, 1, 0)
        executor.process_batch_iter.return_value = iter([self._complete(1)])
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        assert ch.write_batch_status.call_args.args[1] == "complete"

    def test_turn_reports_deferred_rows(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock()] * 3, []]
        ch.get_batch_counts.return_value = (3, 1, 0)
        executor.process_batch_iter.return_value = iter(
            [self._complete(1), self._deferred(2), self._deferred(3)]
        )
        service = _make_service(ch_mock=ch, executor_mock=executor)

        assert run_batch_to_end(service, BATCH_1) == BatchTurn(
            TurnStatus.DEFERRED, deferred_rows=2, results_written=1
        )

    def test_page_deferred_by_a_stop_interrupts_the_turn(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock()] * 2, []]
        service = _make_service(ch_mock=ch, executor_mock=executor)
        stopping = Deferred(
            BATCH_1, UUID(int=2), "model-1", reason=DeferralReason.STOPPING
        )

        def page(rows, database=None):
            service.stop()  # SIGTERM arrives while the page runs
            return iter([self._complete(1), stopping])

        executor.process_batch_iter.side_effect = page

        assert run_batch_to_end(service, BATCH_1) == BatchTurn(
            TurnStatus.INTERRUPTED, deferred_rows=1, results_written=1
        )
        ch.write_batch_status.assert_not_called()

    def test_completed_turn_reports_no_deferred_rows(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        ch.get_batch_counts.return_value = (1, 1, 0)
        executor.process_batch_iter.return_value = iter([self._complete(1)])
        service = _make_service(ch_mock=ch, executor_mock=executor)

        assert run_batch_to_end(service, BATCH_1) == BatchTurn(
            TurnStatus.COMPLETED, results_written=1
        )


class TestIdleWait:
    def _service(self, mocker, ch, turns):
        stop_event = threading.Event()
        calls = []

        def record_wait(timeout):
            calls.append(("wait", timeout))
            return False

        mocker.patch.object(stop_event, "wait", side_effect=record_wait)
        service = OneTenantService(
            ch, MagicMock(), 7, worker_info=WORKER_INFO, stop_event=stop_event
        )
        mocker.patch.object(service.tenant, "process_batch_page", side_effect=turns)
        return service, calls

    def test_waits_when_every_batch_in_a_pass_deferred(self, mocker):
        ch = MagicMock()
        service, calls = self._service(
            mocker,
            ch,
            [BatchTurn(TurnStatus.DEFERRED, 1), BatchTurn(TurnStatus.DEFERRED, 4)],
        )

        def poll():
            calls.append(("poll",))
            if len([c for c in calls if c[0] == "poll"]) > 1:
                service.stop()
                return []
            return _pending(BATCH_1, BATCH_2)

        ch.get_pending_batches.side_effect = poll

        service.run()

        assert calls[:3] == [("poll",), ("wait", 7), ("poll",)]

    def test_does_not_wait_when_some_batch_progressed(self, mocker):
        ch = MagicMock()
        service, calls = self._service(
            mocker,
            ch,
            [BatchTurn(TurnStatus.DEFERRED, 1), BatchTurn(TurnStatus.COMPLETED)],
        )

        def poll():
            calls.append(("poll",))
            if len([c for c in calls if c[0] == "poll"]) > 1:
                service.stop()
                return []
            return _pending(BATCH_1, BATCH_2)

        ch.get_pending_batches.side_effect = poll

        service.run()

        assert calls[:2] == [("poll",), ("poll",)]

    def test_does_not_wait_when_a_deferred_turn_wrote_results(self, mocker):
        ch = MagicMock()
        service, calls = self._service(
            mocker,
            ch,
            [BatchTurn(TurnStatus.DEFERRED, deferred_rows=1, results_written=3)],
        )

        def poll():
            calls.append(("poll",))
            if len([c for c in calls if c[0] == "poll"]) > 1:
                service.stop()
                return []
            return _pending(BATCH_1)

        ch.get_pending_batches.side_effect = poll

        service.run()

        assert calls[:2] == [("poll",), ("poll",)]

    def test_pages_of_a_progressing_batch_do_not_wait(self, mocker):
        stop_event = threading.Event()
        waits = mocker.patch.object(stop_event, "wait", return_value=False)
        ch = MagicMock()
        ch.batch_page_size = 1
        second = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock(), second], [second]]
        ch.get_batch_counts.return_value = (2, 2, 0)
        executor = MagicMock()
        executor.process_batch_iter.side_effect = [
            iter([_complete(1)]),
            iter([_complete(2)]),
        ]
        service = OneTenantService(
            ch, executor, 7, worker_info=WORKER_INFO, stop_event=stop_event
        )

        def poll():
            if ch.get_pending_batches.call_count > 2:
                service.stop()
                return []
            return _pending(BATCH_1)

        ch.get_pending_batches.side_effect = poll

        service.run()

        # A pass gives the batch one page; passes that wrote follow each other
        # without a wait: page 1, then page 2, which completes it.
        assert ch.write_results.call_count == 2
        ch.write_batch_status.assert_called_once()
        # The only wait is the idle one after the last, empty poll.
        assert waits.call_count == 1

    def test_forgets_batch_state_older_than_its_retention(self):
        ch = MagicMock()
        ch.get_pending_batches.return_value = []
        worker = _make_service(ch_mock=ch).tenant
        old = time.monotonic() - BATCH_STATE_RETENTION_SECONDS - 1
        recent = time.monotonic()
        worker._started_batches.update({BATCH_1: old, BATCH_2: recent})
        worker._quarantined.update({BATCH_1: old, BATCH_2: recent})
        worker._failures.update({BATCH_1: (2, old), BATCH_2: (1, recent)})

        worker.take_tenant_turn()

        # A batch missing from one size-limited fetch is still remembered.
        assert list(worker._started_batches) == [BATCH_2]
        assert list(worker._quarantined) == [BATCH_2]
        assert list(worker._failures) == [BATCH_2]

    def test_waits_when_every_batch_in_a_pass_was_interrupted(self, mocker):
        ch = MagicMock()
        service, calls = self._service(mocker, ch, [BatchTurn(TurnStatus.INTERRUPTED)])

        def poll():
            calls.append(("poll",))
            if len([c for c in calls if c[0] == "poll"]) > 1:
                service.stop()
                return []
            return _pending(BATCH_1)

        ch.get_pending_batches.side_effect = poll

        service.run()

        assert calls[:3] == [("poll",), ("wait", 7), ("poll",)]

    def test_stop_ends_an_idle_wait_promptly(self, mocker):
        ch = MagicMock()
        polled = threading.Event()
        ch.get_pending_batches.side_effect = lambda: polled.set() or []
        service = _make_service(ch_mock=ch, poll_interval=30)
        # Signal handlers can only be installed from the main thread.
        mocker.patch.object(service, "_install_signal_handlers")
        worker = threading.Thread(target=service.run)

        worker.start()
        assert polled.wait(timeout=1)
        service.stop()
        worker.join(timeout=1)

        assert not worker.is_alive()


class TestStopBetweenPages:
    def test_stop_ends_the_turn_before_the_next_page(self):
        ch = MagicMock()
        ch.batch_page_size = 1
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock(), MagicMock()], [MagicMock()]]
        service = _make_service(ch_mock=ch, executor_mock=executor)
        result = LLMResult(BATCH_1, UUID(int=1), '{"output_text":"ok"}', "complete", "")

        def first_page(rows, database=None):
            service.stop()  # SIGTERM arrives while the first page runs
            return iter([result])

        executor.process_batch_iter.side_effect = first_page

        assert run_batch_to_end(service, BATCH_1) == BatchTurn(
            TurnStatus.INTERRUPTED, results_written=1
        )
        assert ch.get_batch_rows.call_count == 1
        ch.write_results.assert_called_once_with([result])
        ch.write_batch_status.assert_not_called()


class TestStopFlushesResults:
    def _service(self, outcomes):
        ch = MagicMock()
        ch.batch_page_size = 3
        ch.get_batch_rows.return_value = [MagicMock() for _ in range(4)]
        executor = MagicMock()
        service = _make_service(ch_mock=ch, executor_mock=executor)
        executor.process_batch_iter.side_effect = lambda rows, database=None: outcomes(
            service
        )
        return service, ch

    def test_held_results_are_written_at_the_flush_point(self):
        results = [_complete(1), _complete(2), _complete(3)]
        written_at_flush: list = []

        def outcomes(service):
            yield results[0]
            service.stop()  # SIGTERM while a slow call is still in flight
            yield FLUSH
            written_at_flush.extend(c.args[0] for c in ch.write_results.call_args_list)
            yield results[1]
            yield results[2]

        service, ch = self._service(outcomes)

        service.process_batch_page(BATCH_1)

        # The held result is written at the flush point, before the slow call
        # returns, and each later result as it arrives.
        assert written_at_flush == [[results[0]]]
        written = [c.args[0] for c in ch.write_results.call_args_list]
        assert written == [[results[0]], [results[1]], [results[2]]]

    def test_a_flush_point_with_nothing_held_writes_nothing(self):
        def outcomes(service):
            service.stop()
            yield FLUSH

        service, ch = self._service(outcomes)

        service.process_batch_page(BATCH_1)

        ch.write_results.assert_not_called()


class TestBatchPaging:
    def test_processes_multiple_pages(self):
        ch = MagicMock()
        ch.batch_page_size = 2
        executor = MagicMock()
        page1_rows = [MagicMock(), MagicMock()]
        page2_rows = [MagicMock()]
        ch.get_batch_rows.side_effect = [page1_rows + page2_rows, page2_rows]

        page1_results = [
            LLMResult(BATCH_1, UUID(int=1), '{"output_text":"a"}', "complete", ""),
            LLMResult(BATCH_1, UUID(int=2), '{"output_text":"b"}', "complete", ""),
        ]
        page2_results = [
            LLMResult(BATCH_1, UUID(int=3), '{"output_text":"c"}', "failed", "err"),
        ]
        executor.process_batch_iter.side_effect = [
            iter(page1_results),
            iter(page2_results),
        ]
        ch.get_batch_counts.return_value = (3, 2, 1)
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turn = run_batch_to_end(service, BATCH_1)

        # The second page is the last, so it completes the batch without a third
        # fetch.
        assert turn.status is TurnStatus.COMPLETED
        assert ch.get_batch_rows.call_count == 2
        assert [c.args[0] for c in executor.process_batch_iter.call_args_list] == [
            page1_rows,
            page2_rows,
        ]
        assert ch.write_results.call_count == 2

    def test_empty_batch_does_not_call_executor(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.return_value = []
        ch.get_batch_counts.return_value = (0, 0, 0)
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        executor.process_batch_iter.assert_not_called()
        ch.write_results.assert_not_called()

    def test_single_page_batch(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        result = LLMResult(BATCH_1, UUID(int=1), '{"output_text":"ok"}', "complete", "")
        ch.get_batch_counts.return_value = (1, 1, 0)
        executor.process_batch_iter.return_value = iter([result])
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turn = service.process_batch_page(BATCH_1)

        # One short page completes the batch in the same turn.
        assert turn == BatchTurn(TurnStatus.COMPLETED, results_written=1)
        assert ch.get_batch_rows.call_count == 1
        assert executor.process_batch_iter.call_count == 1
        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 1, 1, 0)


def _complete(row: int) -> LLMResult:
    return LLMResult(BATCH_1, UUID(int=row), '{"output_text":"ok"}', "complete", "")


def _logged_events(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "llm_worker.main"]


class TestProcessBatchPage:
    def test_each_call_processes_one_page_and_the_last_completes(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.main")
        ch = MagicMock()
        ch.batch_page_size = 1
        first, second = MagicMock(), MagicMock()
        # The fetch returns the next row too while one remains.
        ch.get_batch_rows.side_effect = [[first, second], [second]]
        ch.get_batch_counts.return_value = (2, 2, 0)
        executor = MagicMock()
        executor.process_batch_iter.side_effect = [
            iter([_complete(1)]),
            iter([_complete(2)]),
        ]
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turns = [service.process_batch_page(BATCH_1) for _ in range(2)]

        assert [t.status for t in turns] == [
            TurnStatus.PAGE_WRITTEN,
            TurnStatus.COMPLETED,
        ]
        # The row past the page isn't processed until its own page.
        assert [c.args[0] for c in executor.process_batch_iter.call_args_list] == [
            [first],
            [second],
        ]
        assert ch.write_results.call_count == 2
        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 2, 2, 0)
        events = _logged_events(caplog)
        assert events.count("batch_started") == 1
        assert "batch_completed" in events
        assert "batch_recovering" not in events

    def test_a_full_last_page_completes_the_batch_in_the_same_turn(self):
        ch = MagicMock()
        ch.batch_page_size = 2
        # Four rows: the first fetch returns the page and one row past it; the
        # second returns a full page with nothing past it.
        ch.get_batch_rows.side_effect = [
            [MagicMock(), MagicMock(), MagicMock()],
            [MagicMock(), MagicMock()],
        ]
        ch.get_batch_counts.return_value = (4, 4, 0)
        executor = MagicMock()
        executor.process_batch_iter.side_effect = [
            iter([_complete(1), _complete(2)]),
            iter([_complete(3), _complete(4)]),
        ]
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turns = [service.process_batch_page(BATCH_1) for _ in range(2)]

        assert turns == [
            BatchTurn(TurnStatus.PAGE_WRITTEN, results_written=2),
            BatchTurn(TurnStatus.COMPLETED, results_written=2),
        ]
        assert ch.get_batch_rows.call_count == 2
        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 4, 4, 0)

    def test_a_short_last_page_completes_the_batch_in_the_same_turn(self):
        ch = MagicMock()
        ch.batch_page_size = 2
        ch.get_batch_rows.side_effect = [
            [MagicMock(), MagicMock(), MagicMock()],
            [MagicMock()],
        ]
        ch.get_batch_counts.return_value = (3, 3, 0)
        executor = MagicMock()
        executor.process_batch_iter.side_effect = [
            iter([_complete(1), _complete(2)]),
            iter([_complete(3)]),
        ]
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turns = [service.process_batch_page(BATCH_1) for _ in range(2)]

        assert turns == [
            BatchTurn(TurnStatus.PAGE_WRITTEN, results_written=2),
            BatchTurn(TurnStatus.COMPLETED, results_written=1),
        ]
        assert ch.get_batch_rows.call_count == 2
        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 3, 3, 0)

    def test_a_short_page_with_deferred_rows_does_not_complete(self):
        ch = MagicMock()
        ch.batch_page_size = 100
        ch.get_batch_rows.return_value = [MagicMock(), MagicMock()]
        ch.get_batch_counts.return_value = (2, 1, 0)
        executor = MagicMock()
        executor.process_batch_iter.return_value = iter(
            [_complete(1), Deferred(BATCH_1, UUID(int=2), "model-1")]
        )
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turn = service.process_batch_page(BATCH_1)

        assert turn.status is TurnStatus.DEFERRED
        ch.write_batch_status.assert_not_called()

    def test_a_page_with_deferred_rows_ends_the_turn(self):
        ch = MagicMock()
        ch.get_batch_rows.return_value = [MagicMock(), MagicMock()]
        ch.get_batch_counts.return_value = (2, 1, 0)
        executor = MagicMock()
        executor.process_batch_iter.return_value = iter(
            [_complete(1), Deferred(BATCH_1, UUID(int=2), "model-1")]
        )
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turn = service.process_batch_page(BATCH_1)

        assert turn == BatchTurn(TurnStatus.DEFERRED, deferred_rows=1, results_written=1)
        ch.write_batch_status.assert_not_called()

    def test_stopping_worker_fetches_no_page(self):
        ch = MagicMock()
        service = _make_service(ch_mock=ch)
        service.stop()

        turn = service.process_batch_page(BATCH_1)

        assert turn.status is TurnStatus.INTERRUPTED
        ch.get_batch_rows.assert_not_called()

    def test_batch_with_results_but_no_rows_left_is_recovered(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.main")
        ch = MagicMock()
        ch.get_batch_rows.return_value = []
        ch.get_batch_counts.return_value = (3, 2, 1)
        service = _make_service(ch_mock=ch)

        turn = service.process_batch_page(BATCH_1)

        assert turn.status is TurnStatus.COMPLETED
        assert "batch_recovering" in _logged_events(caplog)
        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 3, 2, 1)


class TestBatchStatusWrite:
    def test_writes_complete_status_all_success(self):
        ch = MagicMock()
        executor = MagicMock()
        results = [
            LLMResult(BATCH_1, UUID(int=1), '{"output_text":"a"}', "complete", ""),
            LLMResult(BATCH_1, UUID(int=2), '{"output_text":"b"}', "complete", ""),
        ]
        ch.get_batch_rows.side_effect = [[MagicMock(), MagicMock()], []]
        ch.get_batch_counts.return_value = (2, 2, 0)
        executor.process_batch_iter.return_value = iter(results)
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 2, 2, 0)

    def test_writes_complete_status_with_failures(self):
        ch = MagicMock()
        executor = MagicMock()
        results = [
            LLMResult(BATCH_1, UUID(int=1), '{"output_text":"a"}', "complete", ""),
            LLMResult(BATCH_1, UUID(int=2), "", "failed", "err"),
            LLMResult(BATCH_1, UUID(int=3), '{"output_text":"c"}', "complete", ""),
        ]
        ch.get_batch_rows.side_effect = [[MagicMock(), MagicMock(), MagicMock()], []]
        ch.get_batch_counts.return_value = (3, 2, 1)
        executor.process_batch_iter.return_value = iter(results)
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 3, 2, 1)

    def test_empty_batch_with_no_results_writes_complete_status(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.return_value = []
        ch.get_batch_counts.return_value = (0, 0, 0)
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 0, 0, 0)

    def test_recovers_batch_with_all_results_already_written(self):
        ch = MagicMock()
        executor = MagicMock()
        ch.get_batch_rows.return_value = []
        ch.get_batch_counts.return_value = (3, 2, 1)
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        executor.process_batch_iter.assert_not_called()
        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 3, 2, 1)

    def test_retries_on_clickhouse_error(self):
        ch = MagicMock()
        executor = MagicMock()
        result = LLMResult(BATCH_1, UUID(int=1), '{"output_text":"ok"}', "complete", "")
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        ch.get_batch_counts.return_value = (1, 1, 0)
        executor.process_batch_iter.return_value = iter([result])
        ch.write_batch_status.side_effect = [
            ClickHouseError("connection lost"),
            None,
        ]
        service = _make_service(ch_mock=ch, executor_mock=executor, poll_interval=0.01)

        run_batch_to_end(service, BATCH_1)

        assert ch.write_batch_status.call_count == 2

    def test_propagates_non_clickhouse_error(self):
        ch = MagicMock()
        executor = MagicMock()
        result = LLMResult(BATCH_1, UUID(int=1), '{"output_text":"ok"}', "complete", "")
        ch.get_batch_rows.side_effect = [[MagicMock()], []]
        ch.get_batch_counts.return_value = (1, 1, 0)
        executor.process_batch_iter.return_value = iter([result])
        ch.write_batch_status.side_effect = RuntimeError("bug")
        service = _make_service(ch_mock=ch, executor_mock=executor, poll_interval=0.01)

        with pytest.raises(RuntimeError, match="bug"):
            run_batch_to_end(service, BATCH_1)

    def test_multi_page_writes_single_status(self):
        ch = MagicMock()
        executor = MagicMock()
        page1_results = [
            LLMResult(BATCH_1, UUID(int=1), '{"output_text":"a"}', "complete", ""),
            LLMResult(BATCH_1, UUID(int=2), '{"output_text":"b"}', "complete", ""),
        ]
        page2_results = [
            LLMResult(BATCH_1, UUID(int=3), "", "failed", "err"),
        ]
        ch.batch_page_size = 2
        ch.get_batch_rows.side_effect = [
            [MagicMock(), MagicMock(), MagicMock()],
            [MagicMock()],
        ]
        executor.process_batch_iter.side_effect = [
            iter(page1_results),
            iter(page2_results),
        ]
        ch.get_batch_counts.return_value = (3, 2, 1)
        service = _make_service(ch_mock=ch, executor_mock=executor)

        run_batch_to_end(service, BATCH_1)

        ch.write_batch_status.assert_called_once_with(BATCH_1, "complete", 3, 2, 1)


def _service_config(mocker, max_workers=20):
    return mocker.MagicMock(
        max_workers=max_workers,
        throttle_pause_min_seconds=1.0,
        throttle_pause_max_seconds=60.0,
        throttle_max_row_age_seconds=600,
    )


class TestTenantClientFactory:
    def test_binds_each_client_to_its_database_with_the_configured_limits(
        self, mocker
    ):
        client = mocker.patch("llm_worker.main.ClickHouseClient")
        config = mocker.MagicMock(
            pending_batch_limit=7, batch_page_size=40, deadline_grace_seconds=90
        )

        tenant_client_factory(config)("tenant_x")

        client.assert_called_once_with(
            config.clickhouse,
            "tenant_x",
            pending_batch_limit=7,
            batch_page_size=40,
            deadline_grace_seconds=90,
        )

    def test_run_gives_the_registry_the_factory_and_the_pinned_database(self, mocker):
        config = _service_config(mocker)
        config.database = "otel_traces"
        config.pending_batch_limit = 7
        config.batch_page_size = 40
        config.deadline_grace_seconds = 90
        mocker.patch("llm_worker.main.load_config", return_value=config)
        mocker.patch(
            "llm_worker.main.load_provider_config",
            return_value=BedrockConfig(region="us-east-1"),
        )
        client = mocker.patch("llm_worker.main.ClickHouseClient")
        registry = mocker.patch("llm_worker.main.TenantRegistry")
        mocker.patch("llm_worker.main.create_provider")
        mocker.patch("llm_worker.main.BatchExecutor")
        mocker.patch("llm_worker.main.LLMWorkerService")

        run()

        assert registry.call_args.kwargs["pinned"] == "otel_traces"
        connect = registry.call_args.args[1]
        client.reset_mock()
        connect("tenant_x")
        assert client.call_args.args[1] == "tenant_x"
        # The limits reach each tenant's client, so its pending order uses the
        # same grace as the close-out check.
        assert client.call_args.kwargs == {
            "pending_batch_limit": 7,
            "batch_page_size": 40,
            "deadline_grace_seconds": 90,
        }


class TestRunStartup:
    def test_run_sizes_the_provider_from_max_workers(self, mocker):
        mocker.patch(
            "llm_worker.main.load_config",
            return_value=_service_config(mocker, max_workers=37),
        )
        mocker.patch(
            "llm_worker.main.load_provider_config",
            return_value=BedrockConfig(region="us-east-1"),
        )
        mocker.patch("llm_worker.main.ClickHouseClient")
        create_provider = mocker.patch("llm_worker.main.create_provider")
        mocker.patch("llm_worker.main.BatchExecutor")
        mocker.patch("llm_worker.main.LLMWorkerService")

        run()

        assert create_provider.call_args.kwargs["max_concurrency"] == 37

    def test_run_passes_the_provider_capabilities(self, mocker):
        mocker.patch(
            "llm_worker.main.load_config", return_value=_service_config(mocker)
        )
        provider_config = mocker.MagicMock(cloud="aws", provider="bedrock")
        mocker.patch(
            "llm_worker.main.load_provider_config", return_value=provider_config
        )
        mocker.patch("llm_worker.main.ClickHouseClient")
        provider = mocker.MagicMock(capabilities=("output_format", "thinking"))
        mocker.patch("llm_worker.main.create_provider", return_value=provider)
        mock_service_cls = mocker.patch("llm_worker.main.LLMWorkerService")

        run()

        # The consumer resolves the deployment's model pool and the models it can
        # offer from this marker, so swapped fields would silently mislead it.
        assert mock_service_cls.call_args.kwargs["worker_info"] == WorkerInfo(
            "aws", "bedrock", ("output_format", "thinking")
        )
        mock_service_cls.return_value.run.assert_called_once()

    def test_run_shares_one_stop_event_and_a_throttle_gate(self, mocker):
        mocker.patch(
            "llm_worker.main.load_config", return_value=_service_config(mocker)
        )
        mocker.patch(
            "llm_worker.main.load_provider_config",
            return_value=mocker.MagicMock(cloud="aws", provider="bedrock"),
        )
        mocker.patch("llm_worker.main.ClickHouseClient")
        mocker.patch("llm_worker.main.create_provider")
        executor_cls = mocker.patch("llm_worker.main.BatchExecutor")
        service_cls = mocker.patch("llm_worker.main.LLMWorkerService")

        run()

        executor_kwargs = executor_cls.call_args.kwargs
        assert isinstance(executor_kwargs["throttle_gate"], ThrottleGate)
        assert executor_kwargs["max_row_age_seconds"] == 600
        assert isinstance(executor_kwargs["stop_event"], threading.Event)
        assert (
            executor_kwargs["stop_event"] is service_cls.call_args.kwargs["stop_event"]
        )


class TestWorkerInfoPublishing:
    """The worker publishes at startup and republishes every interval, so the
    capabilities land once the chart's migration adds the column."""

    def _service(self, mocker, ch):
        clock = mocker.patch("llm_worker.main.time.monotonic", return_value=1000.0)
        return _make_service(ch_mock=ch), clock

    def test_publishes_at_startup(self, mocker):
        ch = MagicMock()
        service, _ = self._service(mocker, ch)

        service._maybe_publish_worker_info()

        ch.write_worker_info.assert_called_once_with(
            "aws", "bedrock", ("output_format", "thinking")
        )

    def test_waits_for_the_interval(self, mocker):
        ch = MagicMock()
        service, clock = self._service(mocker, ch)
        service._maybe_publish_worker_info()

        clock.return_value = 1000.0 + WORKER_INFO_REPUBLISH_SECONDS - 1
        service._maybe_publish_worker_info()

        assert ch.write_worker_info.call_count == 1

    def test_republishes_after_the_interval_even_after_a_successful_write(self, mocker):
        ch = MagicMock()
        service, clock = self._service(mocker, ch)
        service._maybe_publish_worker_info()

        clock.return_value = 1000.0 + WORKER_INFO_REPUBLISH_SECONDS
        service._maybe_publish_worker_info()
        clock.return_value = 1000.0 + 2 * WORKER_INFO_REPUBLISH_SECONDS
        service._maybe_publish_worker_info()

        assert ch.write_worker_info.call_count == 3

    def test_a_failed_publish_is_retried_sooner(self, mocker):
        ch = MagicMock()
        ch.write_worker_info.side_effect = [RuntimeError("boom"), None, None]
        service, clock = self._service(mocker, ch)

        service._maybe_publish_worker_info()
        clock.return_value = 1000.0 + WORKER_INFO_RETRY_SECONDS - 1
        service._maybe_publish_worker_info()
        assert ch.write_worker_info.call_count == 1

        clock.return_value = 1000.0 + WORKER_INFO_RETRY_SECONDS
        service._maybe_publish_worker_info()
        assert ch.write_worker_info.call_count == 2

        # After the retry succeeds, the regular interval applies again.
        clock.return_value = (
            1000.0 + WORKER_INFO_RETRY_SECONDS + WORKER_INFO_REPUBLISH_SECONDS - 1
        )
        service._maybe_publish_worker_info()
        assert ch.write_worker_info.call_count == 2

    def test_a_failed_publish_does_not_stop_the_poll_loop(self, mocker):
        ch = MagicMock()
        ch.write_worker_info.side_effect = RuntimeError("boom")
        service, _ = self._service(mocker, ch)

        def stop_after_first_poll():
            service.stop()
            return []

        ch.get_pending_batches.side_effect = stop_after_first_poll

        service.run()

        ch.write_worker_info.assert_called_once()
        ch.get_pending_batches.assert_called_once()

    def test_a_stopping_worker_does_not_publish(self, mocker):
        ch = MagicMock()
        service, clock = self._service(mocker, ch)
        service._maybe_publish_worker_info()

        service.stop()
        clock.return_value = 1000.0 + WORKER_INFO_REPUBLISH_SECONDS
        service._maybe_publish_worker_info()

        ch.write_worker_info.assert_called_once()

    def test_republishes_between_pages_of_a_long_batch(self, mocker):
        ch = MagicMock()
        ch.batch_page_size = 1
        ch.get_batch_rows.side_effect = [[MagicMock(), MagicMock()], [MagicMock()]]
        ch.get_batch_counts.return_value = (2, 2, 0)
        clock = mocker.patch("llm_worker.main.time.monotonic", return_value=1000.0)
        page_finished_at = iter(
            [1000.0 + 1, 1000.0 + WORKER_INFO_REPUBLISH_SECONDS + 1]
        )

        def process_page(rows, database=None):
            # The second page finishes after the interval has elapsed.
            clock.return_value = next(page_finished_at)
            return iter(())

        executor = MagicMock()
        executor.process_batch_iter.side_effect = process_page
        service = _make_service(ch_mock=ch, executor_mock=executor)
        service._maybe_publish_worker_info()

        run_batch_to_end(service, BATCH_1)

        assert ch.write_worker_info.call_count == 2


class TestPollLoopErrorHandling:
    """A failing batch ends its tenant's turn, and is set aside only after
    repeated failures that aren't transient."""

    @staticmethod
    def _worker(pending, failing: dict[UUID, Exception]):
        ch = MagicMock()
        ch.database = "tenant_a"
        ch.get_pending_batches.side_effect = lambda: pending()

        def get_batch_rows(batch_id):
            if batch_id in failing:
                raise failing[batch_id]
            return []

        ch.get_batch_rows.side_effect = get_batch_rows
        ch.get_batch_counts.return_value = (1, 1, 0)
        ch.fail_remaining_rows.return_value = 1
        return _make_service(ch_mock=ch).tenant, ch

    @staticmethod
    def _errors(caplog):
        return [r for r in caplog.records if r.getMessage() == "tenant_error"]

    @staticmethod
    def _fetched(ch):
        return [c.args[0] for c in ch.get_batch_rows.call_args_list]

    def test_a_failing_batch_ends_the_tenants_turn(self, caplog):
        worker, ch = self._worker(
            lambda: _pending(BATCH_1, BATCH_2), {BATCH_1: RuntimeError("bug")}
        )

        turn = worker.take_tenant_turn()

        assert turn.errored and not turn.wrote
        assert self._fetched(ch) == [BATCH_1]  # batch 2 waits for the next pass
        (error,) = self._errors(caplog)
        assert (error.batch_id, error.error_type) == (str(BATCH_1), "RuntimeError")
        assert (error.consecutive_failures, error.quarantined) == (1, False)
        assert "bug" not in caplog.text

    def test_a_failing_close_out_does_not_end_the_turn(self):
        worker, ch = self._worker(
            lambda: [PendingBatch(BATCH_1, 500, True), PendingBatch(BATCH_2, -100, True)],
            {},
        )
        ch.fail_remaining_rows.side_effect = RuntimeError("bug")

        turn = worker.take_tenant_turn()

        ch.fail_remaining_rows.assert_called_once_with(BATCH_1, DEADLINE_PASSED_ERROR)
        assert self._fetched(ch) == [BATCH_2]
        assert turn.errored

    def test_a_batch_is_set_aside_after_three_failures(self, caplog):
        worker, ch = self._worker(
            lambda: _pending(BATCH_1), {BATCH_1: RuntimeError("bug")}
        )

        for _ in range(4):
            worker.take_tenant_turn()

        assert self._fetched(ch) == [BATCH_1] * 3  # not fetched on the 4th turn
        assert [(e.consecutive_failures, e.quarantined) for e in self._errors(caplog)] == [
            (1, False),
            (2, False),
            (3, True),
        ]

    def test_a_success_resets_the_count(self):
        failing = {BATCH_1: RuntimeError("bug")}
        worker, ch = self._worker(lambda: _pending(BATCH_1), failing)

        worker.take_tenant_turn()
        worker.take_tenant_turn()
        del failing[BATCH_1]
        worker.take_tenant_turn()  # succeeds
        failing[BATCH_1] = RuntimeError("bug")
        worker.take_tenant_turn()
        worker.take_tenant_turn()
        worker.take_tenant_turn()

        # Two failures, a success, then three more fetches: still not set aside.
        assert self._fetched(ch).count(BATCH_1) == 6

    def test_transient_errors_never_set_a_batch_aside(self, caplog):
        worker, ch = self._worker(
            lambda: _pending(BATCH_1), {BATCH_1: OperationalError("connection reset")}
        )

        for _ in range(5):
            worker.take_tenant_turn()

        assert self._fetched(ch) == [BATCH_1] * 5
        assert {(e.transient, e.consecutive_failures) for e in self._errors(caplog)} == {
            (True, 0)
        }

    def test_a_set_aside_batch_is_closed_out_once_its_grace_passes(self, mocker):
        clock = {"now": 1000.0}
        mocker.patch("llm_worker.main.time.monotonic", side_effect=lambda: clock["now"])
        due = {"seconds_past": -100}
        worker, ch = self._worker(
            lambda: [PendingBatch(BATCH_1, due["seconds_past"], True)],
            {BATCH_1: RuntimeError("bug")},
        )
        for _ in range(3):
            worker.take_tenant_turn()
        ch.get_batch_rows.reset_mock()

        worker.take_tenant_turn()  # still inside its deadline: skipped
        due["seconds_past"] = 500
        worker.take_tenant_turn()  # due, but inside the retry wait: skipped
        ch.fail_remaining_rows.assert_not_called()
        clock["now"] += CLOSE_OUT_RETRY_SECONDS
        turn = worker.take_tenant_turn()

        ch.get_batch_rows.assert_not_called()
        ch.fail_remaining_rows.assert_called_once_with(BATCH_1, DEADLINE_PASSED_ERROR)
        assert ch.write_batch_status.call_args.args[:2] == (BATCH_1, "complete")
        assert turn.completed
        assert BATCH_1 not in worker._quarantined

    def test_a_set_aside_batch_whose_close_out_keeps_failing_is_retried_after_the_wait(
        self, mocker
    ):
        clock = {"now": 1000.0}
        mocker.patch("llm_worker.main.time.monotonic", side_effect=lambda: clock["now"])
        worker, ch = self._worker(
            lambda: [PendingBatch(BATCH_1, 500, True), PendingBatch(BATCH_2, -100, True)],
            {},
        )
        ch.fail_remaining_rows.side_effect = RuntimeError("bug")

        for _ in range(3):
            worker.take_tenant_turn()
        assert ch.fail_remaining_rows.call_count == 3
        assert BATCH_1 in worker._quarantined

        worker.take_tenant_turn()  # set aside: not attempted
        assert ch.fail_remaining_rows.call_count == 3

        clock["now"] += CLOSE_OUT_RETRY_SECONDS
        worker.take_tenant_turn()
        assert ch.fail_remaining_rows.call_count == 4
        # The on-time batch got its page in every turn.
        assert self._fetched(ch) == [BATCH_2] * 5

    def test_a_set_aside_batch_missing_from_one_fetch_stays_set_aside(self):
        fetch = {"batches": _pending(BATCH_1)}
        worker, ch = self._worker(lambda: fetch["batches"], {BATCH_1: RuntimeError("bug")})
        for _ in range(3):
            worker.take_tenant_turn()
        ch.get_batch_rows.reset_mock()

        fetch["batches"] = _pending(BATCH_2)  # batch 1 falls outside the fetch limit
        worker.take_tenant_turn()
        fetch["batches"] = _pending(BATCH_1, BATCH_2)
        worker.take_tenant_turn()

        assert BATCH_1 not in self._fetched(ch)


class TestSigtermDuringThrottlePause:
    def test_sigterm_during_a_pause_stops_promptly_without_calls(self):
        """Real executor and gate: rows for a paused model are deferred, not
        failed or called, and run() returns promptly after SIGTERM."""
        stop_event = threading.Event()
        gate = ThrottleGate(30.0, 30.0)
        gate.on_throttle("model-1", call_started_at=gate.now())
        provider = MagicMock()
        executor = BatchExecutor(
            provider,
            3,
            5,
            0,
            throttle_gate=gate,
            stop_event=stop_event,
            max_row_age_seconds=600,
        )
        ch = MagicMock()
        ch.get_pending_batches.return_value = _pending(BATCH_1)
        ch.get_batch_rows.return_value = [
            LLMInput(BATCH_1, UUID(int=i), "model-1", "hello", "{}", "")
            for i in range(3)
        ]
        ch.get_batch_counts.return_value = (3, 0, 0)
        # A short poll interval: the timer raises SIGTERM on its own thread, which
        # doesn't interrupt the main thread's idle wait.
        service = OneTenantService(
            ch, executor, 0.05, worker_info=WORKER_INFO, stop_event=stop_event
        )
        timer = threading.Timer(0.2, signal.raise_signal, [signal.SIGTERM])

        timer.start()
        started = time.monotonic()
        service.run()
        elapsed = time.monotonic() - started
        timer.join()

        assert elapsed < 2
        provider.complete.assert_not_called()
        ch.write_results.assert_not_called()  # no failed rows
        ch.write_batch_status.assert_not_called()  # batch stays pending


class TestPassMovesPastAPausedBatch:
    def test_second_batch_progresses_while_the_first_is_on_a_paused_model(self):
        gate = ThrottleGate(30.0, 30.0)
        gate.on_throttle("paused-model", call_started_at=gate.now())
        provider = MagicMock()
        provider.complete.return_value = LLMResponse({"output_text": "ok"}, 0, 0)
        stop_event = threading.Event()
        executor = BatchExecutor(
            provider,
            2,
            1,
            0,
            throttle_gate=gate,
            stop_event=stop_event,
            max_row_age_seconds=600,
        )
        paused_row = LLMInput(BATCH_1, UUID(int=1), "paused-model", "a", "{}", "")
        pages = {
            BATCH_1: [[paused_row] for _ in range(3)],
            BATCH_2: [
                [
                    LLMInput(BATCH_2, UUID(int=2), "other-model", "b", "{}", ""),
                    LLMInput(BATCH_2, UUID(int=3), "other-model", "c", "{}", ""),
                ],
                [LLMInput(BATCH_2, UUID(int=3), "other-model", "c", "{}", "")],
            ],
        }
        fetched: list[UUID] = []

        def get_batch_rows(batch_id):
            fetched.append(batch_id)
            return pages[batch_id].pop(0)

        ch = MagicMock()
        ch.batch_page_size = 1
        ch.get_batch_rows.side_effect = get_batch_rows
        ch.get_batch_counts.return_value = (2, 2, 0)
        service = OneTenantService(
            ch, executor, 30, worker_info=WORKER_INFO, stop_event=stop_event
        )

        def poll():
            if ch.get_pending_batches.call_count > 2:
                service.stop()
                return []
            return _pending(BATCH_1, BATCH_2)

        ch.get_pending_batches.side_effect = poll

        service.run()

        # The paused batch's page defers once. Later passes skip it without
        # fetching its rows while its model stays paused, and the turn goes to
        # the second batch: its two pages, the second of which completes it.
        assert fetched == [BATCH_1, BATCH_2, BATCH_2]
        provider.complete.assert_called()
        written = [r.row_id for c in ch.write_results.call_args_list for r in c.args[0]]
        assert written == [UUID(int=2), UUID(int=3)]
        ch.write_batch_status.assert_called_once_with(BATCH_2, "complete", 2, 2, 0)


class TestPausedBatchSkip:
    """A batch is skipped without a fetch only while every model its last
    deferring page used is paused, and never when it is due to be closed out."""

    @staticmethod
    def _worker(
        pages, paused: set[str], seconds_past: dict[str, int], page_size: int = 1
    ):
        ch = MagicMock()
        ch.batch_page_size = page_size
        ch.get_pending_batches.side_effect = lambda: [
            PendingBatch(BATCH_1, seconds_past["value"], True)
        ]
        ch.get_batch_rows.side_effect = lambda _batch_id: pages.pop(0)
        ch.get_batch_counts.return_value = (3, 0, 0)
        ch.fail_remaining_rows.return_value = 1
        executor = MagicMock()

        def outcomes(rows, database=None):
            # A row on a paused model defers; any other completes.
            return iter(
                Deferred(BATCH_1, row.row_id, row.model_id, DeferralReason.MODEL_PAUSED)
                if row.model_id in paused
                else _complete(row.row_id.int)
                for row in rows
            )

        executor.process_batch_iter.side_effect = outcomes
        service = _make_service(ch_mock=ch, executor_mock=executor)
        executor.model_paused.side_effect = lambda model: model in paused
        return service.tenant, ch

    @staticmethod
    def _row(n: int, model: str) -> LLMInput:
        return LLMInput(BATCH_1, UUID(int=n), model, "p", "{}", "")

    def test_a_page_on_a_paused_and_an_unpaused_model_is_fetched_again(self):
        a, b = self._row(1, "model-a"), self._row(2, "model-b")
        paused = {"model-a"}
        worker, ch = self._worker(
            [[a, b], [a, b]], paused, {"value": -100}, page_size=2
        )

        worker.take_tenant_turn()  # a defers, b completes
        worker.take_tenant_turn()

        assert ch.get_batch_rows.call_count == 2

    def test_a_skip_uses_the_models_of_the_last_deferring_page(self):
        a, b = self._row(1, "model-a"), self._row(2, "model-b")
        paused = {"model-a"}
        worker, ch = self._worker([[a], [b], [b]], paused, {"value": -100})

        worker.take_tenant_turn()  # the page on model-a defers
        paused.clear()
        paused.add("model-b")
        worker.take_tenant_turn()  # the page on model-b defers
        paused.clear()
        paused.add("model-a")
        worker.take_tenant_turn()

        assert ch.get_batch_rows.call_count == 3

    def test_a_page_written_in_full_does_not_lead_to_a_skip(self):
        a = self._row(1, "model-a")
        paused: set[str] = set()
        worker, ch = self._worker([[a, a], [a]], paused, {"value": -100})

        worker.take_tenant_turn()  # written in full, with a row past the page
        paused.add("model-a")  # paused by another batch's throttle
        worker.take_tenant_turn()

        assert ch.get_batch_rows.call_count == 2

    def test_a_batch_past_its_grace_is_closed_out_while_its_model_is_paused(self):
        a = self._row(1, "model-a")
        seconds_past = {"value": -100}
        worker, ch = self._worker([[a]], {"model-a"}, seconds_past)

        worker.take_tenant_turn()  # the page defers
        seconds_past["value"] = 500
        turn = worker.take_tenant_turn()

        ch.fail_remaining_rows.assert_called_once_with(BATCH_1, DEADLINE_PASSED_ERROR)
        assert turn.completed == 1


class TestDeadlineCloseOut:
    def test_logs_the_close_out_and_skips_the_executor(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.main")
        ch = MagicMock()
        ch.database = "tenant_a"
        ch.fail_remaining_rows.return_value = 2
        ch.get_batch_counts.return_value = (3, 1, 2)
        executor = MagicMock()
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turn = service.take_turn(PendingBatch(BATCH_1, 500, False))

        assert turn == BatchTurn(TurnStatus.COMPLETED, results_written=2)
        executor.process_batch_iter.assert_not_called()
        ch.get_batch_rows.assert_not_called()
        (record,) = [r for r in caplog.records if r.getMessage() == "batch_deadline_passed"]
        assert record.database == "tenant_a"
        assert record.batch_id == str(BATCH_1)
        assert record.rows_closed == 2
        assert record.deadline_source == "default"
        assert record.seconds_past_deadline == 500

    def test_a_turn_closes_out_every_overdue_batch_then_takes_a_page(self):
        ch = MagicMock()
        ch.get_pending_batches.return_value = [
            PendingBatch(BATCH_1, 500, True),
            PendingBatch(BATCH_2, 400, True),
            PendingBatch(BATCH_3, -100, True),
        ]
        ch.fail_remaining_rows.return_value = 1
        ch.get_batch_counts.return_value = (1, 1, 0)
        ch.get_batch_rows.return_value = [MagicMock()]
        executor = MagicMock()
        executor.process_batch_iter.return_value = iter([_complete(1)])
        service = _make_service(ch_mock=ch, executor_mock=executor)

        turn = service.take_tenant_turn()

        closed = [c.args[0] for c in ch.fail_remaining_rows.call_args_list]
        assert closed == [BATCH_1, BATCH_2]
        ch.get_batch_rows.assert_called_once_with(BATCH_3)
        # Two close-outs, and the page completes the third batch.
        assert turn == TenantTurn(wrote=True, completed=3)

    def test_an_error_after_close_outs_keeps_what_they_did(self):
        ch = MagicMock()
        ch.get_pending_batches.return_value = [
            PendingBatch(BATCH_1, 500, True),
            PendingBatch(BATCH_2, 400, True),
            PendingBatch(BATCH_3, -100, True),
        ]
        ch.fail_remaining_rows.return_value = 1
        ch.get_batch_counts.return_value = (1, 1, 0)
        ch.get_batch_rows.side_effect = RuntimeError("bug")
        service = _make_service(ch_mock=ch)

        turn = service.take_tenant_turn()

        assert turn == TenantTurn(wrote=True, completed=2, errored=True)

    def test_grace_is_configurable(self):
        ch = MagicMock()
        ch.get_batch_rows.return_value = []
        ch.get_batch_counts.return_value = (0, 0, 0)
        ch.deadline_grace_seconds = 600
        service = OneTenantService(
            ch,
            MagicMock(),
            1,
            worker_info=WORKER_INFO,
            stop_event=threading.Event(),
        )

        service.take_turn(PendingBatch(BATCH_1, 500, True))

        ch.fail_remaining_rows.assert_not_called()
