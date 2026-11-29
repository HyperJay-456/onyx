"""Which chat files PythonTool stages into a sandbox run, under which
names, and the notice the model gets about the rest."""

import json
import logging
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from onyx.agents.tools import ToolInvocation
from onyx.llm.cancellation import CancellationSignal
from onyx.llm.models import ToolResult
from onyx.tools.models import ChatFile, ToolContext
from onyx.tools.tool_implementations.python.models import (
    SandboxPythonRun,
    StagedFile,
)
from onyx.tools.tool_implementations.python.python_tool import (
    PythonTool,
    _build_staging_notice,
    _code_references_file,
    _select_files_for_staging,
)

TOOL_MODULE = "onyx.tools.tool_implementations.python.python_tool"


class _Runs:
    def __init__(self, error: Exception | None = None) -> None:
        self.staged: list[list[StagedFile]] = []
        self._error = error

    def __call__(
        self, _sandbox: object, _ref: object, *, files: list[StagedFile], **_: object
    ) -> SandboxPythonRun:
        self.staged.append(files)
        if self._error is not None:
            raise self._error
        return SandboxPythonRun(
            stdout="",
            stderr="",
            exit_code=0,
            timed_out=False,
            generated_files=[],
            notice=None,
        )

    def names(self) -> list[str]:
        return [f.name for f in self.staged[-1]]


def _run_tool(
    files: list[ChatFile], code: str = "print('hi')", runs: _Runs | None = None
) -> tuple[ToolResult, _Runs]:
    runs = runs or _Runs()
    tool = PythonTool(tool_id=1, chat_session_id=uuid4())
    tool.use_sandbox(MagicMock())
    with patch(f"{TOOL_MODULE}.run_python_in_sandbox", runs):
        result = tool.run(
            invocation=ToolInvocation(
                call_id="test",
                arguments={"code": code},
                cancellation=CancellationSignal(),
                update=lambda _progress: None,
            ),
            context=ToolContext(chat_files=files),
        )
    assert isinstance(result, ToolResult)
    return result, runs


def _result_of(resp: ToolResult) -> dict:
    return json.loads(resp.text)


def _lazy_files(names: list[str], counts: dict[str, int]) -> list[ChatFile]:
    def loader(name: str):
        def load() -> bytes:
            counts[name] += 1
            return b"data"

        return load

    return [ChatFile.lazy_from_filename(filename=n, loader=loader(n)) for n in names]


def test_tool_without_a_sandbox_is_an_error() -> None:
    tool = PythonTool(tool_id=1, chat_session_id=uuid4())
    result = tool.run(
        invocation=ToolInvocation(
            call_id="test",
            arguments={"code": "print(1)"},
            cancellation=CancellationSignal(),
            update=lambda _progress: None,
        ),
        context=ToolContext(),
    )
    assert isinstance(result, ToolResult)
    assert result.is_error


def test_unsafe_filename_sanitized_before_staging() -> None:
    _, runs = _run_tool([ChatFile(filename="../reports/q1.csv", content=b"data")])
    assert runs.names() == ["_reports_q1.csv"]
    assert runs.staged[-1][0].content == b"data"


def test_sanitized_filename_collisions_get_deduped() -> None:
    _, runs = _run_tool(
        [
            ChatFile(filename="a/b.csv", content=b"first"),
            ChatFile(filename="a_b.csv", content=b"second"),
        ]
    )
    assert runs.names() == ["a_b.csv", "a_b_1.csv"]


@patch(f"{TOOL_MODULE}.PYTHON_TOOL_MAX_STAGED_FILES", 2)
def test_staging_caps_file_count_and_keeps_most_recent() -> None:
    files = [ChatFile(filename=f"f{i}.csv", content=f"c{i}".encode()) for i in range(5)]
    resp, runs = _run_tool(files)
    assert runs.names() == ["f3.csv", "f4.csv"]
    notice = _result_of(resp)["staging_notice"]
    assert notice is not None and "3 of 5" in notice


@patch(f"{TOOL_MODULE}.PYTHON_TOOL_MAX_STAGED_FILES", 2)
def test_count_overflow_files_are_not_read() -> None:
    counts = {f"f{i}.csv": 0 for i in range(5)}
    _run_tool(_lazy_files(list(counts), counts))
    assert counts == {"f0.csv": 0, "f1.csv": 0, "f2.csv": 0, "f3.csv": 1, "f4.csv": 1}


@patch(f"{TOOL_MODULE}.PYTHON_TOOL_MAX_STAGED_FILES", 10)
@patch(f"{TOOL_MODULE}.PYTHON_TOOL_MAX_STAGED_BYTES", 10)
def test_staging_caps_total_bytes_and_keeps_most_recent() -> None:
    files = [ChatFile(filename=f"f{i}.csv", content=b"123456") for i in range(3)]
    resp, runs = _run_tool(files)
    assert runs.names() == ["f2.csv"]
    notice = _result_of(resp)["staging_notice"]
    assert notice is not None and "2 of 3" in notice


def test_no_staging_notice_when_under_caps() -> None:
    resp, _ = _run_tool(
        [
            ChatFile(filename="a.csv", content=b"aaa"),
            ChatFile(filename="b.xlsx", content=b"bbb"),
        ]
    )
    assert _result_of(resp)["staging_notice"] is None


def test_read_failure_is_surfaced_and_other_files_still_staged() -> None:
    def bad() -> bytes:
        raise RuntimeError("boom")

    resp, runs = _run_tool(
        [
            ChatFile(filename="good.csv", content=b"g"),
            ChatFile.lazy_from_filename(filename="bad.csv", loader=bad),
        ],
        code="open('good.csv'); open('bad.csv')",
    )
    notice = _result_of(resp)["staging_notice"]
    assert notice is not None and "bad.csv" in notice
    assert runs.names() == ["good.csv"]


@patch(f"{TOOL_MODULE}.PYTHON_TOOL_MAX_STAGED_FILES", 2)
def test_referenced_file_prioritized_then_recency_backfill() -> None:
    files = [ChatFile(filename=f"{n}.csv", content=n.encode()) for n in "abcd"]
    resp, runs = _run_tool(files, code="import pandas as pd\ndf = pd.read_csv('a.csv')")
    assert set(runs.names()) == {"a.csv", "d.csv"}
    assert _result_of(resp)["staging_notice"] is not None


@patch(f"{TOOL_MODULE}.PYTHON_TOOL_MAX_STAGED_FILES", 1)
def test_referenced_old_file_read_unreferenced_recent_not() -> None:
    counts = {"old.csv": 0, "new.csv": 0}
    _, runs = _run_tool(
        _lazy_files(list(counts), counts), code="open('old.csv').read()"
    )
    assert runs.names() == ["old.csv"]
    assert counts == {"old.csv": 1, "new.csv": 0}


@patch(f"{TOOL_MODULE}.PYTHON_TOOL_MAX_STAGED_FILES", 2)
def test_dynamic_reference_falls_back_to_recent() -> None:
    files = [ChatFile(filename=f"f{i}.csv", content=f"c{i}".encode()) for i in range(4)]
    _, runs = _run_tool(
        files, code="import glob\nfor p in glob.glob('*.csv'):\n    print(p)"
    )
    assert runs.names() == ["f2.csv", "f3.csv"]


# ---------------------------------------------------------------------------
# Direct coverage of the pure selection helper
# ---------------------------------------------------------------------------


def test_select_returns_chronological_order_and_no_drops() -> None:
    files = [ChatFile(filename=f"f{i}.csv", content=b"x") for i in range(4)]
    code = "open('f0.csv'); open('f3.csv')"  # mix of referenced and not

    selection = _select_files_for_staging(
        files, code, max_files=10, max_bytes=1000, read_concurrency=4
    )

    assert [cf.filename for cf, _ in selection.files] == [
        "f0.csv",
        "f1.csv",
        "f2.csv",
        "f3.csv",
    ]
    assert selection.dropped_by_caps == 0
    assert selection.read_failures == []


def test_select_always_keeps_one_file_over_byte_budget() -> None:
    # A single file larger than the entire budget is still staged, otherwise
    # the tool could never run against a big-but-required input.
    files = [ChatFile(filename="big.csv", content=b"x" * 100)]

    selection = _select_files_for_staging(
        files, "big.csv", max_files=10, max_bytes=10, read_concurrency=4
    )

    assert [cf.filename for cf, _ in selection.files] == ["big.csv"]
    assert selection.dropped_by_caps == 0


def test_select_skips_unreadable_files() -> None:
    # A file whose bytes can't be read from the object store is skipped rather
    # than aborting staging, and is reported as a read failure (NOT a cap-drop).
    def _bad_loader() -> bytes:
        raise RuntimeError("object store unavailable")

    files = [
        ChatFile.lazy_from_filename(filename="bad.csv", loader=_bad_loader),
        ChatFile(filename="good.csv", content=b"ok"),
    ]

    selection = _select_files_for_staging(
        files,
        "open('bad.csv'); open('good.csv')",
        max_files=10,
        max_bytes=1000,
        read_concurrency=4,
    )

    assert [cf.filename for cf, _ in selection.files] == ["good.csv"]
    assert selection.dropped_by_caps == 0
    assert selection.read_failures == ["bad.csv"]


def test_code_references_file_matches_raw_and_sanitized_names() -> None:
    # Raw filename appears in the code.
    assert _code_references_file("report.csv", "pd.read_csv('report.csv')")
    # Only the sanitized sandbox form ("a:b.csv" -> "a_b.csv") appears.
    assert _code_references_file("a:b.csv", "open('a_b.csv')")
    # Neither form present, and the empty-name guard.
    assert not _code_references_file("report.csv", "print('hello')")
    assert not _code_references_file("", "anything")


def test_staging_notice_combines_drops_and_read_failures() -> None:
    notice = _build_staging_notice(2, 5, ["x.csv"])
    assert notice is not None
    assert "2 of 5" in notice
    assert "x.csv" in notice

    assert _build_staging_notice(0, 5, []) is None


def test_logs_omit_code_filenames_and_error_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    code_marker = "code_marker_9c1e"
    file_marker = "file_marker_4b2d.csv"
    error_marker = "error_marker_77aa"
    read_marker = "read_marker_31f0"

    def failing_loader() -> bytes:
        raise RuntimeError(read_marker)

    with caplog.at_level(logging.DEBUG, logger="onyx.utils.logger"):
        result, _ = _run_tool(
            [
                ChatFile(filename=file_marker, content=b"data"),
                ChatFile.lazy_from_filename(
                    filename=f"lazy_{file_marker}",
                    loader=failing_loader,
                    file_id="lazy-id",
                ),
            ],
            code=f"print('{code_marker}')",
            runs=_Runs(error=RuntimeError(error_marker)),
        )

    assert result.is_error
    for marker in (code_marker, file_marker, error_marker, read_marker):
        assert marker not in caplog.text


def test_dedupe_never_reuses_a_taken_fallback_name() -> None:
    from onyx.tools.tool_implementations.python.python_tool import (
        _dedupe_staged_filename,
    )

    seen = {"attachments"}
    names = [
        _dedupe_staged_filename(name, seen, str(index))
        for index, name in enumerate(["attachments_1", "attachments"])
    ]
    assert names == ["attachments_1", "attachments_1_1"]
