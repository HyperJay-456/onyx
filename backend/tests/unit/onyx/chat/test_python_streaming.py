"""Python output reaches chat once per chunk, with complete results for reload."""

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from onyx.agents.tools import ToolInvocation, ToolProgress, ToolResult
from onyx.chat.renderer import ToolRenderer
from onyx.llm.cancellation import CancellationSignal
from onyx.llm.models import ToolCall
from onyx.server.query_and_chat.placement import Placement
from onyx.server.query_and_chat.streaming_models import PythonToolDelta
from onyx.tools.models import (
    LlmPythonExecutionResult,
    PythonExecutionDelta,
    ToolContext,
)
from onyx.tools.tool_implementations.python.models import SandboxPythonRun
from onyx.tools.tool_implementations.python.python_tool import PythonTool

TOOL_MODULE = "onyx.tools.tool_implementations.python.python_tool"


@pytest.mark.parametrize("fails", [False, True])
def test_python_streams_chunks_without_repeating_final_output(fails: bool) -> None:
    def run(
        *_args: object, invocation: ToolInvocation, **_kwargs: object
    ) -> SandboxPythonRun:
        # As the sandbox run: stdout live, stderr once at the end.
        invocation.update(ToolProgress(details=PythonExecutionDelta(stdout="hello\n")))
        invocation.update(ToolProgress(details=PythonExecutionDelta(stdout="hello\n")))
        if fails:
            raise RuntimeError("execution failed")
        invocation.update(
            ToolProgress(details=PythonExecutionDelta(stderr="warning\n"))
        )
        return SandboxPythonRun(
            stdout="hello\nhello\n",
            stderr="warning\n",
            exit_code=0,
            timed_out=False,
            generated_files=[],
            notice=None,
        )

    progress: list[ToolProgress] = []
    tool = PythonTool(tool_id=1, chat_session_id=uuid4())
    tool.use_sandbox(MagicMock())
    with patch(f"{TOOL_MODULE}.run_python_in_sandbox", run):
        result = tool.run(
            ToolInvocation(
                call_id="python-1",
                arguments={"code": "print('hello')"},
                cancellation=CancellationSignal(),
                update=progress.append,
            ),
            ToolContext(chat_files=[]),
        )

    streamed = [
        PythonExecutionDelta(stdout="hello\n"),
        PythonExecutionDelta(stdout="hello\n"),
    ]
    if not fails:
        streamed.append(PythonExecutionDelta(stderr="warning\n"))
    assert [update.details for update in progress] == streamed
    call = ToolCall(id="python-1", name=PythonTool.NAME, arguments={})
    renderer = ToolRenderer(call, Placement(turn_index=0))
    packets = [
        packet for update in progress for packet in renderer.update(update.details)
    ]
    assert [
        (packet.obj.stdout, packet.obj.stderr)
        for packet in packets
        if isinstance(packet.obj, PythonToolDelta)
    ] == [(delta.stdout, delta.stderr) for delta in streamed]
    assert isinstance(result, ToolResult)
    details = result.details
    assert isinstance(details, LlmPythonExecutionResult)
    if not fails:
        assert details.stdout == "hello\nhello\n"
        assert details.stderr == "warning\n"
        # A truncated saved result must not replace or repeat live output.
        details.stdout = "hello [truncated]"
    final_packets = renderer.complete(result)
    final_output = [
        packet.obj
        for packet in final_packets
        if isinstance(packet.obj, PythonToolDelta)
    ]
    assert len(final_output) == 1
    assert final_output[0].stdout == ""
    assert final_output[0].stderr == (details.error if fails else "")

    restored = ToolRenderer(call, Placement(turn_index=0)).complete(result)
    saved_output = [
        packet.obj for packet in restored if isinstance(packet.obj, PythonToolDelta)
    ]
    assert saved_output[0].stdout == details.stdout
    assert saved_output[0].stderr == details.stderr
