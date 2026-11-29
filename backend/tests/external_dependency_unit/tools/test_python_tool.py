"""Python execution in a chat turn: the sandbox run gets the chat's files,
and the saved packets keep the code and its output. The sandbox run itself
is faked here; `sandbox_container/test_python_tool_harness.py` runs it in a
real container."""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi import UploadFile
from fastapi.background import BackgroundTasks
from pydantic import BaseModel
from sqlalchemy.orm import Session
from starlette.datastructures import Headers

from onyx.agents.tools import ToolInvocation, ToolProgress
from onyx.chat import process_message
from onyx.chat.process_message import handle_stream_message_objects
from onyx.db.models import Persona
from onyx.db.tools import get_builtin_tool
from onyx.file_store.models import ChatFileType, FileDescriptor
from onyx.llm.model_response import Delta
from onyx.server.features.build.sandbox import harness_factory
from onyx.server.features.build.sandbox.models import HarnessSandboxRef
from onyx.server.features.projects.api import upload_user_files
from onyx.server.query_and_chat.chat_backend import get_chat_session
from onyx.server.query_and_chat.models import SendMessageRequest
from onyx.server.query_and_chat.streaming_models import (
    PythonToolDelta,
    PythonToolStart,
)
from onyx.tools.models import PythonExecutionDelta
from onyx.tools.tool_implementations.code_mode.shapes import OPENAI_CODE_MODE
from onyx.tools.tool_implementations.python import python_tool
from onyx.tools.tool_implementations.python.python_tool import PythonTool
from onyx.tools.tool_implementations.python.sandbox_runner import (
    SandboxPythonRun,
    StagedFile,
)
from tests.external_dependency_unit.answer.stream_test_utils import (
    create_chat_session,
    final_answer,
)
from tests.external_dependency_unit.code_mode_helpers import code_step, tool_step
from tests.external_dependency_unit.conftest import create_test_user
from tests.unit.onyx.agents.fakes import ScriptedLLM


class _Run(BaseModel):
    code: str
    files: list[StagedFile]
    timeout_ms: int


class FakeSandboxRuns:
    """Records the sandbox runs and answers each with "mock output"."""

    def __init__(self) -> None:
        self.runs: list[_Run] = []

    def __call__(
        self,
        sandbox: object,  # noqa: ARG002
        ref: HarnessSandboxRef,  # noqa: ARG002
        *,
        code: str,
        files: list[StagedFile],
        invocation: ToolInvocation,
        timeout_ms: int,
        max_output_chars: int,  # noqa: ARG002
    ) -> SandboxPythonRun:
        self.runs.append(_Run(code=code, files=files, timeout_ms=timeout_ms))
        invocation.update(
            ToolProgress(
                details=PythonExecutionDelta(stdout="mock output\n", stderr="")
            )
        )
        return SandboxPythonRun(
            stdout="mock output\n",
            stderr="",
            exit_code=0,
            timed_out=False,
            generated_files=[],
            notice=None,
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sandbox_runs(monkeypatch: pytest.MonkeyPatch) -> FakeSandboxRuns:
    """Turns offer the sandbox; its calls go to a mock, its Python runs to
    the fake."""
    runs = FakeSandboxRuns()
    monkeypatch.setattr(process_message, "sandbox_tools_available", lambda: True)
    monkeypatch.setattr(process_message, "sandbox_tools_configured", lambda: True)
    monkeypatch.setattr(python_tool, "sandbox_tools_configured", lambda: True)
    monkeypatch.setattr(harness_factory, "get_harness_sandbox", MagicMock)
    monkeypatch.setattr(python_tool, "run_python_in_sandbox", runs)
    return runs


def _python_step(code: str, code_mode: bool) -> Delta:
    if code_mode:
        return code_step(
            OPENAI_CODE_MODE,
            "python",
            f"print(await tools.run_python(code={code!r}))",
        )
    return tool_step("run_python", "python", {"code": code})


@pytest.fixture()
def _attach_python_tool_to_default_persona(db_session: Session) -> None:
    """Ensure the default persona (id=0) has the PythonTool attached."""
    persona = db_session.get(Persona, 0)
    assert persona is not None, "Default persona (id=0) not found"

    if any(tool.in_code_tool_id == "PythonTool" for tool in persona.tools):
        return
    persona.tools.append(get_builtin_tool(db_session, PythonTool))
    db_session.commit()


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("additional_context", [None, "Use the attached CSV."])
def test_python_run_receives_chat_files(
    db_session: Session,
    sandbox_runs: FakeSandboxRuns,
    _attach_python_tool_to_default_persona: None,
    code_mode: bool,
    initialize_file_store: None,  # noqa: ARG001
    additional_context: str | None,
) -> None:

    user = create_test_user(db_session, "ci_test_admin")
    chat_session = create_chat_session(db_session=db_session, user=user)

    # Upload a test CSV
    csv_content = b"name,age,city\nAlice,30,NYC\nBob,25,SF\n"
    result = upload_user_files(
        bg_tasks=BackgroundTasks(),
        files=[
            UploadFile(
                file=io.BytesIO(csv_content),
                filename="data.csv",
                size=len(csv_content),
                headers=Headers({"content-type": "text/csv"}),
            )
        ],
        project_id=None,
        temp_id_map=json.dumps({"0|data.csv": "data.csv"}),
        # Explicit: calling the endpoint directly leaves these as the Form
        # default object, which is truthy.
        temp_ids=None,
        incognito_session_id=None,
        user=user,
        db_session=db_session,
    )
    assert len(result.user_files) == 1
    user_file = result.user_files[0]

    file_descriptor: FileDescriptor = {
        "id": user_file.file_id,
        "type": ChatFileType.TABULAR,
        "name": "data.csv",
        "user_file_id": str(user_file.id),
    }

    code = "import pandas as pd\ndf = pd.read_csv('data.csv')\nprint(df)"
    msg_req = SendMessageRequest(
        message="Read the CSV and print it.",
        chat_session_id=chat_session.id,
        file_descriptors=[file_descriptor],
        additional_context=additional_context,
        stream=True,
    )

    with patch(
        "onyx.chat.process_message.get_llm_for_persona",
        return_value=ScriptedLLM(
            [
                _python_step(code, code_mode),
                Delta(content="The result is 4."),
            ],
            max_input_tokens=128000,
        ),
    ):
        parts = list(handle_stream_message_objects(new_msg_req=msg_req, user=user))
        assert final_answer(parts) == "The result is 4."

    assert len(sandbox_runs.runs) == 1
    run = sandbox_runs.runs[0]
    assert run.code == code
    assert [(f.name, f.content) for f in run.files] == [("data.csv", csv_content)]


def test_python_replay_packets_include_code_and_output(
    db_session: Session,
    sandbox_runs: FakeSandboxRuns,
    _attach_python_tool_to_default_persona: None,
    code_mode: bool,
    initialize_file_store: None,  # noqa: ARG001
) -> None:
    """Saved Python tool items preserve the executed code and output."""

    user = create_test_user(db_session, "ci_replay_test")
    chat_session = create_chat_session(db_session=db_session, user=user)

    code = 'x = 2 + 2\nprint(f"Result: {x}")'
    msg_req = SendMessageRequest(
        message="Calculate 2 + 2",
        chat_session_id=chat_session.id,
        stream=True,
    )

    with patch(
        "onyx.chat.process_message.get_llm_for_persona",
        return_value=ScriptedLLM(
            [
                _python_step(code, code_mode),
                Delta(content="The result is 4."),
            ],
            max_input_tokens=128000,
        ),
    ):
        list(handle_stream_message_objects(new_msg_req=msg_req, user=user))

    # Retrieve the chat session through the same endpoint the frontend uses
    chat_detail = get_chat_session(
        session_id=chat_session.id,
        user=user,
        db_session=db_session,
    )

    assert len(sandbox_runs.runs) == 1

    # The response contains `packets` — a list of packet-lists, one per
    # assistant message. We should have exactly one assistant message.
    assert len(chat_detail.packets) == 1, (
        f"Expected 1 assistant packet list, got {len(chat_detail.packets)}"
    )
    packets = chat_detail.packets[0]

    starts = [
        packet.obj for packet in packets if isinstance(packet.obj, PythonToolStart)
    ]
    assert len(starts) == 1
    assert starts[0].code == code
    output = "".join(
        packet.obj.stdout
        for packet in packets
        if isinstance(packet.obj, PythonToolDelta)
    )
    assert "mock output" in output
