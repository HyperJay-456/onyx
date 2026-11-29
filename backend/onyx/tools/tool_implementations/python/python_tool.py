import os
import re
from uuid import UUID

from pydantic import BaseModel, TypeAdapter
from sqlalchemy.orm import Session
from typing_extensions import override

from onyx.agents.tools import ToolInvocation
from onyx.configs.app_configs import (
    PYTHON_TOOL_MAX_OUTPUT_LENGTH,
    PYTHON_TOOL_MAX_STAGED_BYTES,
    PYTHON_TOOL_MAX_STAGED_FILES,
    PYTHON_TOOL_STAGING_CONCURRENCY,
    PYTHON_TOOL_TIMEOUT_MS,
)
from onyx.llm.models import ToolDefinition, ToolResult
from onyx.microvm.availability import sandbox_tools_configured
from onyx.prompts.tool_prompts import PYTHON_TOOL_DESCRIPTION
from onyx.server.features.build.sandbox.harness_base import CHAT_FILES_DIR
from onyx.tools.interface import (
    Tool,
    parse_tool_arguments,
    tool_definition_from_arguments,
)
from onyx.tools.models import (
    ChatFile,
    CodeModeExposure,
    CodeModeResultKind,
    CodeModeResultSpec,
    LlmPythonExecutionResult,
    PythonArguments,
    ToolContext,
)
from onyx.tools.ordering import ToolRank
from onyx.tools.tool_implementations.python.models import StagedFile
from onyx.tools.tool_implementations.python.sandbox_runner import (
    run_python_in_sandbox,
)
from onyx.tools.tool_implementations.sandbox.turn import SandboxTurn
from onyx.utils.logger import setup_logger
from onyx.utils.threadpool_concurrency import run_functions_tuples_in_parallel

logger = setup_logger()

PYTHON_TOOL_DEFAULT_FILENAME = "file"
PYTHON_TOOL_FILENAME_MAX_LENGTH = 200
PYTHON_TOOL_UNSAFE_FILENAME_CHARS = re.compile(r"[\x00-\x1f/\\:\*\?\"<>\|]+")


def _safe_staged_filename(filename: str) -> str:
    sanitized = PYTHON_TOOL_UNSAFE_FILENAME_CHARS.sub("_", filename)
    sanitized = sanitized.strip().strip(".")
    if not sanitized:
        return PYTHON_TOOL_DEFAULT_FILENAME

    base, ext = os.path.splitext(sanitized)
    if not base:
        base = PYTHON_TOOL_DEFAULT_FILENAME

    max_base_len = max(1, PYTHON_TOOL_FILENAME_MAX_LENGTH - len(ext))
    return f"{base[:max_base_len]}{ext}"


def _dedupe_staged_filename(
    filename: str,
    seen_filenames: set[str],
    fallback_id: str,
) -> str:
    safe_filename = _safe_staged_filename(filename)
    if safe_filename not in seen_filenames:
        seen_filenames.add(safe_filename)
        return safe_filename

    base, ext = os.path.splitext(safe_filename)
    # The fallback name can itself be taken (an earlier file had that name).
    attempt = 0
    while True:
        tag = fallback_id if attempt == 0 else f"{fallback_id}_{attempt}"
        suffix = f"_{tag}{ext}"
        max_base_len = max(1, PYTHON_TOOL_FILENAME_MAX_LENGTH - len(suffix))
        deduped_filename = f"{base[:max_base_len]}{suffix}"
        if deduped_filename not in seen_filenames:
            seen_filenames.add(deduped_filename)
            return deduped_filename
        attempt += 1


def _code_references_file(filename: str, code: str) -> bool:
    """Heuristic: the code wants a file if its name appears literally in the
    code. Checked on the raw filename and its sanitized (sandbox) form, since
    the model may write either. Filename-only — no object-store read."""
    if not filename:
        return False
    return filename in code or _safe_staged_filename(filename) in code


def _read_chat_file_content(chat_file: ChatFile) -> bytes | None:
    """Materialize a (possibly lazy) chat file's bytes; the object-store read
    happens here. Extracted so reads can be batched in parallel."""
    # Catch here: the parallel helper logs full exception text.
    try:
        return chat_file.content
    except Exception as e:
        logger.warning(
            "Failed to read file for Python execution: file_id=%s (%s)",
            chat_file.file_id,
            type(e).__name__,
        )
        return None


def _staging_priority(chat_files: list[ChatFile], code: str) -> list[int]:
    """``chat_files`` indices in staging-priority order: files the code names
    first, then the rest, newest-first within each group."""
    referenced: list[int] = []
    unreferenced: list[int] = []
    for idx, chat_file in enumerate(chat_files):
        bucket = (
            referenced
            if _code_references_file(chat_file.filename, code)
            else unreferenced
        )
        bucket.append(idx)
    return list(reversed(referenced)) + list(reversed(unreferenced))


class _StagingSelection(BaseModel):
    # Selected (file, content) pairs in chronological order.
    files: list[tuple[ChatFile, bytes]]
    # Files excluded by the count/byte caps (not counting read failures).
    dropped_by_caps: int
    # Filenames whose bytes could not be read from the object store.
    read_failures: list[str]


def _select_files_for_staging(
    chat_files: list[ChatFile],
    code: str,
    *,
    max_files: int,
    max_bytes: int,
    read_concurrency: int,
) -> _StagingSelection:
    """Choose which session files to stage, reading bytes only for the chosen.

    Files the ``code`` names explicitly are staged first; the remaining
    count/byte budget is backfilled with the most recent of the rest. Candidates
    are read in bounded parallel batches — concurrency hides read latency while
    only one batch is held in memory at a time.
    """
    # Count cap: only the top candidates can ever be staged, so never read more.
    candidates = _staging_priority(chat_files, code)[:max_files]

    selected: dict[int, bytes] = {}
    read_failures: list[str] = []
    staged_bytes = 0
    for start in range(0, len(candidates), read_concurrency):
        batch = candidates[start : start + read_concurrency]
        contents = run_functions_tuples_in_parallel(
            [(_read_chat_file_content, (chat_files[idx],)) for idx in batch],
            allow_failures=True,
            max_workers=read_concurrency,
        )

        over_budget = False
        for idx, content in zip(batch, contents, strict=True):
            if content is None:
                read_failures.append(chat_files[idx].filename)
                continue
            # Always stage at least one file; otherwise stop at the byte budget.
            if selected and staged_bytes + len(content) > max_bytes:
                over_budget = True
                break
            selected[idx] = content
            staged_bytes += len(content)
        if over_budget:
            break

    chronological = [(chat_files[idx], selected[idx]) for idx in sorted(selected)]
    return _StagingSelection(
        files=chronological,
        dropped_by_caps=len(chat_files) - len(selected) - len(read_failures),
        read_failures=read_failures,
    )


def _build_staging_notice(
    dropped_count: int,
    total_files: int,
    failed_files: list[str],
) -> str | None:
    """LLM-facing note when some session files are absent — dropped by the caps
    or failed to stage (read error) — so the model doesn't assume they're
    available. ``None`` when everything staged."""
    parts: list[str] = []
    if dropped_count > 0:
        parts.append(
            f"{dropped_count} of {total_files} session files were not staged due "
            f"to per-execution limits ({PYTHON_TOOL_MAX_STAGED_FILES} files / "
            f"{PYTHON_TOOL_MAX_STAGED_BYTES} bytes); files referenced in the "
            f"code were prioritized."
        )
    if failed_files:
        parts.append(
            f"Failed to stage {len(failed_files)} file(s): {', '.join(failed_files)}."
        )
    return " ".join(parts) if parts else None


def _error_result(message: str, staging_notice: str | None) -> ToolResult:
    result = LlmPythonExecutionResult(
        stdout="",
        stderr=message,
        exit_code=-1,
        timed_out=False,
        generated_files=[],
        error=message,
        staging_notice=staging_notice,
    )
    return ToolResult(
        content=TypeAdapter(LlmPythonExecutionResult).dump_json(result).decode(),
        details=result,
        is_error=True,
    )


class PythonTool(Tool):
    """Runs Python code with the chat's files in the user's harness sandbox,
    and returns the files it writes.

    Only a turn that offers the sandbox tools gets it
    (`chat/execution.py:construct_chat_tools` binds the turn's sandbox with
    `use_sandbox`). Anonymous, incognito, multi-model, bot and deep research
    turns get no Python tool.
    """

    rank = ToolRank.PYTHON

    # OpenAI reserves the function name "python" for its own harness and
    # rejects requests that define a tool with that name (400 invalid_request_error,
    # enforced server-side since 2026-07-21) — never rename this back to "python".
    NAME = "run_python"
    DISPLAY_NAME = "Code Interpreter"
    DESCRIPTION = PYTHON_TOOL_DESCRIPTION

    def __init__(self, tool_id: int, chat_session_id: UUID) -> None:
        self._id = tool_id
        self._chat_session_id = chat_session_id
        self._sandbox_turn: SandboxTurn | None = None

    def use_sandbox(self, turn: SandboxTurn) -> None:
        """Run the code in the turn's harness sandbox."""
        self._sandbox_turn = turn

    @property
    def runs_in_sandbox(self) -> bool:
        return self._sandbox_turn is not None

    @property
    def id(self) -> int:
        return self._id

    @property
    def code_mode_exposure(self) -> CodeModeExposure:
        return CodeModeExposure.IMMEDIATE

    @property
    def name(self) -> str:
        return self.NAME

    @property
    def description(self) -> str:
        return self.DESCRIPTION

    @property
    def display_name(self) -> str:
        return self.DISPLAY_NAME

    @property
    def code_mode_result(self) -> CodeModeResultSpec:
        return CodeModeResultSpec(
            kind=CodeModeResultKind.JSON_OBJECT, model=LlmPythonExecutionResult
        )

    @override
    @classmethod
    def is_available(cls, db_session: Session) -> bool:  # noqa: ARG003
        """Whether the deployment has harness sandboxes. A turn without the
        sandbox tools still drops the tool."""
        return sandbox_tools_configured()

    def tool_definition(self) -> ToolDefinition:
        return tool_definition_from_arguments(
            self.name, self.description, PythonArguments, strict=True
        )

    def _run(self, invocation: ToolInvocation, context: ToolContext) -> ToolResult:
        code = parse_tool_arguments(PythonArguments, invocation.arguments).code
        chat_files = context.chat_files
        turn = self._sandbox_turn
        if turn is None:
            return _error_result("Python runs only in a chat with a sandbox.", None)

        selection = _select_files_for_staging(
            chat_files,
            code,
            max_files=PYTHON_TOOL_MAX_STAGED_FILES,
            max_bytes=PYTHON_TOOL_MAX_STAGED_BYTES,
            read_concurrency=PYTHON_TOOL_STAGING_CONCURRENCY,
        )
        # The workspace's link to the chat's file copies keeps its name.
        seen_filenames: set[str] = {CHAT_FILES_DIR}
        staged = [
            StagedFile(
                name=_dedupe_staged_filename(
                    chat_file.filename, seen_filenames, str(ind)
                ),
                content=content,
            )
            for ind, (chat_file, content) in enumerate(selection.files)
        ]
        staging_notice = _build_staging_notice(
            selection.dropped_by_caps, len(chat_files), selection.read_failures
        )
        if staging_notice:
            logger.warning(
                "Python execution staging incomplete: staged=%d dropped=%d failed=%d",
                len(staged),
                selection.dropped_by_caps,
                len(selection.read_failures),
            )
        try:
            run = run_python_in_sandbox(
                turn.sandbox,
                turn.start_call(),
                code=code,
                files=staged,
                invocation=invocation,
                timeout_ms=PYTHON_TOOL_TIMEOUT_MS,
                max_output_chars=PYTHON_TOOL_MAX_OUTPUT_LENGTH,
            )
        except Exception as e:
            logger.error("Python execution failed: %s", type(e).__name__)
            return _error_result(str(e), staging_notice)
        notices = [n for n in (staging_notice, run.notice) if n]
        result = LlmPythonExecutionResult(
            stdout=run.stdout,
            stderr=run.stderr,
            exit_code=run.exit_code,
            timed_out=run.timed_out,
            generated_files=run.generated_files,
            error=None if run.exit_code == 0 else run.stderr,
            staging_notice=" ".join(notices) if notices else None,
        )
        return ToolResult(
            details=result,
            content=TypeAdapter(LlmPythonExecutionResult).dump_json(result).decode(),
            is_error=result.exit_code != 0,
        )
