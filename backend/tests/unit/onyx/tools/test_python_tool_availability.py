"""PythonTool is available exactly when the deployment has harness sandboxes."""

from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.orm import Session

from onyx.tools.tool_implementations.python.python_tool import PythonTool

TOOL_MODULE = "onyx.tools.tool_implementations.python.python_tool"


@pytest.mark.parametrize("configured", [True, False])
def test_python_tool_follows_the_harness_sandbox(configured: bool) -> None:
    with patch(f"{TOOL_MODULE}.sandbox_tools_configured", return_value=configured):
        assert PythonTool.is_available(MagicMock(spec=Session)) is configured
