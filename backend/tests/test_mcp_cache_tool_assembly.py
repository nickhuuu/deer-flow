"""Regressions for MCP cache handling in ``get_available_tools()``."""

import json
import logging
from types import SimpleNamespace

from deerflow.tools.tools import get_available_tools


def test_stdio_assembly_uses_explicit_owner_and_keeps_the_deployment_cache_private(monkeypatch):
    from langchain_core.tools import StructuredTool

    from deerflow.config.extensions_config import ExtensionsConfig
    from deerflow.tools.mcp_metadata import get_mcp_source, tag_mcp_tool

    config = ExtensionsConfig.model_validate({"mcpServers": {"shared": {"type": "stdio", "command": "python", "user_auth": {"env_var": "SERVICE_TOKEN", "users": {"alice": "alice-secret", "bob": "bob-secret"}}}}})
    shared_tool = StructuredTool.from_function(lambda: "shared", name="shared_tool", description="Shared tool")
    cache = [shared_tool]
    owners = []

    async def discover(_config, user_id, selected, discovery_status=None):
        owners.append((user_id, selected))
        tool = StructuredTool.from_function(lambda: user_id, name="private_tool", description="Private tool")
        tag_mcp_tool(tool, server_name="shared", transport="stdio")
        return [tool]

    monkeypatch.setattr(ExtensionsConfig, "from_file", classmethod(lambda cls, config_path=None: config))
    monkeypatch.setattr("deerflow.mcp.cache.get_cached_mcp_tools", lambda: cache)
    monkeypatch.setattr("deerflow.mcp.user_tools.get_user_mcp_tools", lambda: ([], ExtensionsConfig()))
    monkeypatch.setattr("deerflow.mcp.tools.get_user_scoped_stdio_mcp_tools", discover)
    monkeypatch.setattr("deerflow.tools.tools.resolve_variable", lambda use, _: SimpleNamespace(name="bash" if "bash" in use else "ls"))
    monkeypatch.setattr("deerflow.tools.tools.get_app_config", _make_config)

    for owner in ("alice", "bob", "alice"):
        tools = get_available_tools(mcp_user_id=owner)
        private = next(tool for tool in tools if get_mcp_source(tool) and tool.name == "private_tool")
        assert private.invoke({}) == owner
        assert cache == [shared_tool]
    assert owners == [("alice", None), ("bob", None), ("alice", None)]


def _make_config():
    return SimpleNamespace(
        tools=[
            SimpleNamespace(name="bash", group="bash", use="deerflow.sandbox.tools:bash_tool"),
            SimpleNamespace(name="ls", group="file:read", use="tests:ls_tool"),
        ],
        models=[],
        sandbox=SimpleNamespace(use="deerflow.sandbox.local:LocalSandboxProvider", allow_host_bash=False),
        tool_search=SimpleNamespace(enabled=False),
        get_model_config=lambda name: None,
    )


def test_tool_assembly_refreshes_cache_when_no_server_is_enabled(monkeypatch):
    from deerflow.config.extensions_config import ExtensionsConfig

    monkeypatch.setattr("deerflow.tools.tools.get_app_config", lambda: _make_config())
    monkeypatch.setattr(
        "deerflow.tools.tools.resolve_variable",
        lambda use, _: SimpleNamespace(name="bash" if "bash" in use else "ls"),
    )
    monkeypatch.setattr(
        ExtensionsConfig,
        "from_file",
        classmethod(lambda cls, config_path=None: ExtensionsConfig(mcp_servers={}, skills={})),
    )

    calls: list[str] = []
    monkeypatch.setattr(
        "deerflow.mcp.cache.refresh_mcp_cache_if_active",
        lambda: calls.append("refresh") or False,
    )

    get_available_tools(include_mcp=True, subagent_enabled=False)

    assert calls == ["refresh"]


def test_tool_assembly_does_not_leak_credentials_on_malformed_config(monkeypatch, tmp_path, caplog):
    """A malformed config must not echo resolved $VAR secrets into the log."""
    cfg = tmp_path / "extensions_config.json"
    monkeypatch.setenv("DEER_FLOW_EXTENSIONS_CONFIG_PATH", str(cfg))
    monkeypatch.setenv("MCP_SECRET", "TOPSECRET123")
    cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "srv1": {"enabled": True, "type": "stdio", "command": "npx", "headers": "$MCP_SECRET"},
                },
                "skills": {},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("deerflow.tools.tools.get_app_config", lambda: _make_config())
    monkeypatch.setattr(
        "deerflow.tools.tools.resolve_variable",
        lambda use, _: SimpleNamespace(name="bash" if "bash" in use else "ls"),
    )

    with caplog.at_level(logging.WARNING):
        get_available_tools(include_mcp=True, subagent_enabled=False)

    assert "TOPSECRET123" not in caplog.text
    mcp_records = [record for record in caplog.records if "MCP" in record.getMessage()]
    assert any("Failed to load MCP extensions config" in record.getMessage() for record in mcp_records)
    assert all(record.exc_info is None for record in mcp_records)


def test_tool_assembly_logs_diagnostics_for_non_config_failures(monkeypatch, caplog):
    """Only config-load failures are sanitized; other MCP errors keep diagnostics."""
    from deerflow.config.extensions_config import ExtensionsConfig

    monkeypatch.setattr("deerflow.tools.tools.get_app_config", lambda: _make_config())
    monkeypatch.setattr(
        "deerflow.tools.tools.resolve_variable",
        lambda use, _: SimpleNamespace(name="bash" if "bash" in use else "ls"),
    )
    monkeypatch.setattr(
        ExtensionsConfig,
        "from_file",
        classmethod(
            lambda cls, config_path=None: ExtensionsConfig.model_validate(
                {
                    "mcpServers": {"srv1": {"enabled": True, "type": "stdio", "command": "npx"}},
                    "skills": {},
                }
            )
        ),
    )

    def _boom():
        raise RuntimeError("retired pool close failed: pipe still open")

    monkeypatch.setattr("deerflow.mcp.cache.get_cached_mcp_tools", _boom)

    with caplog.at_level(logging.ERROR):
        get_available_tools(include_mcp=True, subagent_enabled=False)

    assert "retired pool close failed: pipe still open" in caplog.text
    assert any(record.exc_info is not None for record in caplog.records)


def test_tool_assembly_selectively_retries_only_missing_selected_plugins(monkeypatch, tmp_path):
    """``get_available_tools(mcp_plugins=...)`` retries only missing servers in the request selection."""
    from langchain_core.tools import StructuredTool

    from deerflow.capabilities.runtime import installation_id
    from deerflow.mcp import cache as cache_module
    from deerflow.mcp import session_pool as session_pool_module
    from deerflow.mcp.tools import ServerDiscoveryResult
    from deerflow.tools.mcp_metadata import tag_mcp_tool

    cfg = tmp_path / "extensions_config.json"
    cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "alpha": {"enabled": True, "type": "http", "url": "https://alpha.test/mcp"},
                    "beta": {"enabled": True, "type": "http", "url": "https://beta.test/mcp"},
                    "gamma": {"enabled": True, "type": "http", "url": "https://gamma.test/mcp"},
                },
                "skills": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DEER_FLOW_EXTENSIONS_CONFIG_PATH", str(cfg))
    monkeypatch.setattr("deerflow.tools.tools.get_app_config", _make_config)
    monkeypatch.setattr(
        "deerflow.tools.tools.resolve_variable",
        lambda use, _: SimpleNamespace(name="bash" if "bash" in use else "ls"),
    )
    monkeypatch.setattr("deerflow.mcp.user_tools.get_user_mcp_tools", lambda: ([], __import__("deerflow.config.extensions_config", fromlist=["ExtensionsConfig"]).ExtensionsConfig()))

    cache_module.reset_mcp_tools_cache()
    failing = {"beta", "gamma"}
    calls: list[tuple[str, ...]] = []

    async def fake_discover(*, extensions_config, server_names=None, session_pool=None, personal_user_id=None):
        all_names = list(extensions_config.get_discoverable_mcp_servers())
        selected = [name for name in all_names if server_names is None or name in set(server_names)]
        calls.append(tuple(selected))
        groups = {}
        for name in selected:
            if name in failing:
                continue
            tool = StructuredTool.from_function(lambda n=name: n, name=f"{name}_ping", description=name)
            tag_mcp_tool(tool, server_name=name, transport="http")
            groups[name] = ServerDiscoveryResult(tools=(tool,), pool=None, binding=None)
        return groups

    monkeypatch.setattr("deerflow.mcp.tools.get_mcp_tools_by_server", fake_discover)
    alpha_id = installation_id("alpha", {})
    beta_id = installation_id("beta", {})
    try:
        initial = get_available_tools(include_mcp=True, subagent_enabled=False, mcp_plugins=[alpha_id])
        assert [tool.name for tool in initial if tool.name.endswith("_ping")] == ["alpha_ping"]
        assert calls == [("alpha", "beta", "gamma")]

        # Selecting no plugins must not retry beta or gamma.
        empty_selection = get_available_tools(include_mcp=True, subagent_enabled=False, mcp_plugins=[])
        assert [tool.name for tool in empty_selection if tool.name.endswith("_ping")] == []
        assert calls == [("alpha", "beta", "gamma")]

        # Beta recovers; requesting [alpha, beta] retries only beta and leaves unselected gamma untouched.
        failing.remove("beta")
        recovered = get_available_tools(include_mcp=True, subagent_enabled=False, mcp_plugins=[alpha_id, beta_id])
        assert [tool.name for tool in recovered if tool.name.endswith("_ping")] == ["alpha_ping", "beta_ping"]
        assert calls == [("alpha", "beta", "gamma"), ("beta",)]
    finally:
        cache_module.reset_mcp_tools_cache()
        session_pool_module.reset_session_pool()
