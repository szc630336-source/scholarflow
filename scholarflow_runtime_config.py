from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from database.scholarflow_config_repository import get_all_settings
from llm_client import get_llm_settings


@dataclass(frozen=True)
class ScholarFlowRuntimeConfig:
    agent_model_override: str
    agent_max_history_messages: int
    agent_max_tool_rounds: int
    agent_rag_top_k: int
    rag_top_k: int
    rag_candidate_limit: int
    rag_max_context_chars: int
    cache_enabled: bool
    cache_ttl_seconds: int
    audit_default_limit: int
    export_max_rows: int
    online_search_default_count: int
    show_tool_details_default: bool

    @property
    def effective_agent_model(self) -> str:
        if self.agent_model_override.strip():
            return self.agent_model_override.strip()
        return str(get_llm_settings().model)

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["effective_agent_model"] = self.effective_agent_model
        return result


def load_runtime_config() -> ScholarFlowRuntimeConfig:
    settings = get_all_settings()
    return ScholarFlowRuntimeConfig(
        agent_model_override=str(settings["agent_model_override"] or ""),
        agent_max_history_messages=int(settings["agent_max_history_messages"]),
        agent_max_tool_rounds=int(settings["agent_max_tool_rounds"]),
        agent_rag_top_k=int(settings["agent_rag_top_k"]),
        rag_top_k=int(settings["rag_top_k"]),
        rag_candidate_limit=int(settings["rag_candidate_limit"]),
        rag_max_context_chars=int(settings["rag_max_context_chars"]),
        cache_enabled=bool(settings["cache_enabled"]),
        cache_ttl_seconds=int(settings["cache_ttl_seconds"]),
        audit_default_limit=int(settings["audit_default_limit"]),
        export_max_rows=int(settings["export_max_rows"]),
        online_search_default_count=int(settings["online_search_default_count"]),
        show_tool_details_default=bool(settings["show_tool_details_default"]),
    )


def get_model_choices() -> list[str]:
    """杩斿洖褰撳墠涓绘ā鍨嬪拰澶囩敤妯″瀷锛屼緵閰嶇疆椤甸潰閫夋嫨銆?"""

    settings = get_llm_settings()
    fallback_models = list(getattr(settings, "fallback_models", ()) or ())
    return list(dict.fromkeys([str(settings.model), *map(str, fallback_models)]))


def get_safe_runtime_snapshot() -> dict[str, Any]:
    """杩斿洖涓嶅惈API瀵嗛挜鐨勮繍琛岄厤缃揩鐓с??"""

    config = load_runtime_config()
    llm_settings = get_llm_settings()

    return {
        **config.as_dict(),
        "llm_base_url_configured": bool(
            str(getattr(llm_settings, "base_url", "") or "").strip()
        ),
        "llm_default_model": str(llm_settings.model),
        "llm_fallback_models": list(
            getattr(llm_settings, "fallback_models", ()) or ()
        ),
    }
