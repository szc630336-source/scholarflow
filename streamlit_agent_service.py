from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from typing import Any

from openai import RateLimitError

from llm_client import (
    create_llm_client,
    get_llm_settings,
)
from llm_tools import (
    TOOLS,
    TOOL_REGISTRY,
)
from manual_agent import AGENT_INSTRUCTIONS
from database.streamlit_agent_repository import (
    list_agent_messages,
    save_agent_message,
    save_agent_tool_calls,
)


STREAMLIT_AGENT_ADDITIONAL_INSTRUCTIONS = """
你当前运行在ScholarFlow的Streamlit统一Agent工作台中。

1. 用户不需要自己选择工具，你应根据问题自动选择正确工具。
2. 工具执行结果是真实的数据来源，不得捏造工具没有返回的信息。
3. Streamlit工作台不直接执行数据库论文删除。
   用户要求删除时，只能调用prepare_delete_paper展示待删除记录，
   然后引导用户前往“本地文献库”页面完成准确的二次确认。
4. ask_pdf_fulltext返回ready=true时，
   grounded_answer已经经过原文约束和引用校验。
   最终回答必须保留其中的[S1]等编号和Python生成的参考来源。
"""


def _to_jsonable(value: Any) -> Any:
    """把工具返回值转换为可以写入JSON的普通对象。"""

    if value is None:
        return None

    if hasattr(value, "model_dump"):
        return _to_jsonable(
            value.model_dump()
        )

    if is_dataclass(value):
        return _to_jsonable(
            asdict(value)
        )

    if isinstance(value, dict):
        return {
            str(key): _to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(
        value,
        (list, tuple, set),
    ):
        return [
            _to_jsonable(item)
            for item in value
        ]

    try:
        keys = value.keys()
    except (AttributeError, TypeError):
        return value

    try:
        return {
            str(key): _to_jsonable(
                value[key]
            )
            for key in keys
        }
    except (KeyError, TypeError):
        return value


def _get_model_candidates(model_override: str | None = None) -> list[str]:
    """读取主模型及备用模型，并允许外层Agent覆盖主模型。"""

    settings = get_llm_settings()

    fallback_models = list(
        getattr(
            settings,
            "fallback_models",
            (),
        )
    )

    return list(
        dict.fromkeys(
            [
                str(model_override or "").strip() or settings.model,
                settings.model,
                *fallback_models,
            ]
        )
    )


def _create_response_with_fallback(
    *,
    client: Any,
    models: list[str],
    input_items: list[Any],
    runtime_instructions: str = "",
) -> tuple[Any, str]:
    """模型冷却时重试一次，再依次尝试备用模型。"""

    errors: list[str] = []

    for model in models:
        for attempt in range(1, 3):
            try:
                response = client.responses.create(
                    model=model,
                    instructions=(
                        AGENT_INSTRUCTIONS
                        + "\n"
                        + STREAMLIT_AGENT_ADDITIONAL_INSTRUCTIONS
                        + "\n"
                        + runtime_instructions
                    ),
                    input=input_items,
                    tools=TOOLS,
                )

                return response, model

            except RateLimitError as error:
                error_text = str(error)

                is_cooldown = (
                    "model_cooldown"
                    in error_text
                    or "cooling down"
                    in error_text
                )

                if (
                    is_cooldown
                    and attempt < 2
                ):
                    time.sleep(5)
                    continue

                errors.append(
                    f"{model}: {error_text}"
                )
                break

    raise RuntimeError(
        "所有配置模型均不可用："
        + "；".join(errors)
    )


def _clean_history(
    messages: list[dict[str, Any]],
    maximum_messages: int,
) -> list[dict[str, str]]:
    """只保留发送给模型所需的role和content字段。"""

    clean_messages: list[
        dict[str, str]
    ] = []

    for message in messages[
        -maximum_messages:
    ]:
        role = str(
            message.get(
                "role",
                "",
            )
        ).strip()

        content = str(
            message.get(
                "content",
                "",
            )
        ).strip()

        if (
            role in {
                "user",
                "assistant",
            }
            and content
        ):
            clean_messages.append(
                {
                    "role": role,
                    "content": content,
                }
            )

    return clean_messages


def run_agent_turn(
    *,
    messages: list[dict[str, Any]],
    maximum_history_messages: int = 20,
    maximum_tool_rounds: int = 8,
    model_override: str | None = None,
    default_rag_top_k: int = 6,
) -> dict[str, Any]:
    """
    执行一次完整的手写Agent循环。

    流程：
    历史消息 → 模型选择工具 → Python执行工具
    → 工具结果返回模型 → 最终回答。
    """

    if maximum_history_messages < 1:
        raise ValueError(
            "maximum_history_messages必须大于0。"
        )

    if (
        maximum_tool_rounds < 1
        or maximum_tool_rounds > 20
    ):
        raise ValueError(
            "maximum_tool_rounds必须在1到20之间。"
        )

    clean_messages = _clean_history(
        messages,
        maximum_history_messages,
    )

    if not clean_messages:
        raise ValueError(
            "当前没有可以发送给Agent的消息。"
        )

    if clean_messages[-1]["role"] != "user":
        raise ValueError(
            "最后一条消息必须来自用户。"
        )

    if default_rag_top_k < 1 or default_rag_top_k > 12:
        raise ValueError("default_rag_top_k必须在1到12之间。")

    settings = get_llm_settings()
    client = create_llm_client(
        settings
    )
    models = _get_model_candidates(
        model_override
    )

    input_items: list[Any] = [
        {
            "role": message["role"],
            "content": message[
                "content"
            ],
        }
        for message in clean_messages
    ]

    tool_traces: list[
        dict[str, Any]
    ] = []

    used_models: list[str] = []
    started_at = time.perf_counter()
    grounded_answer_override: (
        str | None
    ) = None

    for round_number in range(
        1,
        maximum_tool_rounds + 1,
    ):
        response, used_model = (
            _create_response_with_fallback(
                client=client,
                models=models,
                input_items=input_items,
                runtime_instructions=(
                    "当前运行参数："
                    f"PDF全文工具Top K固定为{default_rag_top_k}。"
                ),
            )
        )

        if (
            not used_models
            or used_models[-1]
            != used_model
        ):
            used_models.append(
                used_model
            )

        output_items = list(
            getattr(
                response,
                "output",
                [],
            )
        )

        input_items.extend(
            output_items
        )

        function_calls = [
            item
            for item in output_items
            if getattr(
                item,
                "type",
                None,
            )
            == "function_call"
        ]

        if not function_calls:
            answer = str(
                getattr(
                    response,
                    "output_text",
                    "",
                )
                or ""
            ).strip()

            if grounded_answer_override:
                answer = (
                    grounded_answer_override
                )

            if not answer:
                raise RuntimeError(
                    "Agent没有返回文本回答。"
                )

            latency_ms = (
                time.perf_counter()
                - started_at
            ) * 1000

            return {
                "answer": answer,
                "tool_traces": tool_traces,
                "tool_rounds": (
                    round_number - 1
                ),
                "used_models": (
                    used_models
                ),
                "final_model": (
                    used_model
                ),
                "latency_ms": round(
                    latency_ms,
                    2,
                ),
            }

        for function_call in (
            function_calls
        ):
            tool_name = str(
                getattr(
                    function_call,
                    "name",
                    "",
                )
            )

            call_id = str(
                getattr(
                    function_call,
                    "call_id",
                    "",
                )
            )

            arguments_text = str(
                getattr(
                    function_call,
                    "arguments",
                    "{}",
                )
                or "{}"
            )

            tool_duration_ms = 0.0

            try:
                arguments = json.loads(
                    arguments_text
                )

                if not isinstance(
                    arguments,
                    dict,
                ):
                    raise ValueError(
                        "工具参数必须是JSON对象。"
                    )

            except (
                json.JSONDecodeError,
                ValueError,
            ) as error:
                arguments = {}

                tool_output = {
                    "success": False,
                    "error_type": (
                        type(error).__name__
                    ),
                    "error_message": (
                        "模型生成的工具参数"
                        "不是有效JSON对象："
                        f"{arguments_text}"
                    ),
                }

            else:
                if tool_name == "ask_pdf_fulltext":
                    arguments["top_k"] = int(
                        default_rag_top_k
                    )

                callable_tool = (
                    TOOL_REGISTRY.get(
                        tool_name
                    )
                )

                if callable_tool is None:
                    tool_output = {
                        "success": False,
                        "error_type": (
                            "UnknownToolError"
                        ),
                        "error_message": (
                            "没有注册工具："
                            f"{tool_name}"
                        ),
                    }

                else:
                    tool_started_at = (
                        time.perf_counter()
                    )

                    try:
                        raw_output = (
                            callable_tool(
                                **arguments
                            )
                        )

                        tool_output = (
                            _to_jsonable(
                                raw_output
                            )
                        )

                    except Exception as error:
                        tool_output = {
                            "success": False,
                            "error_type": (
                                type(error)
                                .__name__
                            ),
                            "error_message": (
                                str(error)
                            ),
                        }

                    tool_duration_ms = (
                        time.perf_counter()
                        - tool_started_at
                    ) * 1000

            trace = {
                "round": round_number,
                "call_id": call_id,
                "tool_name": tool_name,
                "arguments": (
                    arguments
                ),
                "output": tool_output,
                "success": not (
                    isinstance(
                        tool_output,
                        dict,
                    )
                    and tool_output.get(
                        "success"
                    )
                    is False
                ),
                "duration_ms": round(
                    float(tool_duration_ms),
                    2,
                ),
            }

            tool_traces.append(
                trace
            )

            if (
                tool_name
                == "ask_pdf_fulltext"
                and isinstance(
                    tool_output,
                    dict,
                )
                and tool_output.get(
                    "ready"
                )
                is True
            ):
                grounded_answer = str(
                    tool_output.get(
                        "grounded_answer",
                        "",
                    )
                ).strip()

                if grounded_answer:
                    grounded_answer_override = (
                        grounded_answer
                    )

            input_items.append(
                {
                    "type": (
                        "function_call_output"
                    ),
                    "call_id": call_id,
                    "output": json.dumps(
                        tool_output,
                        ensure_ascii=False,
                        default=str,
                    ),
                }
            )

    raise RuntimeError(
        "Agent工具调用轮数超过限制，"
        "可能出现了重复调用。"
    )



def run_persisted_agent_turn(
    *,
    session_id: str,
    user_content: str,
    maximum_history_messages: int = 20,
    maximum_tool_rounds: int = 8,
    model_override: str | None = None,
    default_rag_top_k: int = 6,
) -> dict[str, Any]:
    """
    保存用户消息，执行Agent，再保存助手回答和工具调用。

    该函数是Streamlit页面的高层入口，避免界面层自行拼接
    数据库写入、历史加载和工具审计逻辑。
    """

    clean_content = user_content.strip()

    if not clean_content:
        raise ValueError("用户消息不能为空。")

    user_message_id = save_agent_message(
        session_id=session_id,
        role="user",
        content=clean_content,
    )

    messages = list_agent_messages(
        session_id,
        limit=max(
            maximum_history_messages,
            20,
        ),
    )

    try:
        result = run_agent_turn(
            messages=messages,
            maximum_history_messages=(
                maximum_history_messages
            ),
            maximum_tool_rounds=(
                maximum_tool_rounds
            ),
            model_override=model_override,
            default_rag_top_k=(
                default_rag_top_k
            ),
        )

    except Exception as error:
        error_text = (
            "Agent运行失败："
            f"{type(error).__name__}: {error}"
        )

        assistant_message_id = (
            save_agent_message(
                session_id=session_id,
                role="assistant",
                content=error_text,
                metadata={
                    "success": False,
                    "error_type": (
                        type(error).__name__
                    ),
                    "error_message": str(error),
                    "user_message_id": (
                        user_message_id
                    ),
                },
            )
        )

        raise RuntimeError(
            error_text
        ) from error

    answer = str(
        result.get("answer", "")
    ).strip()

    metadata = {
        "success": True,
        "final_model": result.get(
            "final_model"
        ),
        "used_models": result.get(
            "used_models",
            [],
        ),
        "tool_rounds": result.get(
            "tool_rounds",
            0,
        ),
        "tool_call_count": len(
            result.get(
                "tool_traces",
                [],
            )
        ),
        "user_message_id": (
            user_message_id
        ),
        "runtime_parameters": {
            "model_override": (
                str(model_override or "").strip()
                or None
            ),
            "maximum_history_messages": (
                maximum_history_messages
            ),
            "maximum_tool_rounds": (
                maximum_tool_rounds
            ),
            "default_rag_top_k": (
                default_rag_top_k
            ),
        },
    }

    assistant_message_id = save_agent_message(
        session_id=session_id,
        role="assistant",
        content=answer,
        model_name=result.get(
            "final_model"
        ),
        latency_ms=result.get(
            "latency_ms"
        ),
        metadata=metadata,
    )

    tool_call_ids = save_agent_tool_calls(
        session_id=session_id,
        assistant_message_id=(
            assistant_message_id
        ),
        traces=result.get(
            "tool_traces",
            [],
        ),
    )

    return {
        **result,
        "session_id": session_id,
        "user_message_id": (
            user_message_id
        ),
        "assistant_message_id": (
            assistant_message_id
        ),
        "tool_call_ids": (
            tool_call_ids
        ),
    }