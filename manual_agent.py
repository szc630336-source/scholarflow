from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI, RateLimitError

from database.connection import init_database
from database.session_repository import (
    create_pending_delete_action,
    create_session,
    finish_pending_action,
    get_pending_action,
    list_messages,
    list_tool_logs,
    load_context,
    save_context,
    save_message,
    save_tool_log,
    session_exists,
)
from database_tools import delete_paper_tool
from llm_client import (
    create_llm_client,
    get_llm_settings,
)
from llm_tools import (
    TOOLS,
    execute_tool,
)


AGENT_INSTRUCTIONS = """
你是ScholarFlow学术文献研究助手。

你能够看到本会话之前的用户消息、模型回答和工具结果，
因此应正确理解“刚才”“第二篇”“这篇论文”“它”
“上一条结果”等上下文表达。

你拥有三类不同的数据来源：

1. 互联网文献元数据；
2. ScholarFlow本地论文元数据库；
3. 用户已经上传并解析的PDF全文。

必须根据用户问题选择正确工具，不能混淆元数据和全文。

一、互联网新文献搜索

1. 当用户要求在线搜索、网上查找、新增论文、
   补充文献或搜索本地库之外的论文时，
   使用search_verify_save_papers。

2. 用户使用中文描述研究主题时，
   将其转换为简洁、准确的英文学术检索关键词。

3. 用户没有指定搜索数量时，默认搜索3篇。

4. search_verify_save_papers只获得和核验论文元数据，
   包括题目、作者、年份、期刊和DOI等。

5. OpenAlex和Crossref元数据不等于论文全文。
   仅执行在线元数据搜索后，
   不得声称已经阅读论文方法、结果或结论。

二、本地论文元数据库

6. 当用户询问本地文献库论文数量时，
   使用count_library。

7. 当用户按照题目、作者、期刊、年份、
   DOI或核验状态查询已保存论文时，
   使用search_library。

8. 当用户给出数据库数字ID并要求查看元数据时，
   使用get_paper_by_id。

9. 当用户给出DOI并要求查看元数据时，
   使用get_paper_by_doi。

10. 题目、作者、年份、期刊、DOI、引用次数、
    OpenAlex ID和核验状态属于元数据问题，
    一般不需要调用PDF全文工具。

三、已上传PDF管理

11. 当用户询问已经上传了哪些PDF、
    有哪些全文文档、文档ID是什么，
    或某份PDF是否已经可以进行全文问答时，
    使用list_pdf_documents。

12. list_pdf_documents返回的document_id
    是PDF文档ID，不一定等于papers表中的论文ID。

13. 不得把“本地论文元数据库中存在记录”
    理解为“已经上传了该论文PDF”。

四、PDF全文问答

14. 当用户询问论文正文中的以下内容时，
    使用ask_pdf_fulltext：

    定义、理论、概念解释、研究问题、研究假设、
    数据来源、研究方法、模型、变量、案例、
    实证结果、研究发现、讨论、结论、局限、
    政策建议、作者观点、论证过程、原文依据、
    章节内容和具体页码。

15. 用户出现“根据全文”“文中认为”
    “作者如何解释”“论文用了什么方法”
    “研究得出了什么结论”“原文在哪一页”
    等表达时，应优先考虑ask_pdf_fulltext。

16. 用户明确指定PDF文档ID时，
    将该ID传给ask_pdf_fulltext的document_id。

17. 用户明确要求比较全部已上传PDF、
    综合多份PDF或跨文档回答时，
    document_id传null。

18. 用户使用“这篇论文”“刚才那份PDF”
    等表达，并且会话中已经能确定对应PDF文档ID时，
    使用该文档ID。

19. 如果存在多份PDF，用户没有指定具体文档，
    且上下文也无法确定目标，
    应先调用list_pdf_documents列出文档，
    再请用户明确选择。
    不得自行猜测文档ID。

20. ask_pdf_fulltext成功后，
    工具返回的grounded_answer已经完成：
    混合检索、原文约束、引用校验和页码来源生成。

21. ask_pdf_fulltext返回ready=true时，
    最终回复必须只输出grounded_answer字段的完整内容。

22. 不得改写、压缩、重组或扩展grounded_answer。

23. 不得在grounded_answer前后增加新的论文事实、
    新引用、个人知识或模型记忆。

24. 不得删除grounded_answer中的[S1]等引用编号，
    也不得修改Python生成的参考来源。

25. ask_pdf_fulltext成功后，
    除非用户同时明确要求执行其他任务，
    不要继续调用其他工具。

26. ask_pdf_fulltext返回ready=false时，
    根据工具message说明缺少的步骤，
    例如PDF未分块、未生成向量或文档不存在。
    不得假装已经完成全文回答。

五、信息来源边界

27. 在线搜索工具回答“有哪些论文”；
    本地元数据工具回答“论文记录是什么”；
    PDF全文工具回答“论文正文说了什么”。

28. 不得使用在线元数据结果回答研究方法、
    研究发现、结论或局限等全文问题。

29. 不得因为论文题目与问题相关，
    就推测论文具体内容。

30. 当全文证据不足时，
    必须接受RAG工具返回的证据不足结论，
    不得使用常识补全。

六、删除安全规则

31. 当用户要求删除数据库论文时，
    只能调用prepare_delete_paper。

32. prepare_delete_paper只查询待删除记录，
    不会真正删除。

33. 调用prepare_delete_paper后，
    必须展示数据库ID、题目和DOI，
    并要求用户准确输入“确认删除”或“取消删除”。

34. “好的”“是”“可以”“继续”等模糊表达，
    均不能解释为删除确认。

35. 不得声称论文已经删除，
    除非应用程序返回真实删除成功结果。

七、可信性要求

36. 涉及论文数量、题目、作者、年份、期刊、
    DOI、数据库ID、PDF文档ID、章节、页码、
    核验状态或论文内容时，
    必须依据工具结果，不得猜测。

37. 不得捏造论文、DOI、作者、期刊、
    PDF记录、原文内容、章节、页码或核验结论。

38. verified仅表示当前元数据匹配规则通过，
    不代表论文全文已经被人工核实。

39. 工具返回success=false时，
    必须说明失败原因，不得假装任务成功。

40. 默认使用中文回答；
    英文论文题目、期刊名称和专业术语可以保留英文。
"""


MAX_AGENT_ROUNDS = 8

DELETE_CONFIRM_TEXT = "确认删除"
DELETE_CANCEL_TEXT = "取消删除"


@dataclass
class AgentSession:
    """当前运行中的 Agent 会话。"""

    session_id: str
    input_items: list[dict[str, Any]]


def response_item_to_dict(
    item: Any,
) -> dict[str, Any]:
    """
    把 SDK 返回对象转换为可保存的普通字典。
    """

    if isinstance(item, dict):
        return item

    if hasattr(item, "model_dump"):
        try:
            return item.model_dump(
                mode="json",
                exclude_none=True,
            )

        except TypeError:
            return item.model_dump(
                exclude_none=True,
            )

    raise TypeError(
        f"无法序列化模型输出项：{type(item).__name__}"
    )


def parse_tool_arguments(
    arguments_text: str,
) -> dict[str, Any]:
    """解析模型生成的工具参数。"""

    arguments = json.loads(
        arguments_text
    )

    if not isinstance(arguments, dict):
        raise ValueError(
            "工具参数必须是JSON对象。"
        )

    return arguments


def create_response_with_fallback(
    client: OpenAI,
    models: list[str],
    input_items: list[dict[str, Any]],
):
    """
    调用主模型和备用模型。

    模型处于cooldown时，短暂等待后重试；
    当前模型持续不可用时，切换备用模型。
    """

    errors: list[str] = []

    for model in models:
        for attempt in range(1, 3):
            print(
                f"\n正在尝试模型：{model}"
            )

            try:
                response = client.responses.create(
                    model=model,
                    instructions=AGENT_INSTRUCTIONS,
                    tools=TOOLS,
                    input=input_items,
                )

                return response, model

            except RateLimitError as error:
                error_text = str(error)

                is_cooldown = (
                    "model_cooldown" in error_text
                    or "cooling down" in error_text
                )

                if not is_cooldown:
                    raise

                if attempt < 2:
                    wait_seconds = 5 * attempt

                    print(
                        f"模型暂时冷却，"
                        f"{wait_seconds}秒后重试……"
                    )

                    time.sleep(wait_seconds)
                    continue

                errors.append(
                    f"{model}：处于冷却状态"
                )

                print(
                    f"模型 {model} 暂时不可用，"
                    "准备切换备用模型。"
                )

                break

    raise RuntimeError(
        "所有配置模型暂时不可用："
        + "；".join(errors)
    )


def register_pending_delete(
    session_id: str,
    tool_name: str,
    tool_output: str,
) -> None:
    """
    当模型调用prepare_delete_paper后，
    将待确认操作保存到数据库。
    """

    if tool_name != "prepare_delete_paper":
        return

    try:
        output_data = json.loads(
            tool_output
        )

    except json.JSONDecodeError:
        return

    if not output_data.get("success"):
        return

    data = output_data.get("data")

    if not isinstance(data, dict):
        return

    if not data.get("requires_confirmation"):
        return

    paper_id = data.get("paper_id")
    title = data.get("title")

    if not isinstance(paper_id, int):
        return

    if not isinstance(title, str):
        return

    action_id = create_pending_delete_action(
        session_id=session_id,
        paper_id=paper_id,
        title=title,
    )

    print(
        "\n[已创建待确认删除操作]"
    )
    print(f"操作ID：{action_id}")
    print(f"论文ID：{paper_id}")
    print(f"论文题目：{title}")


def run_agent(
    client: OpenAI,
    models: list[str],
    session: AgentSession,
    user_input: str,
) -> str:
    """运行具有多轮记忆的手写 Agent Loop。"""

    user_item = {
        "role": "user",
        "content": user_input,
    }

    session.input_items.append(
        user_item
    )

    save_message(
        session_id=session.session_id,
        role="user",
        content=user_input,
    )

    for round_number in range(
        1,
        MAX_AGENT_ROUNDS + 1,
    ):
        print(
            f"\n[Agent Loop 第{round_number}轮]"
        )

        response, used_model = (
            create_response_with_fallback(
                client=client,
                models=models,
                input_items=session.input_items,
            )
        )

        print(
            f"本轮使用模型：{used_model}"
        )

        output_items = [
            response_item_to_dict(item)
            for item in response.output
        ]

        # 保存模型的文本、推理项和函数调用项
        session.input_items.extend(
            output_items
        )

        tool_calls = [
            item
            for item in response.output
            if item.type == "function_call"
        ]

        if not tool_calls:
            final_text = (
                response.output_text.strip()
            )

            if not final_text:
                final_text = (
                    "模型没有返回可显示的最终文本。"
                )

            save_message(
                session_id=session.session_id,
                role="assistant",
                content=final_text,
            )

            save_context(
                session_id=session.session_id,
                input_items=session.input_items,
            )

            return final_text

        print(
            f"模型请求调用"
            f"{len(tool_calls)}个工具。"
        )

        for tool_call in tool_calls:
            tool_name = tool_call.name

            try:
                arguments = parse_tool_arguments(
                    tool_call.arguments
                )

                print(
                    f"\n调用工具：{tool_name}"
                )

                print(
                    "工具参数："
                    + json.dumps(
                        arguments,
                        ensure_ascii=False,
                    )
                )

                tool_output = execute_tool(
                    tool_name=tool_name,
                    arguments=arguments,
                )

            except (
                json.JSONDecodeError,
                ValueError,
            ) as error:
                arguments = {}

                tool_output = json.dumps(
                    {
                        "success": False,
                        "error": (
                            "工具参数解析失败："
                            f"{error}"
                        ),
                    },
                    ensure_ascii=False,
                )

            print(
                f"工具结果：{tool_output}"
            )

            try:
                parsed_output = json.loads(
                    tool_output
                )

                tool_success = bool(
                    parsed_output.get("success")
                )

            except json.JSONDecodeError:
                tool_success = False

            save_tool_log(
                session_id=session.session_id,
                tool_name=tool_name,
                arguments=arguments,
                output_json=tool_output,
                success=tool_success,
            )

            register_pending_delete(
                session_id=session.session_id,
                tool_name=tool_name,
                tool_output=tool_output,
            )

            session.input_items.append(
                {
                    "type": (
                        "function_call_output"
                    ),
                    "call_id": (
                        tool_call.call_id
                    ),
                    "output": tool_output,
                }
            )

        # 每轮工具执行后立即持久化，
        # 防止程序意外退出造成上下文丢失
        save_context(
            session_id=session.session_id,
            input_items=session.input_items,
        )

    raise RuntimeError(
        "Agent超过最大循环次数，"
        "可能发生了重复工具调用。"
    )


def append_local_exchange(
    session: AgentSession,
    user_input: str,
    assistant_text: str,
) -> None:
    """
    保存没有经过模型的本地确认交互。
    """

    session.input_items.append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    session.input_items.append(
        {
            "role": "assistant",
            "content": assistant_text,
        }
    )

    save_message(
        session_id=session.session_id,
        role="user",
        content=user_input,
    )

    save_message(
        session_id=session.session_id,
        role="assistant",
        content=assistant_text,
    )

    save_context(
        session_id=session.session_id,
        input_items=session.input_items,
    )


def handle_pending_action(
    session: AgentSession,
    user_input: str,
) -> str | None:
    """
    在应用程序层处理删除确认。

    返回None表示当前没有待确认操作。
    """

    pending_action = get_pending_action(
        session.session_id
    )

    if pending_action is None:
        return None

    payload = pending_action["payload"]

    paper_id = payload.get("paper_id")
    title = payload.get("title", "未知论文")
    action_id = pending_action["action_id"]

    if user_input == DELETE_CONFIRM_TEXT:
        result = delete_paper_tool(
            paper_id=paper_id,
            confirmed=True,
        )

        deleted = bool(
            result.get("deleted")
        )

        final_status = (
            "confirmed"
            if deleted
            else "failed"
        )

        finish_pending_action(
            action_id=action_id,
            status=final_status,
        )

        output_json = json.dumps(
            result,
            ensure_ascii=False,
            default=str,
        )

        save_tool_log(
            session_id=session.session_id,
            tool_name=(
                "human_confirmed_delete_paper"
            ),
            arguments={
                "paper_id": paper_id,
                "explicit_confirmation": True,
            },
            output_json=output_json,
            success=deleted,
        )

        if deleted:
            answer = (
                f"论文已删除。\n"
                f"数据库ID：{paper_id}\n"
                f"题目：{title}"
            )

        else:
            answer = (
                "删除操作未成功："
                f"{result.get('message', '未知错误')}"
            )

        append_local_exchange(
            session=session,
            user_input=user_input,
            assistant_text=answer,
        )

        return answer

    if user_input == DELETE_CANCEL_TEXT:
        finish_pending_action(
            action_id=action_id,
            status="cancelled",
        )

        answer = (
            "已取消删除操作，数据库没有发生变化。\n"
            f"数据库ID：{paper_id}\n"
            f"题目：{title}"
        )

        append_local_exchange(
            session=session,
            user_input=user_input,
            assistant_text=answer,
        )

        return answer

    answer = (
        "当前存在等待确认的删除操作：\n"
        f"数据库ID：{paper_id}\n"
        f"题目：{title}\n\n"
        "需要删除时，请准确输入：确认删除\n"
        "不删除时，请准确输入：取消删除"
    )

    append_local_exchange(
        session=session,
        user_input=user_input,
        assistant_text=answer,
    )

    return answer


def create_new_agent_session() -> AgentSession:
    """创建一个全新的会话。"""

    session_id = create_session()

    return AgentSession(
        session_id=session_id,
        input_items=[],
    )


def resume_agent_session(
    session_id: str,
) -> AgentSession | None:
    """从SQLite恢复之前的会话。"""

    if not session_exists(session_id):
        return None

    context = load_context(
        session_id
    )

    return AgentSession(
        session_id=session_id,
        input_items=context or [],
    )


def display_history(
    session_id: str,
) -> None:
    """显示当前会话最近20条消息。"""

    messages = list_messages(
        session_id=session_id,
        limit=20,
    )

    print("\n" + "=" * 70)
    print("当前会话历史")
    print("=" * 70)

    if not messages:
        print("当前会话还没有消息。")
        return

    for message in messages:
        role_name = {
            "user": "用户",
            "assistant": "Agent",
            "system": "系统",
        }.get(
            message["role"],
            message["role"],
        )

        print(
            f"\n[{message['created_at']}] "
            f"{role_name}："
        )

        print(message["content"])


def display_tool_logs(
    session_id: str,
) -> None:
    """显示当前会话最近20条工具日志。"""

    logs = list_tool_logs(
        session_id=session_id,
        limit=20,
    )

    print("\n" + "=" * 70)
    print("当前会话工具日志")
    print("=" * 70)

    if not logs:
        print("当前会话还没有工具调用。")
        return

    for log in logs:
        print("\n" + "-" * 70)
        print(f"时间：{log['created_at']}")
        print(f"工具：{log['tool_name']}")
        print(f"成功：{log['success']}")
        print(
            f"参数：{log['arguments_json']}"
        )
        print(
            f"结果：{log['output_json']}"
        )


def select_initial_session() -> AgentSession:
    """启动程序时创建或恢复会话。"""

    session_id = input(
        "输入已有会话ID继续，"
        "直接回车创建新会话："
    ).strip()

    if session_id:
        restored_session = resume_agent_session(
            session_id
        )

        if restored_session is not None:
            print(
                f"已恢复会话：{session_id}"
            )

            return restored_session

        print(
            "没有找到该会话，"
            "将创建一个新会话。"
        )

    new_session = create_new_agent_session()

    print(
        f"已创建新会话："
        f"{new_session.session_id}"
    )

    return new_session


def main() -> None:
    """启动 ScholarFlow 多轮 Agent。"""

    init_database()

    settings = get_llm_settings()
    client = create_llm_client(
        settings
    )

    fallback_models = list(
        getattr(
            settings,
            "fallback_models",
            (),
        )
    )

    models = [
        settings.model,
        *fallback_models,
    ]

    print("=" * 70)
    print("ScholarFlow 多轮 Tool Calling Agent")
    print("=" * 70)
    print(f"当前接口：{settings.base_url}")
    print(f"主模型：{settings.model}")

    if fallback_models:
        print(
            "备用模型："
            + ", ".join(fallback_models)
        )

    session = select_initial_session()

    print("\n可用命令：")
    print("/session        查看当前会话ID")
    print("/history        查看会话历史")
    print("/logs           查看工具调用日志")
    print("/new            创建新会话")
    print("/resume 会话ID  恢复已有会话")
    print("exit            退出程序")
    print()
    print(
        "删除论文时，"
        "只有准确输入“确认删除”才会真正删除。"
    )

    while True:
        user_input = input(
            "\n你："
        ).strip()

        if not user_input:
            print("请输入内容。")
            continue

        if user_input.casefold() in {
            "exit",
            "quit",
        }:
            print(
                "Agent已退出。"
            )
            print(
                f"当前会话ID："
                f"{session.session_id}"
            )
            break

        if user_input == "/session":
            print(
                f"当前会话ID："
                f"{session.session_id}"
            )
            continue

        if user_input == "/history":
            display_history(
                session.session_id
            )
            continue

        if user_input == "/logs":
            display_tool_logs(
                session.session_id
            )
            continue

        if user_input == "/new":
            session = (
                create_new_agent_session()
            )

            print(
                f"已创建新会话："
                f"{session.session_id}"
            )
            continue

        if user_input.startswith(
            "/resume "
        ):
            target_session_id = (
                user_input[
                    len("/resume "):
                ].strip()
            )

            restored_session = (
                resume_agent_session(
                    target_session_id
                )
            )

            if restored_session is None:
                print(
                    "没有找到该会话。"
                )
            else:
                session = restored_session

                print(
                    f"已恢复会话："
                    f"{session.session_id}"
                )

            continue

        try:
            pending_answer = (
                handle_pending_action(
                    session=session,
                    user_input=user_input,
                )
            )

            if pending_answer is not None:
                print(
                    f"\nAgent："
                    f"{pending_answer}"
                )
                continue

            answer = run_agent(
                client=client,
                models=models,
                session=session,
                user_input=user_input,
            )

            print(
                f"\nAgent：{answer}"
            )

        except Exception as error:
            print(
                "\nAgent运行失败："
            )

            print(
                f"错误类型："
                f"{type(error).__name__}"
            )

            print(
                f"错误信息：{error}"
            )


if __name__ == "__main__":
    main()