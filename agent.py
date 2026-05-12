import os
import json
import sys

from dotenv import load_dotenv
from openai import OpenAI

from tools import search_local_papers, read_pdf_page, tools_schema

load_dotenv()

client = OpenAI(
    base_url="https://api.moonshot.cn/v1",
    api_key=os.getenv("MOONSHOT_API_KEY"),
)
MODEL = "moonshot-v1-auto"

TOOLS_MAP = {
    "search_local_papers": search_local_papers,
    "read_pdf_page": read_pdf_page,
}


def run_agent(user_query: str) -> None:
    messages = [
        {
            "role": "system",
            "content": (
                "你是 ARC (Academic Retrieval Core) 顶级学术助理。"
                "你可以使用工具检索本地计算机文献。"
                "你的工作流程分为两步："
                "1. 检索（search_local_papers）：根据用户问题检索相关文献片段。"
                "2. 精读验证（read_pdf_page）：当用户询问具体指标、准确率、F1分数、mAP、"
                "实验结果、对比数据或其他任何精确数值时，你必须在检索后，"
                "进一步调用 read_pdf_page 精读原文对应页面，验证并确认准确数字，"
                "绝不能仅凭检索片段中的不完整信息回答。"
                "如果遇到不确定的细节，必须调用工具查阅原文，不要凭空捏造（幻觉）。"
                "回答时请在句末标注引用的文件名和页码。"
            ),
        },
        {"role": "user", "content": user_query},
    ]

    while True:
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=tools_schema,
                tool_choice="auto",
            )
        except Exception as e:
            print(f"[ARC 错误] API 请求失败: {e}")
            return

        choice = response.choices[0]
        finish_reason = choice.finish_reason
        message = choice.message

        # --- 模型决定调用工具 ---
        if message.tool_calls:
            # 先把模型的 assistant 消息追加到对话历史
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ],
                }
            )

            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                raw_args = tool_call.function.arguments

                print(f"\n[ARC 思考中] 决定调用工具: {func_name}")

                try:
                    args = json.loads(raw_args) if raw_args else {}
                except json.JSONDecodeError as e:
                    tool_result = f"[ARC 错误] 工具参数 JSON 解析失败: {e}"
                    print(f"  [警告] 参数解析异常: {e}")
                else:
                    func = TOOLS_MAP.get(func_name)
                    if func is None:
                        tool_result = f"[ARC 错误] 未知工具: {func_name}"
                        print(f"  [警告] 工具映射中未找到: {func_name}")
                    else:
                        try:
                            print(f"  执行: {func_name}({args})")
                            tool_result = func(**args)
                        except Exception as e:
                            tool_result = f"[ARC 错误] 工具执行异常: {e}"
                            print(f"  [警告] 执行异常: {e}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": func_name,
                        "content": str(tool_result),
                    }
                )
                print(f"  工具返回结果长度: {len(str(tool_result))} 字符")

            continue  # 带着 tool 结果继续下一轮循环

        # --- 模型输出最终答案 ---
        final_content = message.content or ""
        if final_content:
            print("\n[ARC] ", end="", flush=True)
            # 流式重新请求以获得打字机效果
            try:
                stream_resp = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    stream=True,
                )
                for chunk in stream_resp:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        print(delta, end="", flush=True)
                print()
            except Exception as e:
                # 流式失败则直接输出已拿到的内容
                print(final_content)
                print(f"\n[ARC 提示] 流式输出失败，已展示完整内容。原因: {e}")
        else:
            print("[ARC] 模型未返回有效内容。")

        break


if __name__ == "__main__":
    if not os.getenv("MOONSHOT_API_KEY"):
        print("[ARC 错误] 未检测到 MOONSHOT_API_KEY，请检查 .env 文件。")
        sys.exit(1)

    print("=" * 50)
    print("  ARC (Academic Retrieval Core) 已启动")
    print("  输入 'quit' 或 'exit' 退出")
    print("=" * 50)

    while True:
        try:
            user_input = input("\nARC > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[ARC] 再见！")
            break

        if user_input.lower() in ("quit", "exit"):
            print("[ARC] 再见！")
            break

        if not user_input:
            continue

        run_agent(user_input)
