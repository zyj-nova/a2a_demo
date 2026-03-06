"""
orchestrator.py
---------------
主协调 Agent（Orchestrator）
- 职责: 接收用户请求，协调 Research Agent 和 Summary Agent 完成完整的研究分析任务
- 流程:
    用户 → Orchestrator → Research Agent (SSE Streaming, 慢)
                       → Summary Agent (同步, 快)
                       → 汇总结果返回用户

启动: python orchestrator.py

依赖（先启动两个子 Agent）:
    python research_agent.py   # 端口 8001
    python summary_agent.py    # 端口 8002
"""

import asyncio
import uuid
import httpx

from a2a.client import A2AClient
from a2a.types import (
    MessageSendParams,
    SendMessageRequest,
    SendStreamingMessageRequest,
    Message,
    Role,
    Part,
    TextPart,
    TaskStatusUpdateEvent,
    TaskArtifactUpdateEvent,
    TaskState,
)


# ─────────────────────────────────────────────
# 工具函数：从 A2A 响应中提取文本内容
# ─────────────────────────────────────────────

def extract_artifact_text(event) -> str | None:
    """从 TaskArtifactUpdateEvent 中提取文本。"""
    if isinstance(event.root, TaskArtifactUpdateEvent):
        for part in event.root.artifact.parts:
            if isinstance(part.root, TextPart):
                return part.root.text
    return None


def build_message(text: str, context_id: str | None = None) -> Message:
    """构建 A2A 消息对象。"""
    msg = Message(
        messageId=str(uuid.uuid4()),
        role=Role.user,
        parts=[Part(root=TextPart(text=text))],
    )
    if context_id:
        msg.contextId = context_id
    return msg


# ─────────────────────────────────────────────
# 核心流程
# ─────────────────────────────────────────────

async def run_pipeline(topic: str) -> str:
    """
    执行完整的研究 → 总结流水线。

    Step 1: 调用 Research Agent（SSE Streaming）
            - message/stream 请求，SSE 连接保持直到任务完成
            - 实时打印进度状态
            - 收集最终的 research report artifact

    Step 2: 调用 Summary Agent（同步）
            - message/send 请求，普通 HTTP 一问一答
            - 传入 Step1 的研究报告，获取结构化摘要
    """

    print(f"\n{'='*60}")
    print(f"🎯 开始研究主题: {topic}")
    print(f"{'='*60}\n")

    async with httpx.AsyncClient(timeout=120) as http_client:

        # ─────────────────────────────────────────
        # STEP 1: 调用 Research Agent（SSE Streaming）
        # ─────────────────────────────────────────
        print("📡 [Step 1] 连接 Research Agent (streaming)...")
        research_client = A2AClient(httpx_client=http_client, url="http://localhost:8001")

        research_request = SendStreamingMessageRequest(
            id=str(uuid.uuid4()),
            params=MessageSendParams(
                message=build_message(f"请研究以下主题并提供详细报告: {topic}")
            ),
        )

        research_report = ""
        async for event_response in research_client.send_message_streaming(research_request):
            event = event_response.root.result
            print(event)
            if isinstance(event, TaskStatusUpdateEvent):
                status = event.status
                if status.message:
                    for part in status.message.parts:
                        if isinstance(part.root, TextPart):
                            print(f"  [{status.state.value}] {part.root.text}")
                if event.final:
                    print(f"\n✅ Research Agent 完成，状态: {status.state.value}")
                    break

            elif isinstance(event, TaskArtifactUpdateEvent):
                for part in event.artifact.parts:
                    if isinstance(part.root, TextPart):
                        research_report += part.root.text
                print(f"\n📄 收到研究报告 ({len(research_report)} 字符)")

        if not research_report:
            return "❌ Research Agent 未返回有效报告"

        print(f"\n--- 研究报告预览 ---\n{research_report[:300]}...\n")

        # ─────────────────────────────────────────
        # STEP 2: 调用 Summary Agent（同步请求）
        # ─────────────────────────────────────────
        print("📡 [Step 2] 调用 Summary Agent (同步)...")
        summary_client = A2AClient(httpx_client=http_client, url="http://localhost:8002")

        summary_request = SendMessageRequest(
            id=str(uuid.uuid4()),
            params=MessageSendParams(
                message=build_message(
                    f"请对以下研究报告进行总结:\n\n{research_report}"
                )
            ),
        )

        summary_response = await summary_client.send_message(summary_request)

        # 从响应中提取总结文本
        final_summary = ""
        result = summary_response.root.result
        if hasattr(result, "artifacts"):
            for artifact in (result.artifacts or []):
                for part in artifact.parts:
                    if isinstance(part.root, TextPart):
                        final_summary += part.root.text
        elif hasattr(result, "status") and result.status.message:
            for part in result.status.message.parts:
                if isinstance(part.root, TextPart):
                    final_summary += part.root.text

        print("✅ Summary Agent 完成\n")

        return final_summary


# ─────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────

async def main():
    # 模拟用户输入的研究主题
    topic = "大型语言模型 (LLM) 在企业中的应用现状与未来趋势"

    try:
        result = await run_pipeline(topic)

        print(f"\n{'='*60}")
        print("📊 最终分析报告")
        print(f"{'='*60}")
        print(result)
        print(f"{'='*60}\n")

    except httpx.ConnectError as e:
        print(f"\n❌ 连接失败: {e}")
        print("请确保先启动子 Agent:")
        print("  python research_agent.py   (端口 8001)")
        print("  python summary_agent.py    (端口 8002)")


if __name__ == "__main__":
    asyncio.run(main())
