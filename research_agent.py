"""
research_agent.py
-----------------
研究 Agent（子 Agent 1）
- 端口: 8001
- 职责: 深度研究一个主题，返回详细信息（模拟耗时操作）
- 传输: 支持 SSE Streaming（capabilities.streaming=True）
- 技术栈: LangChain ReAct Agent + A2A SDK

启动: python research_agent.py
"""

import asyncio
import uuid
import uvicorn
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCard,
    AgentCapabilities,
    AgentSkill,
    TaskStatusUpdateEvent,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatus,
    Part,
    TextPart,
    Artifact,
    Message,
    Role,
)

load_dotenv()

# ─────────────────────────────────────────────
# 1. 定义 LangChain 工具
# ─────────────────────────────────────────────

@tool
def search_web(query: str) -> str:
    """Search the web for information about a topic."""
    # 真实场景可接入 Tavily / SerpAPI，这里用模拟数据
    import time
    time.sleep(1)  # 模拟网络延迟
    return (
        f"[Web Search Result for '{query}']\n"
        f"- Source 1: {query} has been widely studied in 2024-2025.\n"
        f"- Source 2: Key findings show significant advancements in {query}.\n"
        f"- Source 3: Experts predict major breakthroughs in {query} by 2026."
    )

@tool
def fetch_statistics(topic: str) -> str:
    """Fetch statistical data and metrics for a given topic."""
    import time
    time.sleep(1)  # 模拟数据库查询延迟
    return (
        f"[Statistics for '{topic}']\n"
        f"- Market size: $45.2B (2025)\n"
        f"- Growth rate: 23.4% YoY\n"
        f"- Top players: Company A (32%), Company B (28%), Others (40%)"
    )


# ─────────────────────────────────────────────
# 2. 构建 LangChain ReAct Agent
# ─────────────────────────────────────────────

llm = ChatOpenAI(temperature=0, model='deepseek-chat', base_url=os.getenv('OPENAI_BASE_URL'), api_key=os.getenv('OPENAI_API_KEY'))

research_graph = create_react_agent(
    model=llm,
    tools=[search_web, fetch_statistics],
    prompt=(
        "You are a professional research agent. "
        "When given a topic, search the web and fetch statistics to provide "
        "a comprehensive research report. Be thorough and detailed."
    ),
)


# ─────────────────────────────────────────────
# 3. 实现 A2A AgentExecutor（核心接口）
# ─────────────────────────────────────────────

class ResearchAgentExecutor(AgentExecutor):
    """将 LangGraph Agent 包装成 A2A 兼容的 Executor。"""

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        # 提取用户消息文本
        user_text = ""
        for part in context.message.parts:
            if isinstance(part.root, TextPart):
                user_text += part.root.text

        # ① 推送 working 状态，告知调用方任务开始
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                contextId=context.context_id,
                taskId=context.task_id,
                final=False,
                status=TaskStatus(state=TaskState.working),
                message=Message(
                    messageId=str(uuid.uuid4()),
                    role=Role.agent,
                    parts=[Part(root=TextPart(text=f"🔍 开始研究主题: {user_text}"))],
                ),
            )
        )

        # ② 调用 LangGraph Agent（同步调用包在线程里跑）
        result_chunks = []
        try:
            # 用 astream 异步流式获取 LangGraph 中间步骤
            async for chunk in research_graph.astream(
                {"messages": [("user", user_text)]},
                stream_mode="updates",):
                # 每个工具调用完成时推送进度更新
                for node, output in chunk.items():
                    if node == "tools":
                        for msg in output.get("messages", []):
                            progress_text = f"⚙️ 工具执行完毕: {msg.content[:100]}..."
                            await event_queue.enqueue_event(
                                TaskStatusUpdateEvent(
                                    contextId=context.context_id,
                                    taskId=context.task_id,
                                    final=False,
                                    status=TaskStatus(state=TaskState.working),
                                    message=Message(
                                        messageId=str(uuid.uuid4()),
                                        role=Role.agent,
                                        parts=[Part(root=TextPart(text=progress_text))],
                                    ),
                                )
                            )
                    elif node == "agent":
                        for msg in output.get("messages", []):
                            if hasattr(msg, "content") and msg.content:
                                result_chunks.append(msg.content)

        except Exception as e:
            # 出错推送 failed 状态
            await event_queue.enqueue_event(
                TaskStatusUpdateEvent(
                    contextId=context.context_id,
                    taskId=context.task_id,
                    final=True,
                    status=TaskStatus(state=TaskState.failed),
                    message=Message(
                        messageId=str(uuid.uuid4()),
                        role=Role.agent,
                        parts=[Part(root=TextPart(text=f"研究失败: {e}"))],
                    ),
                )
            )
            return

        # ③ 推送最终研究结果作为 Artifact
        final_report = result_chunks[-1] if result_chunks else "No result generated."
        await event_queue.enqueue_event(
            TaskArtifactUpdateEvent(
                contextId=context.context_id,
                taskId=context.task_id,
                artifact=Artifact(
                    artifactId="research-report",
                    name="Research Report",
                    parts=[Part(root=TextPart(text=final_report))],
                ),
            )
        )

        # ④ 推送 completed 状态，final=True 关闭 SSE 流
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                contextId=context.context_id,
                taskId=context.task_id,
                final=True,
                status=TaskStatus(state=TaskState.completed),
                message=Message(
                    messageId=str(uuid.uuid4()),
                    role=Role.agent,
                    parts=[Part(root=TextPart(text="✅ 研究完成"))],
                ),
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                contextId=context.context_id,
                taskId=context.task_id,
                final=True,
                status=TaskState.canceled,
            )
        )


# ─────────────────────────────────────────────
# 4. 定义 AgentCard（自我描述 / Agent 名片）
# ─────────────────────────────────────────────

AGENT_CARD = AgentCard(
    name="Research Agent",
    description="深度研究指定主题，通过网络搜索和统计数据生成研究报告。任务耗时较长，支持 SSE 流式传输。",
    url="http://localhost:8001",
    version="1.0.0",
    capabilities=AgentCapabilities(streaming=True),  # 声明支持 streaming
    skills=[
        AgentSkill(
            id="research",
            name="Topic Research",
            description="Research a topic and return a detailed report",
            tags = ['research']
        )
    ],
    default_output_modes=["text"],
    default_input_modes=["text"]
)


# ─────────────────────────────────────────────
# 5. 启动 A2A Server
# ─────────────────────────────────────────────

def main():
    handler = DefaultRequestHandler(
        agent_executor=ResearchAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )
    app = A2AStarletteApplication(
        agent_card=AGENT_CARD,
        http_handler=handler,
    )
    print("🚀 Research Agent 启动在 http://localhost:8001")
    print("   AgentCard: http://localhost:8001/.well-known/agent.json")
    uvicorn.run(app.build(), host="0.0.0.0", port=8001)


if __name__ == "__main__":
    main()
