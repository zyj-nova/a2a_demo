"""
summary_agent.py
----------------
总结 Agent（子 Agent 2）
- 端口: 8002
- 职责: 接收研究报告，提炼出结构化摘要和行动建议
- 传输: 普通同步请求/响应（任务快，无需 streaming）
- 技术栈: LangChain LLMChain + A2A SDK

启动: python summary_agent.py
"""

import uuid
import uvicorn
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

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


# ─────────────────────────────────────────────
# 1. 构建 LangChain 总结链
# ─────────────────────────────────────────────

load_dotenv()

llm = ChatOpenAI(temperature=0, model='deepseek-reasoner', base_url=os.getenv('OPENAI_BASE_URL'), api_key=os.getenv('OPENAI_API_KEY'))

summary_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert summarizer and business analyst. "
        "Given a research report, extract key insights and provide actionable recommendations. "
        "Format your response in clear sections: "
        "1. Executive Summary (2-3 sentences) "
        "2. Key Findings (bullet points) "
        "3. Actionable Recommendations (bullet points)"
    ),
    ("human", "{research_report}"),
])

summary_chain = summary_prompt | llm


# ─────────────────────────────────────────────
# 2. 实现 A2A AgentExecutor
# ─────────────────────────────────────────────

class SummaryAgentExecutor(AgentExecutor):
    """将 LangChain Chain 包装成 A2A 兼容的 Executor。"""

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        # 提取传入的研究报告文本
        report_text = ""
        for part in context.message.parts:
            if isinstance(part.root, TextPart):
                report_text += part.root.text

        # 调用 LangChain 链生成摘要（快速，直接 await）
        try:
            response = await summary_chain.ainvoke({"research_report": report_text})
            summary_text = response.content
        except Exception as e:
            await event_queue.enqueue_event(
                TaskStatusUpdateEvent(
                    contextId=context.context_id,
                    taskId=context.task_id,
                    final=True,
                    status=TaskStatus(state=TaskState.failed),
                    message=Message(
                        messageId=str(uuid.uuid4()),
                        role=Role.agent,
                        parts=[Part(root=TextPart(text=f"总结失败: {e}"))],
                    ),
                )
            )
            return

        # 推送总结结果作为 Artifact
        await event_queue.enqueue_event(
            TaskArtifactUpdateEvent(
                contextId=context.context_id,
                taskId=context.task_id,
                artifact=Artifact(
                    artifactId="summary-report",
                    name="Executive Summary",
                    parts=[Part(root=TextPart(text=summary_text))],
                ),
            )
        )

        # 推送完成状态
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                contextId=context.context_id,
                taskId=context.task_id,
                final=True,
                status=TaskStatus(state=TaskState.completed),
                message=Message(
                    messageId=str(uuid.uuid4()),
                    role=Role.agent,
                    parts=[Part(root=TextPart(text="✅ 总结完成"))],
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
# 3. 定义 AgentCard
# ─────────────────────────────────────────────

AGENT_CARD = AgentCard(
    name="Summary Agent",
    description="接收研究报告，提炼执行摘要和可操作建议。响应速度快。",
    url="http://localhost:8002",
    version="1.0.0",
    capabilities=AgentCapabilities(streaming=False),  # 无需 streaming
    skills=[
        AgentSkill(
            id="summarize",
            name="Report Summarization",
            description="Summarize a research report into key insights and recommendations",
            tags=["summarization"]
        )
    ],
    default_output_modes=["text"],
    default_input_modes=["text"]
)


# ─────────────────────────────────────────────
# 4. 启动 A2A Server
# ─────────────────────────────────────────────

def main():
    handler = DefaultRequestHandler(
        agent_executor=SummaryAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )
    app = A2AStarletteApplication(
        agent_card=AGENT_CARD,
        http_handler=handler,
    )
    print("🚀 Summary Agent 启动在 http://localhost:8002")
    print("   AgentCard: http://localhost:8002/.well-known/agent.json")
    import uvicorn
    uvicorn.run(app.build(), host="0.0.0.0", port=8002)


if __name__ == "__main__":
    main()
