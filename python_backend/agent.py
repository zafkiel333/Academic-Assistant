import os
from typing import Dict, Any, List
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field


# 用于自评分与优化的 Pydantic 结构定义
class ReflectionOutput(BaseModel):
    score: int = Field(description="0-100的分数，评估学术严谨性、逻辑清晰度等")
    critique: str = Field(description="指出不足之处的评价")
    optimized_reply: str = Field(description="优化后的完整Markdown回答内容")


class AcademicAgent:
    def __init__(self, rag_manager):
        self.rag_manager = rag_manager
        self.memories: Dict[str, List[Any]] = {}  # 存储不同session的记忆 (Message objects)

        # 默认配置
        self.model_name = "ollama"
        self.use_web_search = False
        self.use_reflection = False

        # 延迟初始化LLM，防止启动时因缺少API Key崩溃
        self._llm = None

    def _get_llm(self, model_name: str):
        """
        【可切换部分：模型选择】
        支持云端模型和本地模型。
        """
        if model_name == "ollama":
            # 使用本地 Ollama 运行的模型 (例如 qwen2.5:7b 或 deepseek-r1)
            # 确保你已经在本地安装了 Ollama 并运行了 `ollama run qwen2.5`
            return ChatOllama(model="qwen2.5", base_url="http://localhost:11434", temperature=0.3)
        elif model_name == "lmstudio":
            # 使用 LM Studio 或 vLLM 提供的 OpenAI 兼容接口
            # 确保 LM Studio 的 Local Server 已启动
            return ChatOpenAI(
                model_name="local-model",
                base_url="http://localhost:1234/v1",
                api_key="lm-studio",  # LM Studio 不需要真实 key，但必须传一个字符串
                temperature=0.3
            )
        elif model_name.startswith("gpt"):
            return ChatOpenAI(model_name=model_name, temperature=0.3)
        elif model_name.startswith("gemini"):
            return ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.3)
        else:
            # 默认回退到 Ollama
            return ChatOllama(model="qwen2.5", base_url="http://localhost:11434", temperature=0.3)

    def update_config(self, model_name: str, use_web_search: bool, use_reflection: bool):
        """更新Agent的运行配置"""
        if model_name != self.model_name or self._llm is None:
            self.model_name = model_name
            self._llm = self._get_llm(model_name)

        self.use_web_search = use_web_search
        self.use_reflection = use_reflection

    def _get_memory(self, session_id: str) -> List[Any]:
        """
        【对话记忆功能】
        在新版 LangChain 中，推荐手动管理 Message 列表或使用 RunnableWithMessageHistory。
        这里我们手动维护一个滑动窗口的 Message 列表。
        """
        if session_id not in self.memories:
            self.memories[session_id] = []
        # 保持最近5轮对话 (10条消息)
        if len(self.memories[session_id]) > 10:
            self.memories[session_id] = self.memories[session_id][-10:]
        return self.memories[session_id]

    def clear_memory(self, session_id: str):
        if session_id in self.memories:
            self.memories[session_id] = []

    def _get_tools(self):
        """
        【核心功能：工具组装】
        包含本地RAG检索工具和可选的联网搜索工具。
        """
        tools = [
            Tool(
                name="Local_Literature_Search",
                func=self.rag_manager.search,
                description="用于在本地上传的学术文献数据库中检索相关信息。输入应该是具体的学术问题或关键词。"
            )
        ]

        # 【可切换部分：联网搜索开关】
        if self.use_web_search:
            try:
                from duckduckgo_search import DDGS

                def ddg_search(query: str) -> str:
                    try:
                        with DDGS() as ddgs:
                            results = list(ddgs.text(query, max_results=5))
                            if not results:
                                return "未找到搜索结果。"
                            return "\n".join([f"{r.get('title', '')}: {r.get('body', '')}" for r in results])
                    except Exception as e:
                        return f"搜索引擎报错: {str(e)}"

                tools.append(
                    Tool(
                        name="Web_Search",
                        func=ddg_search,
                        description="当本地文献库中没有答案，或者需要最新资讯时，使用此工具进行互联网搜索。"
                    )
                )
            except Exception as e:
                raise RuntimeError(
                    "联网搜索工具初始化失败。\n"
                    f"原生报错信息: {str(e)}\n\n"
                    "**解决办法**：请在你的本地终端（确保虚拟环境已激活）运行以下命令更新依赖：\n"
                    "`pip install -U duckduckgo-search>=6.2.0`\n\n"
                    "更新完成后，请重启你的后端服务（uvicorn）。"
                )
        return tools

    def chat(self, message: str, session_id: str) -> Dict[str, Any]:
        """
        【核心逻辑：处理对话并生成学术整理内容】
        """
        if self._llm is None:
            self._llm = self._get_llm(self.model_name)

        chat_history = self._get_memory(session_id)
        tools = self._get_tools()

        # 【重要代码段：学术助理系统提示词】
        system_prompt = """你是一个专业的AI学术助理。你的任务是帮助用户整理文献资料、解答学术问题。
        当用户要求整理文献或分析技术时，你必须包含以下结构（发挥创造性，详尽但不啰嗦）：
        1. 【文献梗概】：核心思想的简明总结。
        2. 【思维导图】：使用Markdown列表或Mermaid语法展示核心概念的层级关系。
        3. 【技术脉络】：梳理该技术的发展背景、前置技术和演进过程。
        4. 【具体实现方法】：提取并展示文献中的核心算法、公式、实验设置或系统架构。

        请始终使用中文回答，保持学术严谨性。"""

        # 使用 LangGraph 的 create_react_agent 替代已弃用的 AgentExecutor
        agent_executor = create_react_agent(
            self._llm,
            tools
        )

        # 组装输入消息：弃用 state_modifier/messages_modifier，直接在消息列表最前面插入 SystemMessage，保证版本兼容性
        input_messages = [SystemMessage(content=system_prompt)] + chat_history + [HumanMessage(content=message)]

        # 调用 Agent (使用 invoke 替代 run)
        response = agent_executor.invoke({"messages": input_messages})

        # 获取最新生成的回复
        final_messages = response["messages"]
        initial_reply = final_messages[-1].content

        # 更新记忆 (保留最近10条)
        self.memories[session_id] = final_messages[-10:]

        result = {
            "original_reply": initial_reply,
            "final_reply": initial_reply,
            "score": None
        }

        # 2. 【可切换部分：自评分与优化流程】
        if self.use_reflection:
            reflection_result = self._reflect_and_optimize(message, initial_reply)
            result["final_reply"] = reflection_result.get("optimized_reply", initial_reply)
            result["score"] = reflection_result.get("score")

            # 如果开启了反思，将最终优化后的回复更新到记忆中
            if self.memories[session_id] and isinstance(self.memories[session_id][-1], AIMessage):
                self.memories[session_id][-1] = AIMessage(content=result["final_reply"])

        return result

    def _reflect_and_optimize(self, question: str, draft_reply: str) -> Dict[str, Any]:
        """
        【核心功能：自评分与优化】
        使用LLM对初稿进行打分和改进。新版使用 JsonOutputParser 保证输出格式。
        """
        if self._llm is None:
            self._llm = self._get_llm(self.model_name)

        parser = JsonOutputParser(pydantic_object=ReflectionOutput)

        reflection_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个严苛的学术审稿人。请对AI助手的回答进行审查。\n{format_instructions}"),
            ("human",
             "用户问题: {question}\n\nAI初稿: {draft}\n\n请执行以下两步：\n1. 打分：给出一个0-100的分数，评估其学术严谨性、逻辑清晰度、是否包含了思维导图/梗概/技术脉络/实现方法。\n2. 优化：指出不足之处，并直接输出一份**优化后的完整最终回答**。")
        ])

        # 使用 LCEL (LangChain Expression Language) 组装 Chain
        chain = reflection_prompt | self._llm | parser

        try:
            parsed = chain.invoke({
                "question": question,
                "draft": draft_reply,
                "format_instructions": parser.get_format_instructions()
            })
            return parsed
        except Exception as e:
            print(f"Reflection parsing failed: {e}")
            return {"score": 0, "critique": "解析失败", "optimized_reply": draft_reply}
