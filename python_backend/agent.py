import os
import json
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
        self.memories: Dict[str, List[Any]] = {} # 临时缓存会话内容
        self.session_configs: Dict[str, Dict] = {} # 缓存每个会话的配置
        self.sessions_dir = "./sessions"
        
        # 确保会话存储目录存在
        if not os.path.exists(self.sessions_dir):
            os.makedirs(self.sessions_dir)
            
        # 默认配置
        self.model_name = "ollama"
        self.use_web_search = False
        self.use_reflection = False
        
        # 延迟初始化LLM，防止启动时因缺少API Key崩溃
        self._llm = None
        
    def _get_llm(self, model_name: str, temperature: float = 0.7):
        """
        【可切换部分：模型选择】
        支持云端模型和本地模型。
        通过修改 temperature (默认0.7) 可以调节 AI 回复的同质化程度。
        越高越具多样性，越低越稳定。
        """
        if model_name == "ollama":
            # 使用本地 Ollama 运行的模型 (例如 qwen2.5:7b 或 deepseek-r1)
            # 确保你已经在本地安装了 Ollama 并运行了 `ollama run qwen2.5`
            return ChatOllama(model="qwen2.5", base_url="http://localhost:11434", temperature=temperature)
        elif model_name == "lmstudio":
            # 使用 LM Studio 或 vLLM 提供的 OpenAI 兼容接口
            # 确保 LM Studio 的 Local Server 已启动
            return ChatOpenAI(
                model_name="local-model", 
                base_url="http://localhost:1234/v1", 
                api_key="lm-studio", # LM Studio 不需要真实 key，但必须传一个字符串
                temperature=temperature
            )
        elif model_name.startswith("gpt"):
            return ChatOpenAI(model_name=model_name, temperature=temperature)
        elif model_name.startswith("gemini"):
            return ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=temperature)
        else:
            # 默认回退到 Ollama
            return ChatOllama(model="qwen2.5", base_url="http://localhost:11434", temperature=temperature)

    def update_config(self, model_name: str, use_web_search: bool, use_reflection: bool, session_id: str = None):
        """更新Agent的运行配置"""
        if model_name != self.model_name or self._llm is None:
            self.model_name = model_name
            self._llm = self._get_llm(model_name)
            
        self.use_web_search = use_web_search
        self.use_reflection = use_reflection
        
        if session_id:
            self.session_configs[session_id] = {
                "model_name": model_name,
                "use_web_search": use_web_search,
                "use_reflection": use_reflection
            }
            # 如果内存里存在，则触发一次保存使其落盘
            if session_id in self.memories:
                self._save_memory(session_id)

    def _message_to_dict(self, message):
        """将消息对象转换为可序列化的字典"""
        if isinstance(message, HumanMessage):
            return {"type": "human", "content": message.content}
        elif isinstance(message, AIMessage):
            return {"type": "ai", "content": message.content}
        else:
            return {"type": "unknown", "content": str(message.content)}

    def _dict_to_message(self, data):
        """从字典反序列化为消息对象"""
        if data["type"] == "human":
            return HumanMessage(content=data["content"])
        elif data["type"] == "ai":
            return AIMessage(content=data["content"])
        else:
            return AIMessage(content=str(data["content"]))

    def _load_memory(self, session_id: str):
        """从本地文件加载记忆"""
        file_path = os.path.join(self.sessions_dir, f"{session_id}.json")
        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.memories[session_id] = [self._dict_to_message(m) for m in data]
                        self.session_configs[session_id] = {
                            "model_name": self.model_name,
                            "use_web_search": self.use_web_search,
                            "use_reflection": self.use_reflection
                        }
                    elif isinstance(data, dict):
                        self.memories[session_id] = [self._dict_to_message(m) for m in data.get("messages", [])]
                        self.session_configs[session_id] = data.get("config", {
                            "model_name": self.model_name,
                            "use_web_search": self.use_web_search,
                            "use_reflection": self.use_reflection
                        })
            except Exception as e:
                print(f"Error loading session {session_id}: {e}")
                self.memories[session_id] = []
                self.session_configs[session_id] = {
                    "model_name": self.model_name,
                    "use_web_search": self.use_web_search,
                    "use_reflection": self.use_reflection
                }
        else:
            self.memories[session_id] = []
            self.session_configs[session_id] = {
                "model_name": self.model_name,
                "use_web_search": self.use_web_search,
                "use_reflection": self.use_reflection
            }

    def _save_memory(self, session_id: str):
        """保存记忆到本地文件"""
        if session_id in self.memories:
            messages_data = [self._message_to_dict(m) for m in self.memories[session_id]]
            config_data = self.session_configs.get(session_id, {
                "model_name": self.model_name,
                "use_web_search": self.use_web_search,
                "use_reflection": self.use_reflection
            })
            data = {
                "messages": messages_data,
                "config": config_data
            }
            file_path = os.path.join(self.sessions_dir, f"{session_id}.json")
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"Error saving session {session_id}: {e}")

    def _get_memory(self, session_id: str) -> List[Any]:
        """
        【对话记忆功能】
        在新版 LangChain 中，推荐手动管理 Message 列表或使用 RunnableWithMessageHistory。
        这里我们手动维护一个滑动窗口的 Message 列表。
        """
        if session_id not in self.memories:
            self._load_memory(session_id)
            
        # 保持最近5轮对话 (10条消息)
        if len(self.memories[session_id]) > 10:
            self.memories[session_id] = self.memories[session_id][-10:]
            self._save_memory(session_id)
            
        return self.memories[session_id]

    def list_sessions(self) -> List[str]:
        """获取所有保存的会话ID"""
        if not os.path.exists(self.sessions_dir):
            return []
        sessions = []
        for f in os.listdir(self.sessions_dir):
            if f.endswith(".json"):
                sessions.append(f[:-5])
        # 根据文件的修改时间排序，最新修改的靠前
        sessions.sort(key=lambda s: os.path.getmtime(os.path.join(self.sessions_dir, f"{s}.json")), reverse=True)
        return sessions

    def get_session_data_json(self, session_id: str) -> Dict[str, Any]:
        """获取序列化后的会话数据及相关配置"""
        self._get_memory(session_id) # 确保加载
        msgs = []
        if session_id in self.memories:
            msgs = [self._message_to_dict(m) for m in self.memories[session_id]]
        config = self.session_configs.get(session_id, {
            "model_name": self.model_name,
            "use_web_search": self.use_web_search,
            "use_reflection": self.use_reflection
        })
        return {"messages": msgs, "config": config}

    def clear_memory(self, session_id: str):
        if session_id in self.memories:
            self.memories[session_id] = []
        file_path = os.path.join(self.sessions_dir, f"{session_id}.json")
        if os.path.exists(file_path):
            os.remove(file_path)

    def clear_all_memories(self):
        """清除所有会话记录"""
        self.memories.clear()
        if os.path.exists(self.sessions_dir):
            for filename in os.listdir(self.sessions_dir):
                if filename.endswith(".json"):
                    file_path = os.path.join(self.sessions_dir, filename)
                    os.remove(file_path)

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
                try:
                    from duckduckgo_search import DDGS
                except ImportError:
                    from ddgs import DDGS
                
                def ddg_search(query: str) -> str:
                    try:
                        with DDGS() as ddgs_client:
                            results = list(ddgs_client.text(query, max_results=5))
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
                    "**解决办法**：请在你的本地终端（确保虚拟环境已激活）运行以下命令更新或重新安装依赖：\n"
                    "`pip install -U duckduckgo-search>=6.4.2`\n"
                    "（注：如果出现 warning 提示换名，请忽略或直接尝试重新安装最新版）\n\n"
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
        
        # 【重要代码段：学术助理系统提示词与意图识别】
        system_prompt = """你是一个专业的AI智能助理，具备自动识别用户意图并切换回复模式的能力。

        模式一：当用户的提问涉及【学术研究、文献库检索、复杂技术分析或深度知识归纳】时，请扮演专业的严谨学术助理，并在回答中必须采用以下结构（请极尽可能地扩充字数并详细讲解，总字数建议不少于1000字，绝不能敷衍）：
        1. 【核心梗概】：生动、详尽地总结核心思想或背景。
        2. 【思维导图】：你需要用纯文本（**务必使用** ````mermaid ```` 代码块包裹语法）详尽列出知识的思维树/大纲。**并且，在这段代码块下方，请提供一句用于生成该导图配图的英文 Prompt (以 "Image Prompt:" 开头)**。这段文本后续将被后端统一提取用来生成视觉概念图。
        3. 【技术脉络 / 原理解析】：详细梳理发展背景、前置知识、细节推导过程和深入探索。
        4. 【具体实现 / 关键结论】：提取核心的方法论、代码片段或启示，展开丰富论述。

        模式二：当用户提出【一般性日常问题、简单编程问答、问候、或者要求特定格式（如“帮我写一封邮件”、“给我讲个笑话”）】等非学术性文献整理任务时，**务必采用正常对话模式，直接作答，绝不套用上述四个结构**。

        请始终使用中文回答。确保每次学术回答的内容充分、详实丰富。"""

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
        
        # --- 后端提取思维导图文本并生成本地图片的逻辑 ---
        import re
        import requests
        import uuid
        import base64
        import os

        # 用正则匹配出 <mindmap> 或 mermaid 块
        mind_map_match = re.search(r"<mindmap>(.*?)</mindmap>", initial_reply, re.DOTALL | re.IGNORECASE)
        if not mind_map_match:
             mind_map_match = re.search(r"```mermaid\n(.*?)```(?:.*?Image Prompt:\s*(.*?(?=\n|$)))?", initial_reply, re.DOTALL | re.IGNORECASE)
        if not mind_map_match:
             mind_map_match = re.search(r"【思维导图】[：:*\s]*\n(.*?)(?=\n\s*\d+\.?\s*【|\n\s*###|$)", initial_reply, re.DOTALL)
             
        if mind_map_match:
            mind_map_text = mind_map_match.group(1).strip()
            # 提取大模型提供的英文 Prompt（如果在正则的分组2中）
            dynamic_prompt = ""
            if len(mind_map_match.groups()) >= 2 and mind_map_match.group(2):
                dynamic_prompt = mind_map_match.group(2).strip()
                # 从回复中移除 "Image Prompt: xxx" 文字，保持界面整洁
                initial_reply = re.sub(r"Image Prompt:\s*.*?(?=\n|$)", "", initial_reply, flags=re.IGNORECASE).strip()
            
            # 如果提取到了有效的文本，调用 SD 接口
            if len(mind_map_text) > 10:
                try:
                    url = "http://127.0.0.1:7860/sdapi/v1/txt2img"
                    # 这里后端自行生成一句概括性的 Prompt，如果有大模型提供的动态Prompt则拼接上
                    prompt_en = "A highly detailed conceptual diagram, mind map, flowchart, infographic, vector art, flat design, clean layout, white background. "
                    if dynamic_prompt:
                        prompt_en = dynamic_prompt + ", " + prompt_en
                        
                    payload = {
                        "prompt": prompt_en,
                        "negative_prompt": "ugly, blurry, low res, text, typography, watermark, text heavy, messy",
                        "steps": 20,
                        "width": 768,
                        "height": 512,
                        "cfg_scale": 7
                    }
                    sd_res = requests.post(url, json=payload, timeout=60)
                    if sd_res.status_code == 200:
                        image_base64 = sd_res.json()['images'][0]
                        # 重点：将 base64 解码并安全保存为 png 文件，避免 base64 数据直接渲染导致图片破裂不显示。
                        filename = f"{uuid.uuid4().hex}.png"
                        file_path = os.path.join(".", "public_images", filename)
                        os.makedirs("./public_images", exist_ok=True)
                        with open(file_path, "wb") as fh:
                            fh.write(base64.b64decode(image_base64))
                            
                        image_url = f"http://127.0.0.1:8000/api/public_images/{filename}"
                        img_md = f"\n\n**基于上述思维导图内容，系统自动为您生成了一张视觉概念图：**\n\n![思维导图]({image_url})\n\n"
                        initial_reply = initial_reply.replace(mind_map_match.group(), mind_map_match.group() + img_md, 1)
                    else:
                        print(f"SD Image Generation Failed: Status code {sd_res.status_code}")
                except Exception as e:
                    print(f"SD Image Generation Failed: {e}")
        # -----------------------------------------------
        
        # 更新记忆 (保留最近10条)
        # 注意: 缓存的上下文仍然是不包含巨型 Base64 图片的原回复，保护 Token 余量。
        # 这里需要克隆一个 AIMessage，确保放入缓存的是原回答...
        # 实际上我们修改了 initial_reply 给用户看，但塞入记忆的可以是原始内容。
        
        # 组装返回给前端修改过的 reply，同时记忆保留原始 clean 的 content
        self.memories[session_id] = final_messages[-10:]
        self._save_memory(session_id)
        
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
                self._save_memory(session_id)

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
            ("human", "用户问题: {question}\n\nAI初稿: {draft}\n\n请执行以下两步：\n1. 打分：给出一个0-100的分数，评估其学术严谨性、逻辑清晰度、是否包含了思维导图/梗概/技术脉络/实现方法。\n2. 优化：指出不足之处，并直接输出一份**优化后的完整最终回答**。")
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
