# AI 学术助理 (AI Academic Assistant)

这是一个基于 LangChain 和大语言模型实现的 AI 学术助理项目。本项目包含完整的前后端代码。

## 核心功能

1. **本地文献 RAG**：将指定文件夹中的文件（PDF/TXT/DOCX）作为数据库，将其中的文献作为 RAG 的本地素材。
2. **联网搜索**：可开关的联网搜索功能（使用 DuckDuckGo）。
3. **文献整理**：能够整理文献资料，生成思维导图、梗概、梳理技术脉络及具体实现方法。
4. **自评分与优化**：整理资料时有自评分与优化最终生成结果的流程（可开关）。
5. **模型切换**：支持随时切换 Base 模型（主要以中文大模型为主，如 Gemini, GPT-4o, DeepSeek 等）。
6. **对话记忆**：具有对话记忆功能，保存一定的对话历史记录。
7. **全中文界面与注释**：前端展示全中文，重要代码段均有中文注释。

## 项目结构

- \`python_backend/\`: 真正的 Python 后端代码（基于 FastAPI + LangChain）。
  - \`main.py\`: FastAPI 接口入口。
  - \`agent.py\`: LangChain Agent 核心逻辑（包含模型切换、自评分优化、工具调用）。
  - \`rag.py\`: 本地文献检索逻辑（基于 ChromaDB）。
  - \`requirements.txt\`: Python 依赖。
- \`src/\`: React 前端代码（基于 Vite + Tailwind CSS）。
- \`server.ts\`: Node.js 预览服务器（用于在当前环境中提供前端界面和模拟接口）。

## 如何运行 Python 后端

当前预览环境运行的是 Node.js 模拟后端。要运行完整的 Python LangChain 后端，请按照以下步骤操作：

1. 导出本项目到本地环境。
2. 进入 \`python_backend\` 目录：
   \`\`\`bash
   cd python_backend
   \`\`\`
3. 安装依赖：
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`
4. 设置环境变量（例如 OpenAI 或 Google Gemini 的 API Key）：
   \`\`\`bash
   export OPENAI_API_KEY="your_api_key"
   export GOOGLE_API_KEY="your_api_key"
   \`\`\`
5. 启动 FastAPI 服务：
   \`\`\`bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   \`\`\`
6. 修改前端 \`src/App.tsx\` 中的接口请求地址，指向 \`http://localhost:8000/api/...\`。
