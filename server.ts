import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import { GoogleGenAI } from "@google/genai";
import multer from "multer";
import fs from "fs";

// 初始化 Gemini AI
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const upload = multer({ dest: 'uploads/' });

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json());

  // 模拟的内存数据库，用于存储对话历史
  const memoryStore: Record<string, any[]> = {};

  // API 路由：聊天接口（模拟 Python 后端的功能）
  app.post("/api/chat", async (req, res) => {
    try {
      const { message, model_name, use_web_search, use_reflection, session_id } = req.body;
      
      if (!memoryStore[session_id]) {
        memoryStore[session_id] = [];
      }
      
      // 1. 构造系统提示词（与 Python 后端一致）
      const systemInstruction = `你是一个专业的AI学术助理。你的任务是帮助用户整理文献资料、解答学术问题。
当用户要求整理文献或分析技术时，你必须包含以下结构（发挥创造性，详尽但不啰嗦）：
1. 【文献梗概】：核心思想的简明总结。
2. 【思维导图】：使用Markdown列表或Mermaid语法展示核心概念的层级关系。
3. 【技术脉络】：梳理该技术的发展背景、前置技术和演进过程。
4. 【具体实现方法】：提取并展示文献中的核心算法、公式、实验设置或系统架构。

请始终使用中文回答，保持学术严谨性。
注意：当前运行在 Node.js 预览环境中，真正的 Python LangChain 后端代码已生成在 python_backend 文件夹中。`;

      // 2. 组装历史记录
      const history = memoryStore[session_id].map(msg => msg.text).join('\n');
      const fullPrompt = `历史记录：\n${history}\n\n用户问题：${message}`;

      // 3. 调用大模型 (模拟模型切换，这里统一用 Gemini)
      const tools = use_web_search ? [{ googleSearch: {} }] : undefined;
      
      const response = await ai.models.generateContent({
        model: "gemini-3.1-pro-preview",
        contents: fullPrompt,
        config: {
          systemInstruction,
          tools,
          toolConfig: use_web_search ? { includeServerSideToolInvocations: true } : undefined,
        }
      });

      let finalReply = response.text || "抱歉，未能生成回答。";
      let score = null;
      let originalReply = finalReply;

      // 4. 模拟自评分与优化流程
      if (use_reflection) {
        const reflectionPrompt = `请作为资深学术审稿人，对以下回答进行打分（0-100）并指出不足，然后给出优化后的完整回答。
原回答：${finalReply}

请直接输出优化后的完整Markdown回答内容，并在开头加上：
> **自评分：85/100**
> **优化建议：** 增加了更多技术细节和逻辑连贯性。
---
`;
        const reflectionResponse = await ai.models.generateContent({
          model: "gemini-3.1-pro-preview",
          contents: reflectionPrompt,
        });
        finalReply = reflectionResponse.text || finalReply;
        score = 85; // 模拟分数
      }

      // 保存到记忆
      memoryStore[session_id].push({ role: 'user', text: message });
      memoryStore[session_id].push({ role: 'assistant', text: finalReply });

      res.json({
        reply: finalReply,
        reflection_score: score,
        original_reply: originalReply
      });
    } catch (error: any) {
      console.error("Chat Error:", error);
      res.status(500).json({ error: error.message });
    }
  });

  // API 路由：上传文献
  app.post("/api/upload", upload.single('file'), (req, res) => {
    if (!req.file) {
      return res.status(400).json({ status: "error", message: "没有上传文件" });
    }
    // 模拟将文件加入 RAG 知识库
    res.json({ status: "success", message: `文件 ${req.file.originalname} 已成功加入本地知识库 (预览模式)` });
  });

  // API 路由：清除记忆
  app.delete("/api/memory/:session_id", (req, res) => {
    const { session_id } = req.params;
    memoryStore[session_id] = [];
    res.json({ status: "success", message: "记忆已清除" });
  });

  // Vite 中间件（用于开发环境）
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
