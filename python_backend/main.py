import os
from dotenv import load_dotenv

# 尝试从 .env 文件加载环境变量
load_dotenv()

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

import os
from dotenv import load_dotenv

from agent import AcademicAgent
from rag import RAGManager

app = FastAPI(title="AI Academic Assistant API")

# 挂载静态文件目录供图文生成访问
os.makedirs("./public_images", exist_ok=True)
app.mount("/api/public_images", StaticFiles(directory="public_images"), name="public_images")

# 允许跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化RAG管理器和Agent
rag_manager = RAGManager(persist_directory="./chroma_db")
academic_agent = AcademicAgent(rag_manager=rag_manager)

@app.get("/")
async def root():
    """健康检查接口，用于在浏览器中测试后端是否正常启动"""
    return {"status": "success", "message": "AI Academic Assistant Backend is running!"}

class ChatRequest(BaseModel):
    message: str
    model_name: str = "gemini-pro"
    use_web_search: bool = False
    use_reflection: bool = False
    session_id: str = "default"

class ChatResponse(BaseModel):
    reply: str
    reflection_score: Optional[int] = None
    original_reply: Optional[str] = None

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    【核心接口】处理聊天请求，包含模型切换、联网搜索开关、自评分开关
    """
    try:
        # 1. 更新Agent配置
        academic_agent.update_config(
            model_name=request.model_name,
            use_web_search=request.use_web_search,
            use_reflection=request.use_reflection,
            session_id=request.session_id
        )
        
        # 2. 获取回答
        result = academic_agent.chat(
            message=request.message,
            session_id=request.session_id
        )
        
        return ChatResponse(
            reply=result.get("final_reply", ""),
            reflection_score=result.get("score"),
            original_reply=result.get("original_reply")
        )
    except Exception as e:
        import traceback
        error_detail = f"{str(e)}\n\nTraceback:\n{traceback.format_exc()}"
        raise HTTPException(status_code=500, detail=error_detail)

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    【核心接口】上传文献并向量化存入本地数据库
    """
    try:
        # 保存文件到本地临时目录
        os.makedirs("./docs", exist_ok=True)
        file_path = f"./docs/{file.filename}"
        with open(file_path, "wb") as f:
            f.write(await file.read())
            
        # 将文件加入RAG知识库
        rag_manager.add_document(file_path)
        
        return {"status": "success", "message": f"文件 {file.filename} 已成功加入知识库"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/files")
async def get_files():
    """获取所有已上传的文件列表"""
    try:
        files = rag_manager.list_documents()
        return {"status": "success", "files": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/files/{filename}")
async def delete_file(filename: str):
    """删除指定的文献"""
    try:
        rag_manager.delete_document(filename)
        return {"status": "success", "message": f"文件 {filename} 及其索引已成功删除"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sessions")
async def get_sessions():
    """获取所有会话列表"""
    try:
        sessions = academic_agent.list_sessions()
        return {"status": "success", "sessions": sessions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sessions/{session_id}")
async def get_session_history(session_id: str):
    """获取指定会话的历史记录"""
    try:
        data = academic_agent.get_session_data_json(session_id)
        return {"status": "success", "messages": data["messages"], "config": data["config"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/memory/{session_id}")
async def clear_memory(session_id: str):
    """清除指定会话的记忆"""
    academic_agent.clear_memory(session_id)
    return {"status": "success", "message": "记忆已清除"}

@app.delete("/api/sessions")
async def clear_all_memories():
    """清除所有会话记忆"""
    try:
        academic_agent.clear_all_memories()
        return {"status": "success", "message": "所有记忆已清除"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
