import React, { useState } from "react";
import { Sidebar } from "./components/Sidebar";
import { ChatArea, Message } from "./components/ChatArea";

export default function App() {
  const [modelName, setModelName] = useState("ollama");
  const [useWebSearch, setUseWebSearch] = useState(false);
  const [useReflection, setUseReflection] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [sessionId] = useState(() => Math.random().toString(36).substring(7));

  const handleSendMessage = async (content: string) => {
    const newUserMsg: Message = {
      id: Date.now().toString(),
      role: "user",
      content,
    };

    setMessages((prev) => [...prev, newUserMsg]);
    setIsLoading(true);

    try {
      const res = await fetch("http://localhost:8000/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: content,
          model_name: modelName,
          use_web_search: useWebSearch,
          use_reflection: useReflection,
          session_id: sessionId,
        }),
      });

      if (!res.ok) {
        let errMessage = "API request failed";
        try {
          const errData = await res.json();
          errMessage = errData.detail || errData.error || errMessage;
        } catch (e) {}
        throw new Error(errMessage);
      }

      const data = await res.json();

      const newAssistantMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: "assistant",
        content: data.reply,
        score: data.reflection_score,
      };

      setMessages((prev) => [...prev, newAssistantMsg]);
    } catch (error: any) {
      console.error("Error sending message:", error);
      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: "assistant",
          content: `抱歉，请求失败，请检查网络或后端服务。\n\n**错误详情**：${error.message}`,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleUpload = async (file: File) => {
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("http://127.0.0.1:8000/api/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      alert(data.message);
    } catch (error) {
      console.error("Upload failed:", error);
      alert("上传失败");
    }
  };

  const handleClearMemory = async () => {
    if (!confirm("确定要清除当前会话的记忆吗？")) return;
    try {
      await fetch(`http://127.0.0.1:8000/api/memory/${sessionId}`, {
        method: "DELETE",
      });
      setMessages([]);
    } catch (error) {
      console.error("Clear memory failed:", error);
    }
  };

  return (
    <div className="flex h-screen w-full bg-white overflow-hidden font-sans">
      <Sidebar
        modelName={modelName}
        setModelName={setModelName}
        useWebSearch={useWebSearch}
        setUseWebSearch={setUseWebSearch}
        useReflection={useReflection}
        setUseReflection={setUseReflection}
        onClearMemory={handleClearMemory}
        onUpload={handleUpload}
      />
      <ChatArea
        messages={messages}
        isLoading={isLoading}
        onSendMessage={handleSendMessage}
      />
    </div>
  );
}
