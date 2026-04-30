import React, { useState, useRef, useEffect } from "react";
import { Sidebar } from "./components/Sidebar";
import { ChatArea, Message } from "./components/ChatArea";
import { FileModal } from "./components/FileModal";

export default function App() {
  const [modelName, setModelName] = useState("ollama");
  const [useWebSearch, setUseWebSearch] = useState(false);
  const [useReflection, setUseReflection] = useState(false);
  const [showThought, setShowThought] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [sessionId, setSessionId] = useState(() =>
    Math.random().toString(36).substring(7),
  );
  const [sessions, setSessions] = useState<string[]>([]);
  const [isFileModalOpen, setIsFileModalOpen] = useState(false);
  const abortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    fetchSessions();
  }, []);

  const fetchSessions = async () => {
    try {
      const res = await fetch("http://127.0.0.1:8000/api/sessions");
      const data = await res.json();
      if (data.status === "success") {
        setSessions(data.sessions);
      }
    } catch (e) {
      console.error("Failed to fetch sessions", e);
    }
  };

  const handleSelectSession = async (id: string) => {
    try {
      setSessionId(id);
      setIsLoading(true);
      const res = await fetch(`http://127.0.0.1:8000/api/sessions/${id}`);
      const data = await res.json();
      if (data.status === "success" && data.messages) {
        const loadedMsgs = data.messages.map((m: any, idx: number) => ({
          id: `${id}-${idx}`,
          role: m.type === "human" ? "user" : "assistant",
          content: m.content,
        }));
        setMessages(loadedMsgs);
        
        if (data.config) {
          setModelName(data.config.model_name || "ollama");
          setUseWebSearch(data.config.use_web_search || false);
          setUseReflection(data.config.use_reflection || false);
        }
      } else {
        setMessages([]);
      }
    } catch (e) {
      console.error("Failed to load session", e);
      setMessages([]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleNewSession = () => {
    setSessionId(Math.random().toString(36).substring(7));
    setMessages([]);
  };

  const handleSendMessage = async (content: string) => {
    const newUserMsg: Message = {
      id: Date.now().toString(),
      role: "user",
      content,
    };

    setMessages((prev) => [...prev, newUserMsg]);
    setIsLoading(true);

    const abortController = new AbortController();
    abortControllerRef.current = abortController;

    try {
      const res = await fetch("http://127.0.0.1:8000/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: content,
          model_name: modelName,
          use_web_search: useWebSearch,
          use_reflection: useReflection,
          session_id: sessionId,
        }),
        signal: abortController.signal,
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
      fetchSessions(); // Refresh session list
    } catch (error: any) {
      if (error.name === "AbortError") {
        setMessages((prev) => [
          ...prev,
          {
            id: (Date.now() + 1).toString(),
            role: "assistant",
            content: "⚠️ 对话已中止。",
          },
        ]);
      } else {
        console.error("Error sending message:", error);
        setMessages((prev) => [
          ...prev,
          {
            id: (Date.now() + 1).toString(),
            role: "assistant",
            content: `抱歉，请求失败，请检查网络或后端服务。\n\n**错误详情**：${error.message}`,
          },
        ]);
      }
    } finally {
      setIsLoading(false);
      abortControllerRef.current = null;
    }
  };

  const handleCancelGenerate = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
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

  const handleClearAllMemories = async () => {
    if (!confirm("确定要删除所有对话记忆吗？此操作不可恢复。")) return;
    try {
      await fetch(`http://127.0.0.1:8000/api/sessions`, {
        method: "DELETE",
      });
      setMessages([]);
      fetchSessions();
      handleNewSession();
    } catch (error) {
      console.error("Clear all memories failed:", error);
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
        showThought={showThought}
        setShowThought={setShowThought}
        onClearAllMemories={handleClearAllMemories}
        onUpload={handleUpload}
        onOpenFiles={() => setIsFileModalOpen(true)}
        sessions={sessions}
        currentSessionId={sessionId}
        onSelectSession={handleSelectSession}
        onNewSession={handleNewSession}
      />
      <ChatArea
        messages={messages}
        isLoading={isLoading}
        showThought={showThought}
        onSendMessage={handleSendMessage}
        onCancel={handleCancelGenerate}
      />
      {isFileModalOpen && (
        <FileModal onClose={() => setIsFileModalOpen(false)} />
      )}
    </div>
  );
}
