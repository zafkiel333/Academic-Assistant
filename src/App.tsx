import React, { useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { ChatArea, Message } from './components/ChatArea';

export default function App() {
  const [modelName, setModelName] = useState('gemini-pro');
  const [useWebSearch, setUseWebSearch] = useState(false);
  const [useReflection, setUseReflection] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [sessionId] = useState(() => Math.random().toString(36).substring(7));

  const handleSendMessage = async (content: string) => {
    const newUserMsg: Message = {
      id: Date.now().toString(),
      role: 'user',
      content,
    };
    
    setMessages((prev) => [...prev, newUserMsg]);
    setIsLoading(true);

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: content,
          model_name: modelName,
          use_web_search: useWebSearch,
          use_reflection: useReflection,
          session_id: sessionId,
        }),
      });

      if (!res.ok) throw new Error('API request failed');
      
      const data = await res.json();
      
      const newAssistantMsg: Message = {
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: data.reply,
        score: data.reflection_score,
      };

      setMessages((prev) => [...prev, newAssistantMsg]);
    } catch (error) {
      console.error('Error sending message:', error);
      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: 'assistant',
          content: '抱歉，请求失败，请检查网络或后端服务。',
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleUpload = async (file: File) => {
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      alert(data.message);
    } catch (error) {
      console.error('Upload failed:', error);
      alert('上传失败');
    }
  };

  const handleClearMemory = async () => {
    if (!confirm('确定要清除当前会话的记忆吗？')) return;
    try {
      await fetch(`/api/memory/${sessionId}`, { method: 'DELETE' });
      setMessages([]);
    } catch (error) {
      console.error('Clear memory failed:', error);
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
