import React, { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Send, Loader2, User, Bot, BrainCircuit, Square } from "lucide-react";

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  score?: number;
}

interface ChatAreaProps {
  messages: Message[];
  isLoading: boolean;
  showThought: boolean;
  onSendMessage: (msg: string) => void;
  onCancel?: () => void;
}

const splitThought = (content: string) => {
  const thinkMatch = content.match(/<think>([\s\S]*?)<\/think>/);
  if (thinkMatch) {
    return {
      thought: thinkMatch[1].trim(),
      answer: content.replace(/<think>[\s\S]*?<\/think>/, "").trim(),
    };
  }
  return { thought: null, answer: content };
};

export function ChatArea({
  messages,
  isLoading,
  showThought,
  onSendMessage,
  onCancel,
}: ChatAreaProps) {
  const [input, setInput] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;
    onSendMessage(input.trim());
    setInput("");
  };

  return (
    <div className="flex-1 min-w-0 flex flex-col bg-white h-full">
      {/* 消息列表 */}
      <div className="flex-1 overflow-y-auto p-4 space-y-6">
        {messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-slate-400">
            <Bot className="w-16 h-16 mb-4 opacity-50" />
            <p className="text-lg font-medium">你好，我是你的学术助理</p>
            <p className="text-sm mt-2">
              我可以帮你整理文献、提取梗概、梳理技术脉络。
            </p>
          </div>
        ) : (
          messages.map((msg) => {
            const { thought, answer } = splitThought(msg.content);
            return (
              <div
                key={msg.id}
                className={`flex gap-4 ${
                  msg.role === "user" ? "justify-end" : "justify-start"
                }`}
              >
                {msg.role === "assistant" && (
                  <div className="w-8 h-8 rounded-full bg-indigo-100 flex items-center justify-center shrink-0">
                    <Bot className="w-5 h-5 text-indigo-600" />
                  </div>
                )}

                <div
                  className={`max-w-[80%] rounded-2xl px-5 py-4 ${
                    msg.role === "user"
                      ? "bg-indigo-600 text-white rounded-tr-none"
                      : "bg-slate-50 border border-slate-100 text-slate-800 rounded-tl-none"
                  }`}
                >
                  {msg.role === "assistant" ? (
                    <div className="flex flex-col gap-3">
                      {showThought && thought && (
                        <div className="bg-slate-100/50 p-4 rounded-lg text-sm text-slate-600 border border-slate-200">
                          <div className="flex items-center gap-2 mb-2 text-slate-500 font-semibold border-b border-slate-200 pb-2">
                            <BrainCircuit className="w-4 h-4" />
                            思维链 (思考过程)
                          </div>
                          <div className="whitespace-pre-wrap leading-relaxed font-mono text-[13px]">
                            {thought}
                          </div>
                        </div>
                      )}

                      {thought && !showThought && answer.length === 0 && (
                        <div className="flex items-center gap-2 text-sm text-slate-400 italic">
                          <BrainCircuit className="w-4 h-4" />
                          已隐藏思考过程
                        </div>
                      )}

                      {answer.length > 0 && (
                        <div className="prose prose-sm prose-slate max-w-none">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {answer}
                          </ReactMarkdown>
                        </div>
                      )}
                    </div>
                  ) : (
                    <p className="whitespace-pre-wrap">{msg.content}</p>
                  )}
                </div>

                {msg.role === "user" && (
                  <div className="w-8 h-8 rounded-full bg-slate-200 flex items-center justify-center shrink-0">
                    <User className="w-5 h-5 text-slate-600" />
                  </div>
                )}
              </div>
            );
          })
        )}

        {isLoading && (
          <div className="flex gap-4 justify-start">
            <div className="w-8 h-8 rounded-full bg-indigo-100 flex items-center justify-center shrink-0">
              <Bot className="w-5 h-5 text-indigo-600" />
            </div>
            <div className="bg-slate-50 border border-slate-100 rounded-2xl rounded-tl-none px-5 py-4 flex items-center gap-2">
              <Loader2 className="w-4 h-4 text-indigo-600 animate-spin" />
              <span className="text-sm text-slate-500">
                正在思考与整理文献...
              </span>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* 输入区域 */}
      <div className="p-4 border-t border-slate-200 bg-white">
        <form
          onSubmit={handleSubmit}
          className="max-w-4xl mx-auto relative flex items-center"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="输入学术问题或文献要求（例如：帮我梳理Transformer的技术脉络）..."
            className="w-full bg-slate-50 border border-slate-300 rounded-full pl-6 pr-14 py-3 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition-shadow"
            disabled={isLoading}
          />
          {isLoading ? (
            <button
              type="button"
              onClick={onCancel}
              title="中止生成"
              className="absolute right-2 p-2 bg-rose-500 text-white rounded-full hover:bg-rose-600 transition-colors"
            >
              <Square className="w-4 h-4 fill-current" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="absolute right-2 p-2 bg-indigo-600 text-white rounded-full hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
            >
              <Send className="w-4 h-4" />
            </button>
          )}
        </form>
        <div className="text-center mt-2 text-xs text-slate-400">
          AI 生成的内容可能存在误差，请结合原文核实。
        </div>
      </div>
    </div>
  );
}
