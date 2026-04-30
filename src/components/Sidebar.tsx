import React, { useEffect, useState } from "react";
import {
  Settings,
  BookOpen,
  Search,
  Sparkles,
  Trash2,
  Upload,
  FolderOpen,
  MessageSquare,
  Plus,
  BrainCircuit,
} from "lucide-react";

interface SidebarProps {
  modelName: string;
  setModelName: (val: string) => void;
  useWebSearch: boolean;
  setUseWebSearch: (val: boolean) => void;
  useReflection: boolean;
  setUseReflection: (val: boolean) => void;
  showThought: boolean;
  setShowThought: (val: boolean) => void;
  onClearAllMemories: () => void;
  onUpload: (file: File) => void;
  onOpenFiles: () => void;
  sessions: string[];
  currentSessionId: string;
  onSelectSession: (id: string) => void;
  onNewSession: () => void;
}

export function Sidebar({
  modelName,
  setModelName,
  useWebSearch,
  setUseWebSearch,
  useReflection,
  setUseReflection,
  showThought,
  setShowThought,
  onClearAllMemories,
  onUpload,
  onOpenFiles,
  sessions,
  currentSessionId,
  onSelectSession,
  onNewSession,
}: SidebarProps) {
  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      onUpload(e.target.files[0]);
    }
  };

  return (
    <div className="w-64 shrink-0 bg-slate-50 border-r border-slate-200 h-full flex flex-col">
      <div className="p-4 border-b border-slate-200 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BookOpen className="w-6 h-6 text-indigo-600" />
          <h1 className="font-semibold text-slate-800 tracking-tight">
            学术助理
          </h1>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-6">
        {/* 会话历史 */}
        <div className="space-y-2">
          <div className="flex items-center justify-between mb-2">
            <label className="text-sm font-medium text-slate-700 flex items-center gap-2">
              <MessageSquare className="w-4 h-4" />
              对话历史
            </label>
            <button
              onClick={onNewSession}
              className="p-1 text-indigo-600 hover:bg-indigo-50 rounded transition-colors"
              title="新建对话"
            >
              <Plus className="w-4 h-4" />
            </button>
          </div>
          <div className="space-y-1">
            <button
              onClick={onNewSession}
              className={`w-full text-left px-3 py-2 text-sm rounded border ${
                !sessions.includes(currentSessionId)
                  ? "bg-indigo-50 border-indigo-200 text-indigo-700 font-medium"
                  : "bg-white border-slate-200 text-slate-600 hover:bg-slate-50"
              }`}
            >
              新对话
            </button>
            {sessions.map((id) => (
              <button
                key={id}
                onClick={() => onSelectSession(id)}
                className={`w-full text-left px-3 py-2 text-sm rounded border truncate ${
                  currentSessionId === id
                    ? "bg-indigo-50 border-indigo-200 text-indigo-700 font-medium"
                    : "bg-white border-slate-200 text-slate-600 hover:bg-slate-50"
                }`}
              >
                会话: {id}
              </button>
            ))}
          </div>
        </div>

        {/* 模型选择 */}
        <div className="split-line border-t border-slate-200 block pt-4" />
        <div className="space-y-2">
          <label className="text-sm font-medium text-slate-700 flex items-center gap-2">
            <Settings className="w-4 h-4" />
            基础模型
          </label>
          <select
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            className="w-full bg-white border border-slate-300 rounded-md px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
          >
            <option value="ollama">本地 (Ollama - Qwen2.5)</option>
            <option value="lmstudio">本地 (LM Studio)</option>
            <option value="gemini-pro">Gemini 3.1 Pro</option>
            <option value="gpt-4o">GPT-4o</option>
          </select>
        </div>

        {/* 联网搜索开关 */}
        <div className="flex items-center justify-between">
          <label className="text-sm font-medium text-slate-700 flex items-center gap-2">
            <Search className="w-4 h-4" />
            联网搜索
          </label>
          <button
            onClick={() => setUseWebSearch(!useWebSearch)}
            className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
              useWebSearch ? "bg-indigo-600" : "bg-slate-300"
            }`}
          >
            <span
              className={`inline-block h-3 w-3 transform rounded-full bg-white transition-transform ${
                useWebSearch ? "translate-x-5" : "translate-x-1"
              }`}
            />
          </button>
        </div>

        {/* 自评分与优化开关 */}
        <div className="flex items-center justify-between">
          <label className="text-sm font-medium text-slate-700 flex items-center gap-2">
            <Sparkles className="w-4 h-4" />
            自评分与优化
          </label>
          <button
            onClick={() => setUseReflection(!useReflection)}
            className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
              useReflection ? "bg-indigo-600" : "bg-slate-300"
            }`}
          >
            <span
              className={`inline-block h-3 w-3 transform rounded-full bg-white transition-transform ${
                useReflection ? "translate-x-5" : "translate-x-1"
              }`}
            />
          </button>
        </div>

        {/* 显示思维链开关 */}
        <div className="flex items-center justify-between">
          <label className="text-sm font-medium text-slate-700 flex items-center gap-2">
            <BrainCircuit className="w-4 h-4" />
            显示思维链
          </label>
          <button
            onClick={() => setShowThought(!showThought)}
            className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
              showThought ? "bg-indigo-600" : "bg-slate-300"
            }`}
          >
            <span
              className={`inline-block h-3 w-3 transform rounded-full bg-white transition-transform ${
                showThought ? "translate-x-5" : "translate-x-1"
              }`}
            />
          </button>
        </div>

        {/* 上传文献 */}
        <div className="pt-4 border-t border-slate-200">
          <label className="text-sm font-medium text-slate-700 mb-2 block">
            本地文献库
          </label>
          <div className="flex gap-2">
            <label className="flex-1 flex items-center justify-center px-4 py-2 bg-white border border-dashed border-slate-300 rounded-md cursor-pointer hover:bg-slate-50 transition-colors">
              <Upload className="w-4 h-4 mr-2 text-slate-500" />
              <span className="text-sm text-slate-600">上传</span>
              <input
                type="file"
                className="hidden"
                accept=".pdf,.txt,.docx"
                onChange={handleFileChange}
              />
            </label>
            <button
              onClick={onOpenFiles}
              className="flex-1 flex items-center justify-center px-4 py-2 bg-white border border-slate-300 rounded-md cursor-pointer hover:bg-slate-50 transition-colors"
            >
              <FolderOpen className="w-4 h-4 mr-2 text-slate-500" />
              <span className="text-sm text-slate-600">管理</span>
            </button>
          </div>
        </div>
      </div>

      {/* 底部操作 */}
      <div className="p-4 border-t border-slate-200">
        <button
          onClick={onClearAllMemories}
          className="flex items-center justify-center w-full px-4 py-2 text-sm text-red-600 bg-red-50 hover:bg-red-100 rounded-md transition-colors"
        >
          <Trash2 className="w-4 h-4 mr-2" />
          删除所有记忆
        </button>
      </div>
    </div>
  );
}
