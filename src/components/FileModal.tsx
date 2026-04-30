import React, { useState, useEffect } from "react";
import { X, Trash2, FileText, Loader2 } from "lucide-react";

interface FileModalProps {
  onClose: () => void;
}

export function FileModal({ onClose }: FileModalProps) {
  const [files, setFiles] = useState<string[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    fetchFiles();
  }, []);

  const fetchFiles = async () => {
    setIsLoading(true);
    try {
      const res = await fetch("http://127.0.0.1:8000/api/files");
      const data = await res.json();
      if (data.status === "success") {
        setFiles(data.files);
      }
    } catch (e) {
      console.error("Failed to fetch files", e);
    } finally {
      setIsLoading(false);
    }
  };

  const handleDelete = async (filename: string) => {
    if (!confirm(`确定要删除文件 ${filename} 吗？`)) return;
    try {
      const res = await fetch(
        `http://127.0.0.1:8000/api/files/${encodeURIComponent(filename)}`,
        {
          method: "DELETE",
        },
      );
      const data = await res.json();
      if (data.status === "success") {
        setFiles(files.filter((f) => f !== filename));
      } else {
        alert(data.message || "删除失败");
      }
    } catch (e) {
      console.error("Failed to delete file", e);
      alert("删除失败");
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-sm">
      <div className="relative w-full max-w-lg p-6 bg-white rounded-lg shadow-xl">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 p-1 text-slate-400 hover:text-slate-600 rounded-md transition-colors"
        >
          <X className="w-5 h-5" />
        </button>
        <h2 className="text-xl font-semibold text-slate-800 mb-4">
          管理文献库
        </h2>

        {isLoading ? (
          <div className="flex justify-center py-8">
            <Loader2 className="w-6 h-6 animate-spin text-indigo-600" />
          </div>
        ) : files.length > 0 ? (
          <div className="space-y-2 max-h-96 overflow-y-auto">
            {files.map((file, idx) => (
              <div
                key={idx}
                className="flex items-center justify-between p-3 border border-slate-200 rounded-md"
              >
                <div className="flex items-center space-x-2 overflow-hidden">
                  <FileText className="w-4 h-4 text-slate-500 shrink-0" />
                  <span className="text-sm font-medium text-slate-700 truncate">
                    {file}
                  </span>
                </div>
                <button
                  onClick={() => handleDelete(file)}
                  className="p-2 text-red-500 hover:bg-red-50 rounded-md transition-colors"
                  title="删除文献"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-center py-8 text-slate-500 text-sm">
            暂无上传的文献。
          </div>
        )}
      </div>
    </div>
  );
}
