import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

class RAGManager:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self._embeddings = None
        self._vectorstore = None
        self._retriever = None

    def _init_components(self):
        """延迟初始化组件，防止启动时因缺失API Key崩溃"""
        if self._embeddings is None:
            # 解决国内可能无法直连 HuggingFace 下载模型的问题
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            
            # 【纯本地 Embedding 模型】
            # 使用 BAAI/bge-small-zh-v1.5，这是一款非常优秀的开源中文向量模型
            # 首次运行时会自动从 HuggingFace 的镜像站下载模型权重到本地缓存，无需任何 API Key
            self._embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
            
            # 初始化向量数据库
            if not os.path.exists(self.persist_directory):
                os.makedirs(self.persist_directory)
                
            # 新版 langchain_chroma.Chroma 会自动处理持久化，无需手动调用 persist()
            self._vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self._embeddings
            )
            self._retriever = self._vectorstore.as_retriever(search_kwargs={"k": 3})

    def add_document(self, file_path: str):
        """
        【核心功能：本地文献入库】
        读取指定文件，进行分块，并存入向量数据库。
        """
        self._init_components()
        ext = os.path.splitext(file_path)[1].lower()
        
        # 1. 加载文档
        if ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif ext == '.txt':
            loader = TextLoader(file_path, encoding='utf-8')
        elif ext == '.docx':
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
            
        documents = loader.load()
        
        # 2. 文本分块 (Text Splitting)
        # 针对学术文献，块大小设置稍大，保留上下文
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", "。", "！", "？", " ", ""]
        )
        chunks = text_splitter.split_documents(documents)
        
        # 3. 存入向量数据库
        self._vectorstore.add_documents(chunks)
        # 注意：新版 Chroma 已弃用 persist() 方法，数据会自动持久化到 persist_directory
        
        return len(chunks)

    def list_documents(self) -> list:
        """获取已上传的文件列表"""
        docs_dir = "./docs"
        if not os.path.exists(docs_dir):
            return []
        return [f for f in os.listdir(docs_dir) if os.path.isfile(os.path.join(docs_dir, f))]

    def delete_document(self, filename: str):
        """删除指定的文件及其在向量数据库中的数据"""
        self._init_components()
        file_path = f"./docs/{filename}"
        
        # 删除本地文件
        if os.path.exists(file_path):
            os.remove(file_path)
            
        # 从向量数据库中删除
        try:
            # 根据元数据 source 进行匹配删除
            # 先找到对应文件的所有块的 ID
            data = self._vectorstore.get(where={"source": file_path})
            if data and data.get('ids'):
                self._vectorstore.delete(ids=data['ids'])
        except Exception as e:
            print(f"从向量数据库删除文件失败: {e}")

    def search(self, query: str) -> str:
        """
        【核心功能：RAG检索】
        根据查询语句在本地文献库中检索相关片段，并拼接成字符串供Agent使用。
        """
        self._init_components()
        # 新版推荐使用 invoke() 替代 get_relevant_documents()
        docs = self._retriever.invoke(query)
        if not docs:
            return "本地文献库中未找到相关信息。"
            
        result_text = "以下是来自本地文献库的相关片段：\n\n"
        for i, doc in enumerate(docs):
            source = doc.metadata.get('source', '未知来源')
            result_text += f"--- 片段 {i+1} (来源: {source}) ---\n{doc.page_content}\n\n"
            
        return result_text
