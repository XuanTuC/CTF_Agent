import os

# Hugging Face 配置（必须在其他导入之前）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
# 离线模式：所有模型需提前通过 download_models.py 下载到 models/ 目录
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import json
import logging
import glob
import time
from typing import List, Dict, Optional

logger = logging.getLogger("CTF_Agent")
logger.info("[RAG] 开始导入依赖库")

# 尝试导入基础依赖
try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_chroma import Chroma
    logger.info("[RAG] LangChain 基础依赖导入成功")
except Exception as e:
    logger.error(f"[RAG] 基础依赖导入失败: {e}")
    raise

# 检测可用的高级组件
DOCLING_PARSER_AVAILABLE = False
DOCLING_CHUNKER_AVAILABLE = False
CHONKIE_AVAILABLE = False
MINERU_AVAILABLE = False

# Docling 文档解析器
try:
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    from docling.pipeline.simple_pipeline import SimplePipeline
    DOCLING_PARSER_AVAILABLE = True
    logger.info("[RAG] Docling 文档解析器导入成功")
except ImportError as e:
    logger.info(f"[RAG] Docling 解析器未安装: {e}")

# Docling Chunker (LangChain 集成)
try:
    from langchain_docling import DoclingLoader
    from docling.chunking import HybridChunker
    DOCLING_CHUNKER_AVAILABLE = True
    logger.info("[RAG] Docling Chunker 导入成功")
except ImportError as e:
    logger.info(f"[RAG] Docling Chunker 未安装: {e}")

# Chonkie 分块库
try:
    from chonkie import TokenChunker, SentenceChunker, RecursiveChunker, SemanticChunker, CodeChunker
    CHONKIE_AVAILABLE = True
    logger.info("[RAG] Chonkie 分块库导入成功")
except ImportError as e:
    logger.info(f"[RAG] Chonkie 未安装: {e}")

# MinerU 回退
try:
    import mineru
    MINERU_AVAILABLE = True
    logger.info("[RAG] MinerU 导入成功")
except ImportError:
    logger.info("[RAG] MinerU 未安装")

# 回退到 LangChain 分割器
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    logger.info("[RAG] LangChain TextSplitter 导入成功")
except ImportError:
    from langchain import text_splitters
    RecursiveCharacterTextSplitter = text_splitters.RecursiveCharacterTextSplitter
    logger.info("[RAG] 使用 langchain.text_splitters 回退")

# 路径配置
EMBEDDING_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RAG", "models", "Qwen3-Embedding-0.6B")
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RAG", "chroma_db")
RAG_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RAG", "data")
RAG_META_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RAG", "rag_meta.json")

# 默认配置
DEFAULT_CONFIG = {
    "parser": "docling",  # docling, mineru, basic
    "chunker": "chonkie_semantic",  # chonkie_semantic, chonkie_recursive, chonkie_token, docling, basic
    "chunk_size": 512,
    "chunk_overlap": 128,
    "semantic_threshold": 0.5,  # 语义分块阈值
    "enable_ocr": False,  # 禁用 OCR（大多数PDF有嵌入文本，OCR会消耗大量内存）
    "ocr_language": "ch+en",  # OCR 语言
}


class Qwen3Embeddings(Embeddings):
    """Qwen3 Embedding 模型封装"""
    
    def __init__(self, model_path: str):
        logger.info(f"[RAG] 尝试加载 Embedding 模型: {model_path}")
        from sentence_transformers import SentenceTransformer
        try:
            self.model = SentenceTransformer(model_path)
            self.query_prompt = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
            self.use_qwen_prompts = True
            logger.info("[RAG] Qwen3 Embedding 模型加载完成")
        except Exception as e:
            logger.warning(f"[RAG] 本地模型加载失败: {e}")
            logger.warning("[RAG] 尝试使用在线模型 sentence-transformers/all-MiniLM-L6-v2")
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.query_prompt = ""
            self.use_qwen_prompts = False
            logger.info("[RAG] 在线模型加载完成")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self.use_qwen_prompts:
            embeddings = self.model.encode(texts, prompt_name="document", show_progress_bar=False)
        else:
            embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        if self.use_qwen_prompts:
            embedding = self.model.encode(self.query_prompt + text, prompt_name="query", show_progress_bar=False)
        else:
            embedding = self.model.encode(text, show_progress_bar=False)
        return embedding.tolist()


def load_embedding_model() -> Qwen3Embeddings:
    """加载 Embedding 模型"""
    try:
        start_time = time.time()
        logger.info("[RAG] 开始加载 Embedding 模型")
        embedding = Qwen3Embeddings(EMBEDDING_MODEL_PATH)
        elapsed = time.time() - start_time
        logger.info(f"[RAG] Embedding 模型加载完成，耗时 {elapsed:.2f} 秒")
        return embedding
    except Exception as e:
        logger.error(f"[RAG] 加载 Embedding 模型失败: {e}")
        logger.info("[RAG] 使用默认 Embedding 模型")
        return Qwen3Embeddings("sentence-transformers/all-MiniLM-L6-v2")


# ============== 文档解析器 ==============

def parse_with_docling(filepath: str, config: Dict) -> Optional[Document]:
    """使用 Docling 解析文档"""
    if not DOCLING_PARSER_AVAILABLE:
        return None
    
    filename = os.path.basename(filepath)
    logger.info(f"[RAG] Docling 解析: {filename}")
    
    try:
        from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
        from docling.pipeline.pipeline_options import PipelineOptions
        
        pipeline_options = PipelineOptions(
            num_workers=1,
            batch_size=1,
            max_num_pages=None
        )
        
        converter = DocumentConverter(
            pipeline=StandardPdfPipeline(options=pipeline_options)
        )
        result = converter.convert(filepath)
        
        # 导出为 Markdown
        markdown_content = result.document.export_to_markdown()
        
        if markdown_content and markdown_content.strip():
            # 提取元数据
            metadata = {
                "source": filename,
                "type": os.path.splitext(filename)[1].lower().lstrip("."),
                "parser": "docling",
                "pages": len(result.document.pages) if hasattr(result.document, 'pages') else 1,
            }
            return Document(page_content=markdown_content, metadata=metadata)
    except Exception as e:
        logger.error(f"[RAG] Docling 解析失败 {filename}: {e}")
    
    return None


def parse_with_mineru(filepath: str) -> Optional[Document]:
    """使用 MinerU 解析文档（回退方案）"""
    if not MINERU_AVAILABLE:
        return None
    
    filename = os.path.basename(filepath)
    logger.info(f"[RAG] MinerU 解析: {filename}")
    
    try:
        mineru = mineru.MinerU()
        result = mineru.process(filepath)
        if result and result.get('content'):
            content = result['content']
            if content.strip():
                return Document(
                    page_content=content,
                    metadata={"source": filename, "type": os.path.splitext(filename)[1].lower().lstrip("."), "parser": "mineru"}
                )
    except Exception as e:
        logger.error(f"[RAG] MinerU 解析失败 {filename}: {e}")
    
    return None


def parse_basic_file(filepath: str) -> Optional[Document]:
    """基础文件解析（纯文本）"""
    filename = os.path.basename(filepath)
    ext = os.path.splitext(filename)[1].lower()
    
    supported_exts = ['.txt', '.md', '.json', '.csv', '.py', '.js', '.ts', '.java', '.c', '.cpp', '.go', '.rs', '.sh', '.sql', '.yaml', '.yml', '.xml', '.html', '.css']
    
    if ext not in supported_exts:
        return None
    
    logger.info(f"[RAG] 基础解析: {filename}")
    
    try:
        with open(filepath, "r", encoding="utf-8", errors='ignore') as f:
            content = f.read()
        
        if content.strip():
            lang_map = {
                '.py': 'Python', '.js': 'JavaScript', '.ts': 'TypeScript',
                '.java': 'Java', '.c': 'C', '.cpp': 'C++', '.go': 'Go',
                '.rs': 'Rust', '.sh': 'Shell', '.sql': 'SQL',
                '.json': 'JSON', '.yaml': 'YAML', '.yml': 'YAML',
                '.xml': 'XML', '.html': 'HTML', '.css': 'CSS',
                '.md': 'Markdown', '.txt': 'Text', '.csv': 'CSV'
            }
            return Document(
                page_content=content,
                metadata={
                    "source": filename,
                    "type": ext.lstrip("."),
                    "parser": "basic",
                    "language": lang_map.get(ext, "Unknown")
                }
            )
    except Exception as e:
        logger.error(f"[RAG] 基础解析失败 {filename}: {e}")
    
    return None


def parse_single_document(filepath: str, config: Dict = None) -> Optional[Document]:
    """解析单个文档，根据配置选择解析器"""
    if config is None:
        config = DEFAULT_CONFIG
    
    parser = config.get("parser", "docling")
    doc = None
    ext = os.path.splitext(filepath)[1].lower()
    
    if parser == "docling" and DOCLING_PARSER_AVAILABLE:
        doc = parse_with_docling(filepath, config)
    
    if doc is None and parser in ["docling", "mineru"] and MINERU_AVAILABLE:
        if ext in ['.pdf', '.docx', '.doc', '.pptx', '.xlsx']:
            doc = parse_with_mineru(filepath)
    
    if doc is None:
        doc = parse_basic_file(filepath)
    
    return doc


def load_all_documents(data_dir: str, config: Dict = None) -> List[Document]:
    """加载所有文档，根据配置选择解析器"""
    if config is None:
        config = DEFAULT_CONFIG
    
    documents = []
    parser = config.get("parser", "docling")
    
    # 获取所有文件
    all_files = []
    for filepath in glob.glob(os.path.join(data_dir, "*")):
        if os.path.isfile(filepath):
            all_files.append(filepath)
    
    logger.info(f"[RAG] 发现 {len(all_files)} 个文件待处理")
    
    for filepath in all_files:
        doc = parse_single_document(filepath, config)
        if doc:
            documents.append(doc)
    
    logger.info(f"[RAG] 共加载 {len(documents)} 个文档")
    return documents


# ============== 分块器 ==============

def chunk_with_chonkie_semantic(documents: List[Document], config: Dict) -> List[Document]:
    """使用 Chonkie 语义分块"""
    if not CHONKIE_AVAILABLE:
        return None
    
    logger.info("[RAG] 使用 Chonkie SemanticChunker")
    
    try:
        chunk_size = config.get("chunk_size", 512)
        threshold = config.get("semantic_threshold", 0.5)
        
        # 使用 Model2Vec 快速嵌入
        chunker = SemanticChunker(
            embedding_model="minishlab/potion-base-8M",  # 轻量级语义模型
            threshold=threshold,
            chunk_size=chunk_size,
        )
        
        all_splits = []
        for doc in documents:
            text = doc.page_content
            chunks = chunker.chunk(text)
            
            for i, chunk in enumerate(chunks):
                all_splits.append(Document(
                    page_content=chunk.text,
                    metadata={**doc.metadata, "chunk_index": i}
                ))
        
        logger.info(f"[RAG] Chonkie 语义分块完成: {len(all_splits)} 个片段")
        return all_splits
    except Exception as e:
        logger.error(f"[RAG] Chonkie 语义分块失败: {e}")
        return None


def chunk_with_chonkie_recursive(documents: List[Document], config: Dict) -> List[Document]:
    """使用 Chonkie 递归分块"""
    if not CHONKIE_AVAILABLE:
        return None
    
    logger.info("[RAG] 使用 Chonkie RecursiveChunker")
    
    try:
        chunk_size = config.get("chunk_size", 512)
        chunk_overlap = config.get("chunk_overlap", 128)
        
        chunker = RecursiveChunker(
            chunk_size=chunk_size,
        )
        
        all_splits = []
        for doc in documents:
            text = doc.page_content
            chunks = chunker.chunk(text)
            
            for i, chunk in enumerate(chunks):
                all_splits.append(Document(
                    page_content=chunk.text,
                    metadata={**doc.metadata, "chunk_index": i}
                ))
        
        logger.info(f"[RAG] Chonkie 递归分块完成: {len(all_splits)} 个片段")
        return all_splits
    except Exception as e:
        logger.error(f"[RAG] Chonkie 递归分块失败: {e}")
        return None


def chunk_with_chonkie_token(documents: List[Document], config: Dict) -> List[Document]:
    """使用 Chonkie Token 分块"""
    if not CHONKIE_AVAILABLE:
        return None
    
    logger.info("[RAG] 使用 Chonkie TokenChunker")
    
    try:
        chunk_size = config.get("chunk_size", 512)
        chunk_overlap = config.get("chunk_overlap", 128)
        
        chunker = TokenChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        
        all_splits = []
        for doc in documents:
            text = doc.page_content
            chunks = chunker.chunk(text)
            
            for i, chunk in enumerate(chunks):
                all_splits.append(Document(
                    page_content=chunk.text,
                    metadata={**doc.metadata, "chunk_index": i}
                ))
        
        logger.info(f"[RAG] Chonkie Token 分块完成: {len(all_splits)} 个片段")
        return all_splits
    except Exception as e:
        logger.error(f"[RAG] Chonkie Token 分块失败: {e}")
        return None


def chunk_with_docling(documents: List[Document], config: Dict) -> List[Document]:
    """使用 Docling HybridChunker"""
    if not DOCLING_CHUNKER_AVAILABLE:
        return None
    
    logger.info("[RAG] 使用 Docling HybridChunker")
    
    try:
        chunk_size = config.get("chunk_size", 512)
        
        chunker = HybridChunker(max_chunk_size=chunk_size)
        
        all_splits = []
        for doc in documents:
            # Docling chunker 需要 DoclingDocument，这里使用回退
            # 直接使用 LangChain 的分割器处理
            pass
        
        # Docling chunker 需要原始 Docling 文档对象
        # 这里无法直接使用，返回 None 使用回退
        return None
    except Exception as e:
        logger.error(f"[RAG] Docling 分块失败: {e}")
        return None


def chunk_with_basic(documents: List[Document], config: Dict) -> List[Document]:
    """使用 LangChain 基础分块器"""
    logger.info("[RAG] 使用 LangChain RecursiveCharacterTextSplitter")
    
    chunk_size = config.get("chunk_size", 512)
    chunk_overlap = config.get("chunk_overlap", 128)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        length_function=len,
    )
    
    splits = text_splitter.split_documents(documents)
    for i, split in enumerate(splits):
        split.metadata["chunk_index"] = i
    
    logger.info(f"[RAG] 基础分块完成: {len(splits)} 个片段")
    return splits


def split_documents(documents: List[Document], config: Dict = None) -> List[Document]:
    """根据配置选择分块策略"""
    if config is None:
        config = DEFAULT_CONFIG
    
    chunker = config.get("chunker", "chonkie_semantic")
    
    splits = None
    
    # 按优先级尝试分块器
    if chunker == "chonkie_semantic" and CHONKIE_AVAILABLE:
        splits = chunk_with_chonkie_semantic(documents, config)
    
    if splits is None and chunker in ["chonkie_semantic", "chonkie_recursive"] and CHONKIE_AVAILABLE:
        splits = chunk_with_chonkie_recursive(documents, config)
    
    if splits is None and chunker in ["chonkie_semantic", "chonkie_recursive", "chonkie_token"] and CHONKIE_AVAILABLE:
        splits = chunk_with_chonkie_token(documents, config)
    
    if splits is None and chunker == "docling" and DOCLING_CHUNKER_AVAILABLE:
        splits = chunk_with_docling(documents, config)
    
    if splits is None:
        splits = chunk_with_basic(documents, config)
    
    return splits


# ============== 向量存储 ==============

def build_vectorstore(embedding: Qwen3Embeddings, documents: List[Document]) -> Chroma:
    """构建向量存储"""
    logger.info("[RAG] 构建向量存储")
    
    if os.path.exists(CHROMA_PERSIST_DIR):
        import shutil
        shutil.rmtree(CHROMA_PERSIST_DIR)
        logger.info("[RAG] 清除旧向量存储")

    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embedding,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name="ctf_knowledge"
    )
    logger.info("[RAG] 向量存储构建完成")
    return vectordb


def load_vectorstore(embedding: Qwen3Embeddings) -> Optional[Chroma]:
    """加载已有向量存储"""
    if not os.path.exists(CHROMA_PERSIST_DIR):
        logger.info("[RAG] 向量存储不存在，需要先构建")
        return None
    
    logger.info("[RAG] 加载已有向量存储")
    try:
        start_time = time.time()
        vectordb = Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embedding,
            collection_name="ctf_knowledge"
        )
        elapsed = time.time() - start_time
        logger.info(f"[RAG] 向量存储加载完成，耗时 {elapsed:.2f} 秒")
        return vectordb
    except Exception as e:
        logger.error(f"[RAG] 加载向量存储失败: {e}")
        logger.info("[RAG] 向量存储加载失败，将重新构建")
        if os.path.exists(CHROMA_PERSIST_DIR):
            import shutil
            try:
                shutil.rmtree(CHROMA_PERSIST_DIR)
                logger.info("[RAG] 已清理损坏的向量存储")
            except Exception as cleanup_error:
                logger.error(f"[RAG] 清理向量存储失败: {cleanup_error}")
        return None


# ============== 元数据管理 ==============

def get_rag_meta() -> Dict:
    """获取 RAG 元数据"""
    if os.path.exists(RAG_META_FILE):
        with open(RAG_META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "files": {}, 
        **DEFAULT_CONFIG
    }


def save_rag_meta(meta: Dict):
    """保存 RAG 元数据"""
    with open(RAG_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def list_data_files() -> List[Dict]:
    """列出数据目录中的所有文件"""
    result = []
    for filepath in glob.glob(os.path.join(RAG_DATA_DIR, "*")):
        if os.path.isfile(filepath):
            filename = os.path.basename(filepath)
            size = os.path.getsize(filepath)
            ext = os.path.splitext(filename)[1].lower()
            result.append({
                "name": filename,
                "size": size,
                "type": ext.lstrip("."),
                "path": filepath
            })
    return result


# ============== RAG 管理器 ==============

class RAGManager:
    """RAG 系统管理器"""
    
    def __init__(self):
        self.embedding = None
        self.vectordb = None
        self.meta = get_rag_meta()
        self.config = {**DEFAULT_CONFIG, **self.meta}

    def initialize(self):
        """初始化 RAG 系统"""
        logger.info("[RAG] 开始初始化 RAG Manager")
        try:
            start_time = time.time()
            
            logger.info("[RAG] 1. 加载 Embedding 模型")
            self.embedding = load_embedding_model()
            
            logger.info("[RAG] 2. 加载向量存储")
            self.vectordb = load_vectorstore(self.embedding)
            
            if self.vectordb is None:
                logger.info("[RAG] 3. 向量存储不存在，构建新的")
                documents = load_all_documents(RAG_DATA_DIR, self.config)
                if documents:
                    logger.info(f"[RAG] 4. 切分文档: {len(documents)} 个文档")
                    splits = split_documents(documents, self.config)
                    logger.info(f"[RAG] 5. 构建向量存储: {len(splits)} 个片段")
                    self.vectordb = build_vectorstore(self.embedding, splits)
                    logger.info("[RAG] 6. 更新元数据")
                    self._update_meta()
                else:
                    logger.info("[RAG] 无文档可处理，跳过向量存储构建")
            
            elapsed = time.time() - start_time
            logger.info(f"[RAG] RAG Manager 初始化完成，耗时 {elapsed:.2f} 秒")
            self._log_status()
        except Exception as e:
            logger.error(f"[RAG] 初始化 RAG Manager 失败: {e}")
            import traceback
            logger.error(f"[RAG] 详细错误: {traceback.format_exc()}")
            if self.embedding is None:
                self.embedding = Qwen3Embeddings("sentence-transformers/all-MiniLM-L6-v2")
            logger.info("[RAG] RAG Manager 初始化失败，但已设置基础组件")

    def rebuild(self, chunk_size: int = None, chunk_overlap: int = None, parser: str = None, chunker: str = None):
        """重建向量存储（全量重建）"""
        logger.info("[RAG] 重建向量存储")
        
        if self.embedding is None:
            self.embedding = load_embedding_model()
        
        # 更新配置
        if chunk_size:
            self.config["chunk_size"] = chunk_size
        if chunk_overlap:
            self.config["chunk_overlap"] = chunk_overlap
        if parser:
            self.config["parser"] = parser
        if chunker:
            self.config["chunker"] = chunker
        
        documents = load_all_documents(RAG_DATA_DIR, self.config)
        logger.info(f"[RAG] 加载了 {len(documents)} 个文档")
        
        if documents:
            splits = split_documents(documents, self.config)
            logger.info(f"[RAG] 切分为 {len(splits)} 个片段")
            self.vectordb = build_vectorstore(self.embedding, splits)
            
            self.meta["chunk_size"] = self.config["chunk_size"]
            self.meta["chunk_overlap"] = self.config["chunk_overlap"]
            self.meta["parser"] = self.config["parser"]
            self.meta["chunker"] = self.config["chunker"]
            self._update_meta()
            
            logger.info(f"[RAG] 向量存储重建完成，共 {len(splits)} 个片段")
            self._log_status()
        else:
            logger.warning("[RAG] 无文档可处理，向量存储未重建")
            raise ValueError("无文档可处理，请先上传文件到 RAG/data 目录")

    def incremental_update(self):
        """增量更新向量存储（只处理新增/修改/删除的文件，无需全量重建）"""
        logger.info("[RAG] 增量更新向量存储")
        
        if self.embedding is None:
            self.embedding = load_embedding_model()
        
        if self.vectordb is None:
            logger.info("[RAG] 向量存储未初始化，执行全量重建")
            return self.rebuild()
        
        # 获取当前文件列表
        current_files = {f["name"]: f for f in list_data_files()}
        indexed_files = self.meta.get("files", {})
        
        # 找出新增或修改的文件
        new_files = []
        modified_files = []
        for filename, info in current_files.items():
            if filename not in indexed_files:
                new_files.append(filename)
            elif info["size"] != indexed_files[filename].get("size"):
                modified_files.append(filename)
        
        # 找出已删除的文件
        deleted_files = [f for f in indexed_files if f not in current_files]
        
        if not new_files and not modified_files and not deleted_files:
            logger.info("[RAG] 没有文件变更，跳过更新")
            return
        
        logger.info(f"[RAG] 文件变更 - 新增: {new_files}, 修改: {modified_files}, 删除: {deleted_files}")
        
        # 处理删除的文件：按 source 元数据删除对应向量
        if deleted_files:
            for filename in deleted_files:
                logger.info(f"[RAG] 删除文件向量: {filename}")
                try:
                    self.vectordb._collection.delete(
                        where={"source": filename}
                    )
                except Exception as e:
                    logger.error(f"[RAG] 删除文件向量失败 {filename}: {e}")
            logger.info(f"[RAG] 已删除 {len(deleted_files)} 个文件的向量")
        
        # 处理修改的文件：先删除旧向量，再添加新向量
        if modified_files:
            for filename in modified_files:
                logger.info(f"[RAG] 更新文件向量: {filename}")
                try:
                    self.vectordb._collection.delete(
                        where={"source": filename}
                    )
                except Exception as e:
                    logger.error(f"[RAG] 删除旧向量失败 {filename}: {e}")
            
            for filename in modified_files:
                filepath = os.path.join(RAG_DATA_DIR, filename)
                doc = parse_single_document(filepath, self.config)
                if doc:
                    splits = split_documents([doc], self.config)
                    self.vectordb.add_documents(splits)
                    logger.info(f"[RAG] 更新文件 {filename}: {len(splits)} 个片段")
        
        # 处理新增文件：直接添加向量
        if new_files:
            logger.info(f"[RAG] 增量添加 {len(new_files)} 个新文件")
            for filename in new_files:
                filepath = os.path.join(RAG_DATA_DIR, filename)
                doc = parse_single_document(filepath, self.config)
                if doc:
                    splits = split_documents([doc], self.config)
                    self.vectordb.add_documents(splits)
                    logger.info(f"[RAG] 添加文件 {filename}: {len(splits)} 个片段")
                else:
                    logger.warning(f"[RAG] 解析文件失败，跳过: {filename}")
        
        # 更新元数据
        self._update_meta()
        
        total_count = self.vectordb._collection.count()
        logger.info(f"[RAG] 增量更新完成，当前共 {total_count} 个片段")
        self._log_status()

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """检索相关文档"""
        if self.vectordb is None:
            logger.warning("[RAG] 向量存储未初始化")
            return []
        
        logger.info(f"[RAG] 检索: query='{query}', top_k={top_k}")
        results = self.vectordb.similarity_search_with_score(query, k=top_k)
        
        retrieved = []
        for doc, score in results:
            retrieved.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "未知"),
                "score": float(score)
            })
        
        logger.info(f"[RAG] 检索到 {len(retrieved)} 条结果")
        return retrieved

    def get_collection_info(self) -> Dict:
        """获取向量存储信息"""
        if self.vectordb is None:
            return {"status": "未初始化", "document_count": 0}
        
        count = self.vectordb._collection.count()
        return {
            "status": "已初始化",
            "document_count": count,
            "persist_dir": CHROMA_PERSIST_DIR,
            "chunk_size": self.config.get("chunk_size", 512),
            "chunk_overlap": self.config.get("chunk_overlap", 128),
            "parser": self.config.get("parser", "docling"),
            "chunker": self.config.get("chunker", "chonkie_semantic"),
            "docling_available": DOCLING_PARSER_AVAILABLE,
            "chonkie_available": CHONKIE_AVAILABLE,
        }

    def get_config(self) -> Dict:
        """获取当前配置"""
        return {
            "parser": self.config.get("parser", "docling"),
            "chunker": self.config.get("chunker", "chonkie_semantic"),
            "chunk_size": self.config.get("chunk_size", 512),
            "chunk_overlap": self.config.get("chunk_overlap", 128),
            "semantic_threshold": self.config.get("semantic_threshold", 0.5),
            "enable_ocr": self.config.get("enable_ocr", True),
            "ocr_language": self.config.get("ocr_language", "ch+en"),
            "docling_available": DOCLING_PARSER_AVAILABLE,
            "chonkie_available": CHONKIE_AVAILABLE,
            "mineru_available": MINERU_AVAILABLE,
        }

    def update_config(self, **kwargs):
        """更新配置"""
        for key, value in kwargs.items():
            if key in DEFAULT_CONFIG:
                self.config[key] = value
                self.meta[key] = value
        self._update_meta()
        logger.info(f"[RAG] 配置已更新: {kwargs}")

    def _update_meta(self):
        """更新元数据文件"""
        meta = get_rag_meta()
        for f in list_data_files():
            meta["files"][f["name"]] = {
                "size": f["size"],
                "type": f["type"]
            }
        meta["chunk_size"] = self.config.get("chunk_size", 512)
        meta["chunk_overlap"] = self.config.get("chunk_overlap", 128)
        meta["parser"] = self.config.get("parser", "docling")
        meta["chunker"] = self.config.get("chunker", "chonkie_semantic")
        save_rag_meta(meta)
        self.meta = meta

    def _log_status(self):
        """记录当前状态"""
        info = self.get_collection_info()
        logger.info(f"[RAG] 状态: 解析器={info.get('parser')}, 分块器={info.get('chunker')}, 文档数={info.get('document_count')}")


# 全局实例
rag_manager = RAGManager()
