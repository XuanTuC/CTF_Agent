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
import traceback
from datetime import datetime
from typing import TypedDict, Optional, List, Dict
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langgraph.graph import StateGraph, END

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/ctf_agent.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("CTF_Agent")

logger.info("=" * 50)
logger.info("CTF Agent 服务启动")
logger.info("=" * 50)

app = FastAPI(title="CTF Agent API")

logger.info("配置 CORS 中间件")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger.info("加载配置文件")
with open("Agent_Config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

logger.info("加载数据文件")
if os.path.exists("datas.json"):
    with open("datas.json", "r", encoding="utf-8") as f:
        datas = json.load(f)
else:
    datas = {"analyze": [], "translate": [], "rag": []}
    with open("datas.json", "w", encoding="utf-8") as f:
        json.dump(datas, f, ensure_ascii=False, indent=2)
    logger.info("创建 datas.json 文件")

logger.info("设置环境变量")
os.environ["OPENAI_API_KEY"] = config["openai_api_key"]
os.environ["OPENAI_BASE_URL"] = config["openai_base_url"]

logger.info(f"初始化 LLM 模型: {config['llm_config']['model']}")
try:
    llm = ChatOpenAI(
        **config["llm_config"],
        timeout=30,  # 30秒超时
        max_retries=3  # 最多重试3次
    )
    logger.info("LLM 模型初始化成功")
except Exception as e:
    logger.error(f"LLM 模型初始化失败: {e}")
    logger.info("使用默认配置重新初始化 LLM 模型")
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.7,
        timeout=30,
        max_retries=3
    )
    logger.info("默认 LLM 模型初始化成功")

# ==================== RAG 模块初始化 ====================
from rag_module import RAGManager, list_data_files, RAG_DATA_DIR, get_rag_meta, save_rag_meta

logger.info("初始化 RAG Manager")
rag_manager = RAGManager()
rag_manager.initialize()
logger.info("RAG Manager 初始化完成")


class RAGState(TypedDict):
    query: str
    retrieved_docs: List[Dict]
    answer: str
    key_points: List[str]
    sources: List[str]


def rag_retrieve_node(state: RAGState):
    logger.info(f"[RAG Step 1] Retrieve Node - 查询: {state['query']}")
    results = rag_manager.retrieve(state["query"], top_k=5)
    logger.info(f"[RAG Step 1] Retrieve Node - 检索到 {len(results)} 条文档")
    return {"retrieved_docs": results}


def rag_generate_node(state: RAGState):
    logger.info("[RAG Step 2] Generate Node - 生成回答")
    
    context_parts = []
    sources = []
    for i, doc in enumerate(state.get("retrieved_docs", []), 1):
        source = doc.get("source", "未知")
        content = doc.get("content", "")
        context_parts.append(f"【来源 {i}: {source}】\n{content}")
        if source not in sources:
            sources.append(source)
    
    context = "\n\n---\n\n".join(context_parts)
    
    prompt = ChatPromptTemplate.from_template(
        "你是一个网络安全百科专家。根据以下参考资料回答用户的问题。\n"
        "如果参考资料中没有相关信息，请根据你的知识补充，但需注明。\n"
        "回答要详细、准确、有结构，使用中文回答。\n\n"
        "重要：每个参考段落都标注了【来源 N: 文件名】，请在回答中引用具体的来源文件名。\n\n"
        "参考资料：\n{context}\n\n"
        "用户问题：{query}\n\n"
        "请以 JSON 格式返回：\n"
        '{{"answer": "...", "key_points": [...], "sources": [...]}}\n'
        "其中 answer 是详细回答（可以在回答中用📚标注引用的文件名），key_points 是关键要点列表，sources 是参考来源文件名列表"
    )
    
    chain = prompt | llm | JsonOutputParser()
    response = chain.invoke({"context": context, "query": state["query"]})
    logger.info(f"[RAG Step 2] Generate Node - LLM 返回")
    
    answer = response.get("answer", "")
    key_points = response.get("key_points", [])
    result_sources = response.get("sources", sources)
    
    return {"answer": answer, "sources": result_sources, "key_points": key_points}


logger.info("构建 RAG Graph")
rag_graph = StateGraph(RAGState)
rag_graph.add_node("retriever", rag_retrieve_node)
rag_graph.add_node("generator", rag_generate_node)
rag_graph.set_entry_point("retriever")
rag_graph.add_edge("retriever", "generator")
rag_graph.add_edge("generator", END)
rag_app = rag_graph.compile()
logger.info("RAG Graph 编译完成")


class AgentState(TypedDict):
    input_text: str
    intent: str
    result: Optional[dict]


def translation_node(state: AgentState):
    logger.info(f"[Step 1] Translation Node - 接收输入: {state['input_text']}")
    
    logger.info("[Step 2] Translation Node - 构建 Prompt")
    prompt = ChatPromptTemplate.from_template(
        "你是一个网络安全专家。用户由于在做题过程中遇到外语提示或者描述，而他不懂，所以用户将给你一句英文或者给出一个网络安全相关概念，请用中文解释给出的技术概念术语或者给出用户提供的外语句子的翻译：\n"
        "内容：{content}\n"
        "请严格以 JSON 格式返回，只包含 JSON 内容，不要添加任何额外的文本：\n"
        "{{\"explanation\": \"...\", \"related_terms\": [...]}}"
    )
    
    logger.info("[Step 3] Translation Node - 创建 Chain (Prompt -> LLM -> JsonParser)")
    chain = prompt | llm | JsonOutputParser()
    
    logger.info("[Step 4] Translation Node - 调用 LLM")
    response = chain.invoke({"content": state["input_text"]})
    logger.info(f"[Step 5] Translation Node - LLM 返回: {response}")
    
    logger.info("[Step 6] Translation Node - 返回结果")
    return {"result": response}


def analysis_node(state: AgentState):
    logger.info(f"[Step 1] Analysis Node - 接收输入: {state['input_text']}")
    
    logger.info("[Step 2] Analysis Node - 构建 Prompt")
    prompt = ChatPromptTemplate.from_template(
        "你是一个 CTF 专家。用户发送的可能是题目题面或者题目描述，请分析题目信息涉及到的的CTF考点以及类别，并用中文输出：\n"
        "难度等级从【简单】、【中等】、【困难】中选择"
        "题目信息：{content}\n"
        "请严格以 JSON 格式返回，只包含 JSON 内容，不要添加任何额外的文本：\n"
        "{{\"category\": \"...\", \"suspected_points\": [...], \"difficulty\": \"...\"}}"
    )
    
    logger.info("[Step 3] Analysis Node - 创建 Chain (Prompt -> LLM -> JsonParser)")
    chain = prompt | llm | JsonOutputParser()
    
    logger.info("[Step 4] Analysis Node - 调用 LLM")
    response = chain.invoke({"content": state['input_text']})
    logger.info(f"[Step 5] Analysis Node - LLM 返回: {response}")
    
    logger.info("[Step 6] Analysis Node - 返回结果")
    return {"result": response}


def suggestion_node(state: AgentState):
    logger.info(f"[Step 1] Suggestion Node - 接收输入: {state['input_text']}")
    
    # 从输入中提取分析结果
    analysis_result = state.get('analysis_result', {})
    category = analysis_result.get('category', '未知')
    suspected_points = analysis_result.get('suspected_points', [])
    difficulty = analysis_result.get('difficulty', '未知')
    
    logger.info("[Step 2] Suggestion Node - 构建 Prompt")
    prompt = ChatPromptTemplate.from_template(
        "你是一个 CTF 专家。基于题目分析结果，为用户提供具体的解题建议和思路。\n"
        "题目类别：{category}\n"
        "疑似考点：{suspected_points}\n"
        "难度等级：{difficulty}\n"
        "题目信息：{content}\n"
        "请严格以 JSON 格式返回，只包含 JSON 内容，不要添加任何额外的文本：\n"
        "{{\"approach\": \"...\", \"tools\": [...], \"steps\": [...], \"tips\": [...]}}\n"
        "其中：approach 是总体解题思路，tools 是可能用到的工具列表，steps 是详细的解题步骤，tips 是解题技巧和注意事项"
    )
    
    logger.info("[Step 3] Suggestion Node - 创建 Chain (Prompt -> LLM -> JsonParser)")
    chain = prompt | llm | JsonOutputParser()
    
    logger.info("[Step 4] Suggestion Node - 调用 LLM")
    response = chain.invoke({
        "category": category,
        "suspected_points": ", ".join(suspected_points),
        "difficulty": difficulty,
        "content": state['input_text']
    })
    logger.info(f"[Step 5] Suggestion Node - LLM 返回: {response}")
    
    logger.info("[Step 6] Suggestion Node - 返回结果")
    return {"result": response}


logger.info("构建 Translation Graph")
translation_graph = StateGraph(AgentState)
translation_graph.add_node("translator", translation_node)
translation_graph.set_entry_point("translator")
translation_graph.add_edge("translator", END)
translation_app = translation_graph.compile()
logger.info("Translation Graph 编译完成")

logger.info("构建 Analysis Graph")
analysis_graph = StateGraph(AgentState)
analysis_graph.add_node("analyzer", analysis_node)
analysis_graph.set_entry_point("analyzer")
analysis_graph.add_edge("analyzer", END)
analysis_app = analysis_graph.compile()
logger.info("Analysis Graph 编译完成")

logger.info("构建 Suggestion Graph")
suggestion_graph = StateGraph(AgentState)
suggestion_graph.add_node("suggester", suggestion_node)
suggestion_graph.set_entry_point("suggester")
suggestion_graph.add_edge("suggester", END)
suggestion_app = suggestion_graph.compile()
logger.info("Suggestion Graph 编译完成")


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    result: dict


class SuggestionRequest(BaseModel):
    message: str
    analysis_result: dict
    index: int = -1


@app.post("/analyze", response_model=ChatResponse)
async def analyze(request: ChatRequest):
    logger.info("=" * 50)
    logger.info(f"[API] /analyze - 收到请求: {request.message}")
    
    try:
        logger.info("[API] /analyze - 开始执行 Analysis Graph")
        final_result = {}
        async for output in analysis_app.astream({"input_text": request.message}):
            logger.info(f"[API] /analyze - Graph 输出: {output}")
            final_result.update(output)
        
        result = final_result.get("analyzer", {}).get("result", {})
        logger.info(f"[API] /analyze - 最终结果: {result}")
        
        # 保存到数据文件
        logger.info("[API] /analyze - 保存结果到数据文件")
        datas["analyze"].append({
            "input": request.message,
            "result": result,
            "timestamp": datetime.now().isoformat()
        })
        with open("datas.json", "w", encoding="utf-8") as f:
            json.dump(datas, f, ensure_ascii=False, indent=2)
        logger.info("[API] /analyze - 保存成功")
        
        logger.info("[API] /analyze - 请求处理完成")
        
        return ChatResponse(result=result)
    except Exception as e:
        logger.error(f"[API] /analyze - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        raise


@app.post("/translate", response_model=ChatResponse)
async def translate(request: ChatRequest):
    logger.info("=" * 50)
    logger.info(f"[API] /translate - 收到请求: {request.message}")
    
    try:
        logger.info("[API] /translate - 开始执行 Translation Graph")
        final_result = {}
        async for output in translation_app.astream({"input_text": request.message}):
            logger.info(f"[API] /translate - Graph 输出: {output}")
            final_result.update(output)
        
        result = final_result.get("translator", {}).get("result", {})
        logger.info(f"[API] /translate - 最终结果: {result}")
        
        # 保存到数据文件
        logger.info("[API] /translate - 保存结果到数据文件")
        datas["translate"].append({
            "input": request.message,
            "result": result,
            "timestamp": datetime.now().isoformat()
        })
        with open("datas.json", "w", encoding="utf-8") as f:
            json.dump(datas, f, ensure_ascii=False, indent=2)
        logger.info("[API] /translate - 保存成功")
        
        logger.info("[API] /translate - 请求处理完成")
        
        return ChatResponse(result=result)
    except Exception as e:
        logger.error(f"[API] /translate - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        raise


@app.post("/suggestion", response_model=ChatResponse)
async def suggestion(request: SuggestionRequest):
    logger.info("=" * 50)
    logger.info(f"[API] /suggestion - 收到请求")
    
    try:
        logger.info("[API] /suggestion - 开始执行 Suggestion Graph")
        final_result = {}
        async for output in suggestion_app.astream({
            "input_text": request.message,
            "analysis_result": request.analysis_result
        }):
            logger.info(f"[API] /suggestion - Graph 输出: {output}")
            final_result.update(output)
        
        result = final_result.get("suggester", {}).get("result", {})
        logger.info(f"[API] /suggestion - 最终结果: {result}")
        
        logger.info("[API] /suggestion - 保存结果到数据文件")
        if 0 <= request.index < len(datas["analyze"]):
            datas["analyze"][request.index]["suggestion"] = result
        else:
            for item in datas["analyze"]:
                if item["input"] == request.message:
                    item["suggestion"] = result
                    break
        
        with open("datas.json", "w", encoding="utf-8") as f:
            json.dump(datas, f, ensure_ascii=False, indent=2)
        logger.info("[API] /suggestion - 保存成功")
        
        logger.info("[API] /suggestion - 请求处理完成")
        
        return ChatResponse(result=result)
    except Exception as e:
        logger.error(f"[API] /suggestion - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        raise


@app.get("/")
async def root():
    logger.info("[API] / - 访问首页")
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    response = FileResponse(os.path.join(current_dir, "index.html"), media_type="text/html")
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.get("/history")
async def get_history():
    logger.info("[API] /history - 获取历史记录")
    return datas


@app.delete("/history/{category}/{index}")
async def delete_history_item(category: str, index: int):
    logger.info(f"[API] /history/{category}/{index} - 删除历史记录")
    if category not in ("analyze", "translate", "rag"):
        return {"success": False, "message": "无效的分类"}
    if category not in datas or index < 0 or index >= len(datas[category]):
        return {"success": False, "message": "索引越界"}
    datas[category].pop(index)
    with open("datas.json", "w", encoding="utf-8") as f:
        json.dump(datas, f, ensure_ascii=False, indent=2)
    logger.info(f"[API] /history/{category}/{index} - 删除成功")
    return {"success": True}


class FollowUpRequest(BaseModel):
    category: str
    original_input: str
    original_result: dict
    question: str
    index: int = -1


@app.post("/followup")
async def followup(request: FollowUpRequest):
    logger.info(f"[API] /followup - 追问: category={request.category}, question={request.question}, index={request.index}")
    try:
        context_str = f"原始问题: {request.original_input}\n原始分析结果: {json.dumps(request.original_result, ensure_ascii=False)}"
        prompt = f"{context_str}\n\n用户追问: {request.question}\n\n请基于以上上下文，回答用户的追问。"
        
        response = await llm.ainvoke(prompt)
        answer = response.content
        
        if request.category in datas and 0 <= request.index < len(datas[request.category]):
            item = datas[request.category][request.index]
            if "followups" not in item:
                item["followups"] = []
            item["followups"].append({"question": request.question, "answer": answer})
            with open("datas.json", "w", encoding="utf-8") as f:
                json.dump(datas, f, ensure_ascii=False, indent=2)
            logger.info(f"[API] /followup - 追问记录已持久化到 datas.json")
        
        logger.info(f"[API] /followup - 回答完成")
        return {"success": True, "answer": answer}
    except Exception as e:
        logger.error(f"[API] /followup - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        return {"success": False, "message": str(e)}


@app.get("/favicon.ico")
async def favicon():
    return {"message": "no favicon"}


# ==================== RAG API ====================

class RAGRequest(BaseModel):
    query: str


class RAGResponse(BaseModel):
    answer: str
    key_points: List[str]
    sources: List[str]


@app.post("/rag/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest):
    logger.info("=" * 50)
    logger.info(f"[API] /rag/query - 收到请求: {request.query}")
    
    try:
        logger.info("[API] /rag/query - 开始执行 RAG Graph")
        final_result = {}
        async for output in rag_app.astream({"query": request.query, "retrieved_docs": [], "answer": "", "key_points": [], "sources": []}):
            logger.info(f"[API] /rag/query - Graph 输出: {output}")
            final_result.update(output)
        
        generator_result = final_result.get("generator", {})
        answer = generator_result.get("answer", "")
        key_points = generator_result.get("key_points", [])
        sources = generator_result.get("sources", [])
        
        # 保存到数据文件
        if "rag" not in datas:
            datas["rag"] = []
        datas["rag"].append({
            "query": request.query,
            "answer": answer,
            "key_points": key_points,
            "sources": sources,
            "timestamp": datetime.now().isoformat()
        })
        with open("datas.json", "w", encoding="utf-8") as f:
            json.dump(datas, f, ensure_ascii=False, indent=2)
        
        logger.info("[API] /rag/query - 请求处理完成")
        return RAGResponse(answer=answer, key_points=key_points, sources=sources)
    except Exception as e:
        logger.error(f"[API] /rag/query - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        raise


@app.get("/rag/info")
async def rag_info():
    logger.info("[API] /rag/info - 获取RAG信息")
    info = rag_manager.get_collection_info()
    files = list_data_files()
    return {"collection_info": info, "files": files}


@app.post("/rag/rebuild")
async def rag_rebuild(
    chunk_size: int = None,
    chunk_overlap: int = None,
    parser: str = None,
    chunker: str = None
):
    logger.info(f"[API] /rag/rebuild - 重建向量存储")
    try:
        rag_manager.rebuild(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            parser=parser,
            chunker=chunker
        )
        return {"status": "success", "message": "向量存储重建完成"}
    except Exception as e:
        logger.error(f"[API] /rag/rebuild - 错误: {str(e)}")
        return {"status": "error", "message": str(e)}


# ==================== RAG 管理 API ====================

@app.get("/rag/models")
async def rag_models():
    logger.info("[API] /rag/models - 扫描模型目录")
    try:
        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RAG", "models")
        models = []
        if os.path.exists(models_dir):
            for item in os.listdir(models_dir):
                item_path = os.path.join(models_dir, item)
                if os.path.isdir(item_path) and os.path.exists(os.path.join(item_path, "model.safetensors")):
                    models.append({
                        "name": item,
                        "path": item_path
                    })
        logger.info(f"[API] /rag/models - 找到 {len(models)} 个模型")
        return {"models": models}
    except Exception as e:
        logger.error(f"[API] /rag/models - 错误: {str(e)}")
        return {"models": []}


class UploadResponse(BaseModel):
    status: str
    message: str
    filename: Optional[str] = None


@app.post("/rag/upload", response_model=UploadResponse)
async def rag_upload(file: UploadFile = File(...), rebuild: bool = True):
    logger.info(f"[API] /rag/upload - 上传文件: {file.filename}, rebuild={rebuild}")
    try:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RAG", "data")
        os.makedirs(data_dir, exist_ok=True)
        
        file_path = os.path.join(data_dir, file.filename)
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        logger.info(f"[API] /rag/upload - 文件保存成功: {file_path}")
        
        if rebuild:
            try:
                logger.info("[API] /rag/upload - 执行增量更新")
                rag_manager.incremental_update()
                logger.info("[API] /rag/upload - 增量更新完成")
            except Exception as rebuild_err:
                logger.error(f"[API] /rag/upload - 增量更新失败: {str(rebuild_err)}")
                logger.error(traceback.format_exc())
                return UploadResponse(status="success", message=f"文件上传成功，但索引更新失败: {str(rebuild_err)}", filename=file.filename)
        
        return UploadResponse(status="success", message="文件上传成功，索引已更新" if rebuild else "文件上传成功", filename=file.filename)
    except Exception as e:
        logger.error(f"[API] /rag/upload - 错误: {str(e)}")
        return UploadResponse(status="error", message=str(e))


@app.post("/rag/incremental")
async def rag_incremental():
    logger.info("[API] /rag/incremental - 增量更新向量存储")
    try:
        rag_manager.incremental_update()
        return {"status": "success", "message": "增量更新完成"}
    except Exception as e:
        logger.error(f"[API] /rag/incremental - 错误: {str(e)}")
        return {"status": "error", "message": str(e)}


class RAGSettings(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 128
    top_k: int = 5
    parser: str = "docling"
    chunker: str = "chonkie_semantic"
    semantic_threshold: float = 0.5
    enable_ocr: bool = True
    ocr_language: str = "ch+en"


@app.post("/rag/settings")
async def rag_settings(settings: RAGSettings):
    logger.info(f"[API] /rag/settings - 更新设置: {settings}")
    try:
        rag_manager.update_config(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            parser=settings.parser,
            chunker=settings.chunker,
            semantic_threshold=settings.semantic_threshold,
            enable_ocr=settings.enable_ocr,
            ocr_language=settings.ocr_language,
        )
        meta = get_rag_meta()
        meta["top_k"] = settings.top_k
        save_rag_meta(meta)
        return {"status": "success", "message": "设置更新成功"}
    except Exception as e:
        logger.error(f"[API] /rag/settings - 错误: {str(e)}")
        return {"status": "error", "message": str(e)}


@app.get("/rag/settings")
async def rag_get_settings():
    logger.info("[API] /rag/settings - 获取设置")
    try:
        config = rag_manager.get_config()
        meta = get_rag_meta()
        return {
            "chunk_size": config.get("chunk_size", 512),
            "chunk_overlap": config.get("chunk_overlap", 128),
            "top_k": meta.get("top_k", 5),
            "parser": config.get("parser", "docling"),
            "chunker": config.get("chunker", "chonkie_semantic"),
            "semantic_threshold": config.get("semantic_threshold", 0.5),
            "enable_ocr": config.get("enable_ocr", True),
            "ocr_language": config.get("ocr_language", "ch+en"),
            "docling_available": config.get("docling_available", False),
            "chonkie_available": config.get("chonkie_available", False),
            "mineru_available": config.get("mineru_available", False),
        }
    except Exception as e:
        logger.error(f"[API] /rag/settings - 错误: {str(e)}")
        return {
            "chunk_size": 512,
            "chunk_overlap": 128,
            "top_k": 5,
            "parser": "docling",
            "chunker": "chonkie_semantic",
            "semantic_threshold": 0.5,
            "enable_ocr": True,
            "ocr_language": "ch+en",
            "docling_available": False,
            "chonkie_available": False,
            "mineru_available": False,
        }


@app.get("/rag/files")
async def rag_files():
    logger.info("[API] /rag/files - 获取文件列表")
    try:
        files = list_data_files()
        return {"files": files}
    except Exception as e:
        logger.error(f"[API] /rag/files - 错误: {str(e)}")
        return {"files": []}


@app.get("/history")
async def get_history():
    logger.info("[API] /history - 获取历史数据")
    with open("datas.json", "r", encoding="utf-8") as f:
        history = json.load(f)
    logger.info(f"[API] /history - 数据: {history}")
    return history


# ==================== SSH Agent API ====================

from agent.ssh_agent import init_ssh_agent, get_ssh_agent
from agent.solver_agent import ReActSolverAgent, Question, QuestionType, QuestionDifficulty, AgentStatus, SolutionResult

ssh_agent_instance = None

logger.info("初始化 SSH Agent")
ssh_agent_instance = init_ssh_agent()
logger.info("SSH Agent 初始化完成")

logger.info("初始化 ReAct Solver Agent")
solver_agent = ReActSolverAgent()
solver_agent.initialize(
    ssh_agent=ssh_agent_instance,
    rag_manager=rag_manager,
    llm_client=llm,
)
logger.info("ReAct Solver Agent 初始化完成")


class SSHExecuteRequest(BaseModel):
    command: str
    timeout: Optional[int] = None
    skip_validation: bool = False


class SSHBatchExecuteRequest(BaseModel):
    commands: List[str]
    timeout: Optional[int] = None


class SSHResponse(BaseModel):
    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int = -1
    command: str = ""


@app.post("/ssh/execute", response_model=SSHResponse)
async def ssh_execute(request: SSHExecuteRequest):
    logger.info(f"[API] /ssh/execute - 执行命令: {request.command}")
    try:
        result = ssh_agent_instance.execute(
            command=request.command,
            timeout=request.timeout,
            skip_validation=request.skip_validation,
        )
        logger.info(f"[API] /ssh/execute - 执行完成: exit_code={result.get('exit_code', -1)}")
        return SSHResponse(**result)
    except Exception as e:
        logger.error(f"[API] /ssh/execute - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        return SSHResponse(
            success=False,
            stderr=f"执行异常: {str(e)}",
            command=request.command,
        )


@app.post("/ssh/batch", response_model=List[SSHResponse])
async def ssh_batch_execute(request: SSHBatchExecuteRequest):
    logger.info(f"[API] /ssh/batch - 批量执行 {len(request.commands)} 条命令")
    try:
        results = ssh_agent_instance.execute_batch(
            commands=request.commands,
            timeout=request.timeout,
        )
        return [SSHResponse(**r) for r in results]
    except Exception as e:
        logger.error(f"[API] /ssh/batch - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        return [SSHResponse(success=False, stderr=f"批量执行异常: {str(e)}")]


@app.post("/ssh/connect")
async def ssh_connect():
    logger.info("[API] /ssh/connect - 建立SSH连接")
    try:
        result = ssh_agent_instance.connect()
        logger.info(f"[API] /ssh/connect - 结果: {result['message']}")
        return result
    except Exception as e:
        logger.error(f"[API] /ssh/connect - 错误: {str(e)}")
        return {"success": False, "message": f"连接异常: {str(e)}"}


@app.post("/ssh/disconnect")
async def ssh_disconnect():
    logger.info("[API] /ssh/disconnect - 断开SSH连接")
    try:
        result = ssh_agent_instance.disconnect()
        return result
    except Exception as e:
        logger.error(f"[API] /ssh/disconnect - 错误: {str(e)}")
        return {"success": False, "message": f"断开异常: {str(e)}"}


@app.get("/ssh/status")
async def ssh_status():
    logger.info("[API] /ssh/status - 获取SSH状态")
    try:
        return ssh_agent_instance.get_status()
    except Exception as e:
        logger.error(f"[API] /ssh/status - 错误: {str(e)}")
        return {"connected": False, "error": str(e)}


@app.post("/ssh/test")
async def ssh_test():
    logger.info("[API] /ssh/test - 测试SSH连接")
    try:
        result = ssh_agent_instance.test_connection()
        return result
    except Exception as e:
        logger.error(f"[API] /ssh/test - 错误: {str(e)}")
        return {"success": False, "message": f"测试异常: {str(e)}"}


@app.get("/ssh/history")
async def ssh_history(limit: int = 20):
    logger.info(f"[API] /ssh/history - 获取命令历史 (limit={limit})")
    if not ssh_agent_instance:
        return {"error": "当前执行模式不是 SSH，无法获取历史记录"}
    try:
        return ssh_agent_instance.get_command_history(limit=limit)
    except Exception as e:
        logger.error(f"[API] /ssh/history - 错误: {str(e)}")
        return []


# ==================== Docker Sandbox API ====================


# ==================== Solver Agent API ====================

class SolveRequest(BaseModel):
    title: str
    content: str
    type: str = "misc"
    difficulty: str = "medium"
    tags: List[str] = []
    files: Optional[List[str]] = None


class ContinueRequest(BaseModel):
    user_message: Optional[str] = None
    uploaded_files: List[str] = []


class SolveResponse(BaseModel):
    task_id: str
    status: str
    agent_status: str = "idle"
    current_status_text: str = ""
    steps: List[Dict] = []
    final_answer: Optional[str] = None
    confidence: float = 0.0
    summary: Optional[str] = None
    task_folder: Optional[str] = None
    created_at: Optional[float] = None
    updated_at: Optional[float] = None
    error: Optional[str] = None
    verified: bool = False
    pending_command: Optional[str] = None
    pending_command_reason: Optional[str] = None
    user_input_question: Optional[str] = None
    compaction_count: int = 0
    total_llm_calls: int = 0
    total_llm_time: float = 0.0
    total_tool_time: float = 0.0
    title: Optional[str] = None
    content: Optional[str] = None
    flag_correct: Optional[bool] = None


@app.post("/api/solve/prepare", response_model=SolveResponse)
async def prepare_solve_task(request: SolveRequest):
    logger.info(f"[API] /api/solve/prepare - 预创建解题任务: {request.title}")
    try:
        ssh_status = ssh_agent_instance.get_status()
        if not ssh_status.get("connected", False):
            connect_result = ssh_agent_instance.execute("echo 'SSH连接测试'")
            if not connect_result.get("success", False):
                return SolveResponse(
                    task_id=f"task_{datetime.now().timestamp()}",
                    status="failed",
                    agent_status="failed",
                    current_status_text="SSH连接失败",
                    error="SSH连接失败，请检查SSH配置"
                )

        question = Question(
            id=f"task_{datetime.now().timestamp()}",
            title=request.title,
            content=request.content,
            type=QuestionType(request.type),
            difficulty=QuestionDifficulty(request.difficulty),
            tags=request.tags,
            attachments=request.files or []
        )

        task_id = question.id
        task_folder = f"/tmp/ctf_task_{task_id.replace('task_', '')}"

        mkdir_result = ssh_agent_instance.execute(f"mkdir -p {task_folder}")
        if not mkdir_result.get("success", False):
            return SolveResponse(
                task_id=task_id,
                status="failed",
                error=f"创建远程目录失败: {mkdir_result.get('stderr', '未知错误')}"
            )

        solver_agent.task_status[task_id] = SolutionResult(
            question_id=task_id,
            title=question.title,
            content=question.content,
            status="preparing",
            agent_status=AgentStatus.IDLE,
            current_status_text="等待上传文件",
            created_at=datetime.now().timestamp(),
            updated_at=datetime.now().timestamp(),
            task_folder=task_folder,
            question_type=request.type,
            question_difficulty=request.difficulty
        )
        solver_agent._save_tasks()

        logger.info(f"[API] /api/solve/prepare - 任务预创建成功: {task_id}, 目录: {task_folder}")

        return SolveResponse(
            task_id=task_id,
            status="preparing",
            agent_status="idle",
            current_status_text="等待上传文件",
            created_at=datetime.now().timestamp(),
            task_folder=task_folder,
            title=request.title,
            content=request.content
        )
    except Exception as e:
        logger.error(f"[API] /api/solve/prepare - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        return SolveResponse(
            task_id=f"task_{datetime.now().timestamp()}",
            status="failed",
            error=f"预创建失败: {str(e)}"
        )


@app.get("/api/solve/{task_id}/ls")
async def list_task_files(task_id: str):
    logger.info(f"[API] /api/solve/{task_id}/ls - 列出任务目录文件")
    try:
        task_info = solver_agent.get_task_status(task_id)
        if not task_info or not task_info.task_folder:
            return {"success": False, "message": "任务不存在或文件夹未创建"}

        if not ssh_agent_instance:
            return {"success": False, "message": "SSH执行器未配置"}
        result = ssh_agent_instance.execute(f"ls -la {task_info.task_folder}/")
        if result.get("success", False):
            return {
                "success": True,
                "task_folder": task_info.task_folder,
                "output": result.get("stdout", ""),
                "files": [line for line in result.get("stdout", "").split("\n") if line.strip() and not line.startswith("total")]
            }
        else:
            return {"success": False, "message": result.get("stderr", "ls命令执行失败")}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/ls - 错误: {str(e)}")
        return {"success": False, "message": str(e)}


@app.post("/api/solve/{task_id}/start")
async def start_solve_task(task_id: str):
    logger.info(f"[API] /api/solve/{task_id}/start - 启动解题")
    try:
        task_info = solver_agent.get_task_status(task_id)
        if not task_info:
            return {"success": False, "message": "任务不存在"}

        if task_info.status not in ("preparing", "paused"):
            return {"success": False, "message": f"任务状态为 {task_info.status}，无法启动（仅支持 preparing/paused 状态）"}

        ssh_status = ssh_agent_instance.get_status() if ssh_agent_instance else {}
        if not ssh_status.get("connected", False):
            return {"success": False, "message": "SSH未连接"}

        question = Question(
            id=task_id,
            title=task_info.title or "",
            content=task_info.content or "",
            type=QuestionType(task_info.question_type) if task_info.question_type else QuestionType.MISC,
            difficulty=QuestionDifficulty(task_info.question_difficulty) if task_info.question_difficulty else QuestionDifficulty.MEDIUM
        )

        task_info.status = "running"
        task_info.agent_status = AgentStatus.INITIALIZING
        task_info.current_status_text = "正在启动解题..."
        task_info.updated_at = datetime.now().timestamp()
        solver_agent._save_tasks()

        import asyncio
        async def _run_solve():
            try:
                await solver_agent.solve(question)
            except Exception as e:
                logger.error(f"[API] 后台解题失败: {e}")
                import traceback
                logger.error(traceback.format_exc())
                task_info = solver_agent.get_task_status(task_id)
                if task_info and task_info.status == "running":
                    task_info.status = "failed"
                    task_info.error = f"后台任务异常: {str(e)}"
                    task_info.agent_status = AgentStatus.FAILED
                    task_info.current_status_text = f"任务失败: {str(e)[:50]}"
                    solver_agent._save_tasks()

        asyncio.create_task(_run_solve())

        return {"success": True, "task_id": task_id, "message": "解题已启动"}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/start - 错误: {str(e)}")
        return {"success": False, "message": str(e)}


@app.post("/api/solve", response_model=SolveResponse)
async def solve_question(request: SolveRequest):
    logger.info(f"[API] /api/solve - 收到解题请求: {request.title}")
    try:
        ssh_status = ssh_agent_instance.get_status()
        if not ssh_status.get("connected", False):
            logger.warning("[API] /api/solve - SSH未连接，尝试自动连接...")
            connect_result = ssh_agent_instance.execute("echo 'SSH连接测试'")
            if not connect_result.get("success", False):
                logger.error("[API] /api/solve - SSH自动连接失败")
                return SolveResponse(
                    task_id=f"task_{datetime.now().timestamp()}",
                    status="failed",
                    agent_status="failed",
                    current_status_text="SSH连接失败，请检查SSH配置",
                    error="SSH连接失败，请检查SSH配置"
                )
            logger.info("[API] /api/solve - SSH自动连接成功")
            
        question = Question(
            id=f"task_{datetime.now().timestamp()}",
            title=request.title,
            content=request.content,
            type=QuestionType(request.type),
            difficulty=QuestionDifficulty(request.difficulty),
            tags=request.tags,
            attachments=request.files or []
        )
        
        import asyncio
        task_id = question.id
        
        # 预先计算任务文件夹路径，以便前端可以立即上传文件
        task_folder = f"/tmp/ctf_task_{task_id.replace('task_', '')}"
        
        solver_agent.task_status[task_id] = SolutionResult(
            question_id=task_id,
            title=question.title,
            content=question.content,
            status="running",
            agent_status=AgentStatus.INITIALIZING,
            current_status_text="任务正在初始化",
            created_at=datetime.now().timestamp(),
            updated_at=datetime.now().timestamp(),
            task_folder=task_folder
        )
        solver_agent._save_tasks()
        
        async def _run_solve():
            try:
                # 等待2秒，给文件上传留出时间
                logger.info(f"[API] /api/solve - 等待2秒，给文件上传留出时间...")
                await asyncio.sleep(2)
                logger.info(f"[API] /api/solve - 开始解题...")
                await solver_agent.solve(question)
            except Exception as e:
                logger.error(f"[API] 后台解题失败: {e}")
                import traceback
                logger.error(traceback.format_exc())
                task_info = solver_agent.get_task_status(task_id)
                if task_info and task_info.status == "running":
                    task_info.status = "failed"
                    task_info.error = f"后台任务异常: {str(e)}"
                    task_info.agent_status = AgentStatus.FAILED
                    task_info.current_status_text = f"任务失败: {str(e)[:50]}"
                    solver_agent._save_tasks()
        
        asyncio.create_task(_run_solve())
        
        return SolveResponse(
            task_id=task_id,
            status="running",
            agent_status="initializing",
            current_status_text="任务正在初始化",
            created_at=datetime.now().timestamp(),
            task_folder=task_folder
        )
    except Exception as e:
        logger.error(f"[API] /api/solve - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        return SolveResponse(
            task_id=f"task_{datetime.now().timestamp()}",
            status="failed",
            error=f"解题失败: {str(e)}"
        )


@app.get("/api/solve/{task_id}", response_model=SolveResponse)
async def get_solve_status(task_id: str):
    logger.info(f"[API] /api/solve/{task_id} - 获取解题状态")
    try:
        result = solver_agent.get_task_status(task_id)
        if not result:
            return SolveResponse(task_id=task_id, status="not_found")
        
        steps_data = []
        for step in result.steps:
            step_dict = {
                "step_id": step.step_id,
                "thought": step.thought,
                "action": step.action,
                "action_input": step.action_input,
                "observation": step.observation,
                "status": step.status,
                "timestamp": step.timestamp,
                "time_start": step.time_start,
                "time_end": step.time_end,
                "truncated": step.truncated,
                "compacted": step.compacted
            }
            steps_data.append(step_dict)
        
        return SolveResponse(
            task_id=result.question_id,
            status=result.status,
            agent_status=result.agent_status.value if hasattr(result.agent_status, 'value') else str(result.agent_status),
            current_status_text=result.current_status_text,
            steps=steps_data,
            final_answer=result.final_answer,
            confidence=result.confidence,
            summary=result.summary,
            task_folder=result.task_folder,
            created_at=result.created_at,
            updated_at=result.updated_at,
            error=result.error,
            verified=result.verified,
            pending_command=result.pending_command,
            pending_command_reason=result.pending_command_reason,
            user_input_question=result.user_input_question,
            compaction_count=result.compaction_count,
            total_llm_calls=result.total_llm_calls,
            total_llm_time=result.total_llm_time,
            total_tool_time=result.total_tool_time,
            title=result.title,
            content=result.content,
            flag_correct=result.flag_correct
        )
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id} - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        return SolveResponse(task_id=task_id, status="error", error=str(e))


@app.get("/api/solve")
async def get_solve_tasks():
    logger.info("[API] /api/solve - 获取任务列表")
    try:
        tasks = solver_agent.get_all_tasks()
        task_list = []
        for task in tasks:
            task_dict = {
                "task_id": task.question_id,
                "status": task.status,
                "agent_status": task.agent_status.value if hasattr(task.agent_status, 'value') else str(task.agent_status),
                "current_status_text": task.current_status_text,
                "final_answer": task.final_answer,
                "task_folder": task.task_folder,
                "created_at": task.created_at,
                "updated_at": task.updated_at,
                "verified": task.verified,
                "title": task.title,
                "content": task.content,
                "flag_correct": task.flag_correct
            }
            task_list.append(task_dict)
        return {"tasks": task_list}
    except Exception as e:
        logger.error(f"[API] /api/solve - 获取任务列表错误: {str(e)}")
        logger.error(traceback.format_exc())
        return {"tasks": []}


@app.delete("/api/solve/{task_id}")
async def delete_solve_task(task_id: str):
    logger.info(f"[API] /api/solve/{task_id} - 删除解题任务")
    try:
        success = await solver_agent.delete_task(task_id)
        return {"success": success, "message": "任务已删除" if success else "任务不存在"}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id} - 删除错误: {str(e)}")
        return {"success": False, "message": str(e)}


@app.post("/api/solve/{task_id}/verify")
async def verify_solve_task(task_id: str):
    logger.info(f"[API] /api/solve/{task_id}/verify - 验证解题任务")
    try:
        success = solver_agent.verify_task(task_id)
        return {"success": success, "message": "任务已验证" if success else "任务不存在"}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/verify - 验证错误: {str(e)}")
        return {"success": False, "message": str(e)}


@app.post("/api/solve/{task_id}/flag")
async def mark_flag_correct(task_id: str, request: Request):
    logger.info(f"[API] /api/solve/{task_id}/flag - 标记flag正确性")
    try:
        body = await request.json()
        task_info = solver_agent.get_task_status(task_id)
        if not task_info:
            return {"success": False, "message": "任务不存在"}
        
        correct = body.get("correct", None)
        if correct is None:
            task_info.flag_correct = None
        else:
            task_info.flag_correct = bool(correct)
        
        solver_agent._save_tasks()
        logger.info(f"[API] /api/solve/{task_id}/flag - 标记为: {task_info.flag_correct}")
        return {"success": True, "flag_correct": task_info.flag_correct}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/flag - 标记错误: {str(e)}")
        return {"success": False, "message": str(e)}


@app.get("/api/solve/{task_id}/export")
async def export_solve_task(task_id: str):
    logger.info(f"[API] /api/solve/{task_id}/export - 导出解题任务")
    try:
        filepath = solver_agent.export_task(task_id)
        if filepath:
            return FileResponse(
                path=filepath,
                filename=os.path.basename(filepath),
                media_type="text/markdown"
            )
        else:
            return {"success": False, "message": "任务不存在或导出失败"}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/export - 导出错误: {str(e)}")
        return {"success": False, "message": str(e)}


@app.post("/api/solve/{task_id}/stop")
async def stop_solve_task(task_id: str):
    logger.info(f"[API] /api/solve/{task_id}/stop - 停止解题任务")
    try:
        task_info = solver_agent.get_task_status(task_id)
        if not task_info:
            return {"success": False, "message": "任务不存在"}
        
        if task_info.status not in ("running", "waiting_confirmation", "waiting_user_input"):
            return {"success": False, "message": f"任务状态为 {task_info.status}，无法停止"}
        
        task_info.status = "failed"
        task_info.error = "用户手动停止任务"
        task_info.agent_status = AgentStatus.FAILED
        task_info.current_status_text = "任务已被用户停止"
        solver_agent._save_tasks()
        
        logger.info(f"[API] /api/solve/{task_id}/stop - 任务已停止")
        return {"success": True, "message": "任务已停止"}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/stop - 停止错误: {str(e)}")
        return {"success": False, "message": str(e)}


@app.post("/api/solve/{task_id}/continue")
async def continue_solve_task(task_id: str, request: ContinueRequest = None):
    logger.info(f"[API] /api/solve/{task_id}/continue - 继续解题任务")
    try:
        task_info = solver_agent.get_task_status(task_id)
        if not task_info:
            return {"success": False, "message": "任务不存在"}

        if task_info.status not in ("paused", "failed", "completed"):
            return {"success": False, "message": f"任务状态为 {task_info.status}，无法继续（仅支持 paused/failed/completed 状态）"}

        user_message = request.user_message if request else None
        uploaded_files = request.uploaded_files if request else []

        async def _run_continue():
            try:
                await solver_agent.continue_task(task_id, user_message, uploaded_files)
            except Exception as e:
                logger.error(f"[API] 后台继续任务失败: {e}")
                import traceback
                logger.error(traceback.format_exc())
                task_info = solver_agent.get_task_status(task_id)
                if task_info and task_info.status == "running":
                    task_info.status = "failed"
                    task_info.error = f"后台继续任务异常: {str(e)}"
                    task_info.agent_status = AgentStatus.FAILED
                    task_info.current_status_text = f"任务失败: {str(e)[:50]}"
                    solver_agent._save_tasks()

        import asyncio
        asyncio.create_task(_run_continue())

        return {"success": True, "task_id": task_id, "message": "任务继续中"}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/continue - 继续任务错误: {str(e)}")
        return {"success": False, "message": str(e)}


class ConfirmRequest(BaseModel):
    approved: bool = False


@app.post("/api/solve/{task_id}/confirm")
async def confirm_solve_command(task_id: str, request: ConfirmRequest):
    logger.info(f"[API] /api/solve/{task_id}/confirm - 用户确认命令: approved={request.approved}")
    try:
        success = solver_agent.confirm_command(task_id, request.approved)
        if success:
            return {"success": True, "message": "已同意执行" if request.approved else "已拒绝执行"}
        else:
            return {"success": False, "message": "当前没有待确认的命令"}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/confirm - 错误: {str(e)}")
        return {"success": False, "message": str(e)}


class UserInputRequest(BaseModel):
    user_input: str = ""


@app.post("/api/solve/{task_id}/user_input")
async def provide_user_input(task_id: str, request: UserInputRequest):
    logger.info(f"[API] /api/solve/{task_id}/user_input - 用户提供输入")
    try:
        success = solver_agent.provide_user_input(task_id, request.user_input)
        if success:
            return {"success": True, "message": "用户输入已提交"}
        else:
            return {"success": False, "message": "当前没有等待用户输入的问题"}
    except Exception as e:
        logger.error(f"[API] /api/solve/{task_id}/user_input - 错误: {str(e)}")
        return {"success": False, "message": str(e)}

@app.post("/api/solve/upload")
async def upload_file(task_id: str, file: UploadFile = File(...)):
    logger.info(f"[API] /api/solve/upload - 收到文件上传请求, 任务ID: {task_id}, 文件名: {file.filename}")
    try:
        task_info = solver_agent.get_task_status(task_id)
        if not task_info or not task_info.task_folder:
            return {"success": False, "message": "任务不存在或文件夹未创建"}

        content = await file.read()
        logger.info(f"[API] /api/solve/upload - 文件大小: {len(content)} bytes")

        remote_path = f"{task_info.task_folder}/{file.filename}"

        if not ssh_agent_instance:
            return {"success": False, "message": "SSH执行器未配置"}
        result = ssh_agent_instance.upload_file(content, remote_path)
        if result.get("success", False):
            logger.info(f"[API] /api/solve/upload - SFTP上传成功: {remote_path}")
            return {"success": True, "message": f"文件 {file.filename} 上传成功", "filename": file.filename}
        else:
            logger.error(f"[API] /api/solve/upload - SFTP上传失败: {result.get('message', '')}")
            return {"success": False, "message": result.get("message", "上传失败")}
    except Exception as e:
        logger.error(f"[API] /api/solve/upload - 上传失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return {"success": False, "message": str(e)}


@app.post("/api/solve/set_mcp")
async def set_mcp_executor(mcp_config: Dict):
    logger.info("[API] /api/solve/set_mcp - 配置MCP执行器")
    try:
        class MCPExecutor:
            def __init__(self, config):
                self.config = config
            
            async def run(self, command, **kwargs):
                return f"MCP命令执行预留接口: {command}"
        
        solver_agent.set_mcp_executor(MCPExecutor(mcp_config))
        return {"success": True, "message": "MCP执行器已配置"}
    except Exception as e:
        logger.error(f"[API] /api/solve/set_mcp - 错误: {str(e)}")
        return {"success": False, "message": str(e)}


class ConfigUpdateRequest(BaseModel):
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    llm_temperature: Optional[float] = None
    ssh_host: Optional[str] = None
    ssh_port: Optional[int] = None
    ssh_username: Optional[str] = None
    ssh_password: Optional[str] = None
    ssh_key_path: Optional[str] = None
    ssh_key_password: Optional[str] = None
    ssh_timeout: Optional[int] = None

@app.get("/api/config")
async def get_config():
    logger.info("[API] /api/config - 获取系统配置")
    try:
        ssh_cfg = config.get("ssh_config", {})
        return {
            "success": True,
            "config": {
                "openai_api_key": config.get("openai_api_key", ""),
                "openai_base_url": config.get("openai_base_url", ""),
                "llm_config": config.get("llm_config", {}),
                "ssh_config": {
                    "host": ssh_cfg.get("host", ""),
                    "port": ssh_cfg.get("port", 22),
                    "username": ssh_cfg.get("username", ""),
                    "has_password": bool(ssh_cfg.get("password", "")),
                    "key_path": ssh_cfg.get("key_path", ""),
                    "has_key_password": bool(ssh_cfg.get("key_password", "")),
                    "timeout": ssh_cfg.get("timeout", 30)
                }
            }
        }
    except Exception as e:
        logger.error(f"[API] /api/config - 错误: {str(e)}")
        return {"success": False, "message": str(e)}

@app.post("/api/config")
async def update_config(request: ConfigUpdateRequest):
    logger.info("[API] /api/config - 更新系统配置")
    global config, llm
    try:
        if request.openai_api_key is not None:
            config["openai_api_key"] = request.openai_api_key
            os.environ["OPENAI_API_KEY"] = request.openai_api_key
        if request.openai_base_url is not None:
            config["openai_base_url"] = request.openai_base_url
            os.environ["OPENAI_BASE_URL"] = request.openai_base_url
        if request.llm_model is not None:
            config["llm_config"]["model"] = request.llm_model
        if request.llm_temperature is not None:
            config["llm_config"]["temperature"] = request.llm_temperature
        
        if request.ssh_host is not None:
            config["ssh_config"]["host"] = request.ssh_host
        if request.ssh_port is not None:
            config["ssh_config"]["port"] = request.ssh_port
        if request.ssh_username is not None:
            config["ssh_config"]["username"] = request.ssh_username
        if request.ssh_password is not None and request.ssh_password != "":
            config["ssh_config"]["password"] = request.ssh_password
        if request.ssh_key_path is not None:
            config["ssh_config"]["key_path"] = request.ssh_key_path
        if request.ssh_key_password is not None and request.ssh_key_password != "":
            config["ssh_config"]["key_password"] = request.ssh_key_password
        if request.ssh_timeout is not None:
            config["ssh_config"]["timeout"] = request.ssh_timeout

        with open("Agent_Config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        logger.info("[API] /api/config - 配置已保存到文件")
        
        try:
            llm = ChatOpenAI(
                **config["llm_config"],
                timeout=30,
                max_retries=3
            )
            logger.info("[API] /api/config - LLM 模型已重新初始化")
        except Exception as e:
            logger.warning(f"[API] /api/config - LLM 重新初始化失败: {e}")
        
        return {"success": True, "message": "配置已保存"}
    except Exception as e:
        logger.error(f"[API] /api/config - 错误: {str(e)}")
        logger.error(traceback.format_exc())
        return {"success": False, "message": str(e)}


@app.post("/api/config/test_ssh")
async def test_ssh_connection():
    logger.info("[API] /api/config/test_ssh - 测试SSH连接")
    try:
        from agent.ssh_agent import SSHAgent
        ssh_agent = SSHAgent()
        result = ssh_agent.test_connection()
        if result.get("success"):
            return {"success": True, "message": "SSH连接成功"}
        else:
            return {"success": False, "message": result.get("message", "连接失败")}
    except Exception as e:
        logger.error(f"[API] /api/config/test_ssh - 错误: {str(e)}")
        return {"success": False, "message": str(e)}

@app.post("/api/config/test_llm")
async def test_llm_connection():
    logger.info("[API] /api/config/test_llm - 测试LLM连接")
    try:
        test_llm = ChatOpenAI(
            api_key=config.get("openai_api_key"),
            base_url=config.get("openai_base_url"),
            model=config["llm_config"].get("model", "deepseek-chat"),
            temperature=0.1,
            timeout=10,
            max_retries=1
        )
        response = test_llm.invoke("Say 'OK' if you can hear me.")
        return {"success": True, "message": "LLM连接成功", "response": response.content[:50]}
    except Exception as e:
        logger.error(f"[API] /api/config/test_llm - 错误: {str(e)}")
        return {"success": False, "message": str(e)}


if __name__ == "__main__":
    import uvicorn
    logger.info("启动 Uvicorn 服务器: http://0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
