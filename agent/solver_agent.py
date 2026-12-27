
import asyncio
import json
import logging
import os
import time
import traceback
import re
import hashlib
from typing import List, Optional, Dict, Any, Tuple, TypedDict
from pydantic import BaseModel
from enum import Enum
from langgraph.graph import StateGraph, END

logger = logging.getLogger("Solver_Agent")

AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
TASKS_FILE = os.path.join(AGENT_DIR, "tasks.json")
EXPORT_DIR = os.path.join(AGENT_DIR, "exports")
CONTEXT_DIR = os.path.join(os.path.dirname(AGENT_DIR), "data", "context")

os.makedirs(CONTEXT_DIR, exist_ok=True)

MAX_OBSERVATION_LENGTH = 8000
COMPACTION_THRESHOLD_CHARS = 60000
COMPACTION_RESERVE_CHARS = 8000
DOOM_LOOP_THRESHOLD = 3
MAX_STEPS_DEFAULT = 50

class QuestionType(str, Enum):
    WEB = "web"
    CRYPTO = "crypto"
    REVERSE = "reverse"
    PWN = "pwn"
    MISC = "misc"

class QuestionDifficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"

class AgentStatus(str, Enum):
    IDLE = "idle"
    INITIALIZING = "initializing"
    THINKING = "thinking"
    PLANNING = "planning"
    EXECUTING_COMMAND = "executing_command"
    READING_FILE = "reading_file"
    EDITING_FILE = "editing_file"
    SEARCHING_RAG = "searching_rag"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING_CONFIRMATION = "waiting_confirmation"
    WAITING_USER_INPUT = "waiting_user_input"

class Question(BaseModel):
    id: str
    title: str
    content: str
    type: QuestionType
    difficulty: QuestionDifficulty
    tags: List[str] = []
    attachments: List[str] = []

class ReActStep(BaseModel):
    step_id: int
    thought: str
    action: str
    action_input: Dict[str, Any]
    observation: Optional[str] = None
    status: str = "pending"
    timestamp: float = 0.0
    time_start: Optional[float] = None
    time_end: Optional[float] = None
    truncated: bool = False
    compacted: bool = False

class SolutionResult(BaseModel):
    question_id: str
    status: str = "running"
    agent_status: AgentStatus = AgentStatus.IDLE
    current_status_text: str = ""
    steps: List[ReActStep] = []
    final_answer: Optional[str] = None
    confidence: float = 0.0
    summary: Optional[str] = None
    task_folder: Optional[str] = None
    created_at: float = 0.0
    updated_at: float = 0.0
    error: Optional[str] = None
    verified: bool = False
    verified_at: Optional[float] = None
    flag_correct: Optional[bool] = None
    title: Optional[str] = None
    content: Optional[str] = None
    pending_command: Optional[str] = None
    pending_command_reason: Optional[str] = None
    user_input_question: Optional[str] = None
    compaction_count: int = 0
    total_llm_calls: int = 0
    total_llm_time: float = 0.0
    total_tool_time: float = 0.0
    question_type: str = "misc"
    question_difficulty: str = "medium"

from agent.cmd_execute_agent_ssh import CmdExecuteAgentSSH
from agent.readfile_agent_ssh import ReadFileAgentSSH
from agent.editfile_agent_ssh import EditFileAgentSSH

class ReActState(TypedDict):
    step_count: int
    max_steps: int
    conversation_history: List[str]
    system_prompt: str
    task_folder: str
    thought: str
    action: str
    action_input: Dict[str, Any]
    observation: str
    finished: bool
    final_answer: str
    confidence: float
    parse_fail_count: int
    max_parse_fails: int
    error: str
    ssh_lost: bool
    doom_loop: bool
    skip_act: bool
    needs_user_input: bool
    user_input_question: str


class ReActSolverAgent:
    def __init__(self):
        self.ssh_agent = None
        self.rag_manager = None
        self.llm_client = None
        self.task_status = {}
        self._pending_confirmations: Dict[str, asyncio.Event] = {}
        self._confirmation_results: Dict[str, bool] = {}
        self._pending_user_inputs: Dict[str, asyncio.Event] = {}
        self._user_input_results: Dict[str, str] = {}
        self._load_tasks()
        
    def _load_tasks(self):
        if os.path.exists(TASKS_FILE):
            try:
                with open(TASKS_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for task_data in data:
                        result = SolutionResult(**task_data)
                        self.task_status[result.question_id] = result
                logger.info(f"已加载 {len(self.task_status)} 个任务")
                
                recovered = 0
                for task_id, task in self.task_status.items():
                    if task.status in ("running", "waiting_confirmation", "waiting_user_input"):
                        task.status = "failed"
                        task.error = (task.error or "") + " [服务器重启，任务中断]"
                        task.agent_status = AgentStatus.FAILED
                        task.current_status_text = "服务器重启，任务已中断"
                        recovered += 1
                if recovered > 0:
                    self._save_tasks()
                    logger.info(f"已恢复 {recovered} 个卡住的任务状态为failed")
            except Exception as e:
                logger.error(f"加载任务失败: {e}")
        else:
            logger.info("未找到任务文件，开始创建新任务")
            
    def _save_tasks(self):
        try:
            tasks_data = [task.dict() for task in self.task_status.values()]
            with open(TASKS_FILE, 'w', encoding='utf-8') as f:
                json.dump(tasks_data, f, ensure_ascii=False, indent=2)
            logger.info(f"已保存 {len(self.task_status)} 个任务")
        except Exception as e:
            logger.error(f"保存任务失败: {e}")
        
    def initialize(self, ssh_agent=None, rag_manager=None, llm_client=None):
        self.ssh_agent = ssh_agent
        self.rag_manager = rag_manager
        self.llm_client = llm_client
        logger.info("ReAct Solver Agent 初始化完成")
    
    def _get_context_file(self, task_id: str) -> str:
        """获取任务上下文文件路径"""
        # 移除 task_ 前缀，使用安全的文件名
        safe_task_id = task_id.replace('task_', '').replace('.', '_')
        return os.path.join(CONTEXT_DIR, f"{safe_task_id}_context.txt")
    
    def _save_context(self, task_id: str, context: str):
        """保存任务上下文到文件"""
        try:
            context_file = self._get_context_file(task_id)
            with open(context_file, 'a', encoding='utf-8') as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {context}\n")
            logger.info(f"上下文已保存到: {context_file}")
        except Exception as e:
            logger.error(f"保存上下文失败: {e}")
    
    def _load_context(self, task_id: str) -> str:
        try:
            context_file = self._get_context_file(task_id)
            if os.path.exists(context_file):
                with open(context_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                logger.info(f"已从 {context_file} 加载上下文，共 {len(content)} 字符")
                return content
            else:
                logger.info(f"未找到上下文文件: {context_file}")
                return ""
        except Exception as e:
            logger.error(f"加载上下文失败: {e}")
            return ""

    def _truncate_observation(self, observation: str, max_length: int = MAX_OBSERVATION_LENGTH) -> Tuple[str, bool]:
        if not observation or len(observation) <= max_length:
            return observation, False

        tail_budget = max_length // 3
        head_budget = max_length - tail_budget - 50

        head = observation[:head_budget]
        tail = observation[-tail_budget:]
        truncated = f"{head}\n\n... [输出已截断，原始长度: {len(observation)} 字符] ...\n\n{tail}"
        return truncated, True

    def _estimate_context_length(self, conversation_history: List[str], system_prompt: str) -> int:
        total = len(system_prompt)
        for entry in conversation_history:
            total += len(entry)
        return total

    async def _compact_context(self, task_id: str, conversation_history: List[str], system_prompt: str, question: Question) -> List[str]:
        if task_id not in self.task_status:
            return conversation_history

        result = self.task_status[task_id]
        result.compaction_count += 1
        compaction_num = result.compaction_count

        logger.info(f"任务 {task_id} 开始第 {compaction_num} 次上下文压缩")

        self._update_status(task_id, AgentStatus.THINKING, f"正在压缩上下文(第{compaction_num}次)...")

        steps_summary_parts = []
        for entry in conversation_history:
            if entry.startswith("Step "):
                steps_summary_parts.append(entry)

        if not steps_summary_parts:
            return conversation_history

        compaction_prompt = f"""请为以下CTF解题对话历史生成一份详细的摘要，以便另一个agent可以继续工作。

题目: {question.title}
类型: {question.type.value}
描述: {question.content}

请按以下模板生成摘要：
---
## 目标
[用户/agent正在尝试完成什么目标？]

## 已发现的关键信息
[在对话过程中发现了哪些对后续agent有用的重要信息？]

## 已完成的工作
[哪些工作已经完成？哪些还在进行中？哪些尚未开始？]

## 相关文件/目录
[列出所有已读取、编辑或创建的相关文件路径]

## 当前状态
[agent当前正在做什么？下一步应该做什么？]

## 已提交的答案
[如果已经找到flag，记录在这里]
---

请只输出摘要内容，不要调用任何工具。"""

        summary = await self._call_llm(compaction_prompt)

        compacted_history = [
            f"【上下文压缩摘要(第{compaction_num}次)】\n{summary}"
        ]

        recent_entries = conversation_history[-6:] if len(conversation_history) > 6 else []
        for entry in recent_entries:
            if not entry.startswith("Step "):
                compacted_history.append(entry)
            else:
                if entry == conversation_history[-1] or entry == conversation_history[-2] if len(conversation_history) >= 2 else True:
                    compacted_history.append(entry)

        for step in result.steps:
            if step.observation and len(step.observation) > 2000 and not step.compacted:
                step.observation = step.observation[:500] + f"\n... [已压缩，原始长度: {len(step.observation)} 字符] ..."
                step.compacted = True

        self._save_tasks()
        logger.info(f"任务 {task_id} 上下文压缩完成: {len(conversation_history)} 条 -> {len(compacted_history)} 条")
        return compacted_history

    def _detect_doom_loop(self, result: SolutionResult, current_action: str, current_input: Dict[str, Any]) -> bool:
        recent_steps = result.steps[-DOOM_LOOP_THRESHOLD:] if len(result.steps) >= DOOM_LOOP_THRESHOLD else []

        if len(recent_steps) < DOOM_LOOP_THRESHOLD:
            return False

        for step in recent_steps:
            if step.action != current_action:
                return False
            if json.dumps(step.action_input, sort_keys=True) != json.dumps(current_input, sort_keys=True):
                return False

        return True

    def _build_system_prompt(self, task_folder: str, question: Question) -> str:
        environment_section = f"""【执行环境】
- 工作目录: {task_folder}
- 你已经在SSH服务器上，可以通过execute_command执行命令
- 可以读写工作目录内的任何文件
- 可以检索知识库获得相关信息
- 当前日期: {time.strftime('%Y-%m-%d %H:%M:%S')}"""

        tools_section = """【可用工具】
1. execute_command: 在SSH服务器执行命令，格式: {"command": "命令内容"}
2. read_file: 读取服务器文件，格式: {"file_path": "文件路径"}
3. write_file: 写入服务器文件，格式: {"file_path": "文件路径", "content": "文件内容"}
4. search_rag: 检索知识库，格式: {"query": "搜索关键词"}
5. ask_user: 向用户提问以获取帮助或信息，格式: {"question": "要问用户的问题"}
6. finish: 找到最终答案后调用以提交答案，格式: {"answer": "最终答案", "confidence": 0.0-1.0}
   注意：调用finish后你仍然可以继续与用户交互！finish只是提交答案，不会终止对话。"""

        interaction_section = """【何时使用ask_user】
- 当你遇到无法解决的依赖问题且自动安装失败时
- 当你需要用户提供密码、密钥或其他认证信息时
- 当你遇到歧义，需要用户澄清题目要求时
- 当你的解题思路卡住，需要用户的提示或方向时
- 不要频繁使用ask_user，优先尝试自行解决问题"""

        mission_section = """【核心原则 - 双重使命】
1. 解题使命：尽快解出题目，找到flag并调用finish提交答案
2. 助手使命：提交答案后，你仍然是用户的智能助手，可以：
   - 回答用户关于解题过程的疑问
   - 根据用户要求进行进一步的分析和探索
   - 执行用户要求的额外命令或操作
   - 解释解题思路、技术细节
   - 帮助用户理解涉及的CTF技术知识
3. 当用户在答案提交后发送新消息时，你应该像通用助手一样响应，满足用户的需求"""

        rules_section = """【强制规则 - 禁止空谈！】
1. 你必须立即执行命令来解题，禁止只说不做！
2. 第一步必须执行命令！比如：先执行 'ls -la' 查看目录，'pwd' 查看当前路径
3. 每一步都必须有对应的命令执行或文件操作作为依据
4. 答案必须来自于：命令执行的实际输出、文件内容、或对已知信息的推导
5. 如果你只是分析题目而不执行命令，将被视为无效操作！
6. 附件文件仅在当前工作目录中查找，**绝对禁止**搜索系统其他位置！
7. 如果当前目录中没有找到题目所需的附件文件，立即调用finish告知用户："当前任务目录中没有找到附件文件，请检查是否上传成功或重新上传附件。" 
8. 如果遇到当前系统无法解决的问题，先调用ask_user，获取用户帮助，再继续解决问题。
9. 如果问题依然无法解决，则给予用户 可能的思路（包括：应该找到哪个文件，查看什么内容，点击哪个地方，执行哪个命令，是否需要安装依赖，使用多终端执行命令还是单终端执行命令） 
"""

        file_handling_section = """【文件处理规则 - 必须严格遵守！】
1. 如果遇到.zip文件，**绝对禁止**直接用cat读取！必须先用linux可用的解压命令解压
   - 命令示例: unzip filename.zip
   - 如果有密码保护，尝试常见密码或告知用户需要密码
2. 解压后的文件，先用file命令检测文件类型
   - 命令示例: file filename
3. 对于文本类文件，先用chardet或file命令检测编码
   - 命令示例: python3 -c "import chardet; print(chardet.detect(open('filename', 'rb').read()))"
4. 根据检测到的编码读取文件，避免乱码
   - 示例: python3 -c "with open('filename', 'r', encoding='gbk') as f: print(f.read())"
5. 对于二进制文件，使用xxd、hexdump或strings命令查看内容
   - 命令示例: xxd filename | head -20 或 strings filename | head -20"""

        workflow_section = """【工作流程 - 必须严格遵守】
第一步：立即执行 'ls -la && pwd' 了解当前工作环境
第二步：检查是否有题目所需的附件文件
第三步：如果没有附件，立即调用finish告知用户
第四步：如果有附件，按照【文件处理规则】处理文件
       - .zip文件 → unzip解压 → file检测类型 → 检测编码 → 读取内容
       - 其他文件 → file检测类型 → 检测编码 → 读取内容
第五步：根据题目描述和文件内容，用Python编写解题脚本
第六步：执行脚本来获取结果
第七步：分析执行结果，推导出最终答案
第八步：调用finish提交答案
第九步：提交答案后，等待用户进一步指示，继续作为助手响应用户需求"""

        output_section = """【输出格式要求 - 非常重要！】
你必须、绝对必须只返回JSON格式输出！不要有任何额外文字！
你的响应必须是一个有效的JSON对象，包含thought、action、action_input三个字段。
例如：{"thought": "思考内容", "action": "execute_command", "action_input": {"command": "ls -la"}}
不要包含markdown代码块标记（如```json或```）！
不要包含任何解释性文字！
只输出纯JSON！"""

        question_section = f"""【题目信息】
题目名称: {question.title}
题目类型: {question.type.value}
难度: {question.difficulty.value}
题目描述: {question.content}"""

        return "\n\n".join([
            "你是一位专业的CTF竞赛解题专家，同时也是用户的智能助手。你现在正在处理以下题目：",
            question_section,
            environment_section,
            tools_section,
            interaction_section,
            mission_section,
            rules_section,
            file_handling_section,
            workflow_section,
            output_section,
        ])
        
    def _update_status(self, task_id: str, status: AgentStatus, text: str):
        if task_id in self.task_status:
            self.task_status[task_id].agent_status = status
            self.task_status[task_id].current_status_text = text
            self.task_status[task_id].updated_at = time.time()
            logger.info(f"任务 {task_id} 状态更新: {status.value} - {text}")
            
    async def _initialize_task_environment(self, task_id: str, question: Question):
        task_folder = f"/tmp/ctf_task_{task_id.replace('task_', '')}"
        
        self._update_status(task_id, AgentStatus.INITIALIZING, f"正在创建任务文件夹: {task_folder}")
        
        if self.ssh_agent:
            try:
                cmd_executor = CmdExecuteAgentSSH(self.ssh_agent, task_folder)
                result = await cmd_executor.execute_cmd(f"mkdir -p {task_folder} && ls -la {task_folder}", skip_dir_check=True)
                
                if not result.get("success", False):
                    logger.error(f"创建任务文件夹失败: {result.get('stderr', '未知错误')}")
                    self._update_status(task_id, AgentStatus.FAILED, f"创建任务文件夹失败: {result.get('stderr', '未知错误')}")
                    return task_folder
                    
                logger.info(f"目录创建结果: {result.get('stdout', '')}")
                    
                if question.attachments:
                    for attachment in question.attachments:
                        self._update_status(task_id, AgentStatus.INITIALIZING, f"正在保存附件: {attachment}")
                logger.info(f"任务环境初始化完成: {task_folder}")
                
            except Exception as e:
                logger.error(f"任务环境初始化失败: {e}")
                import traceback
                logger.error(traceback.format_exc())
                
        return task_folder
        
    def _classify_llm_error(self, error: Exception) -> Tuple[str, bool, float]:
        error_str = str(error).lower()
        error_type = type(error).__name__

        if any(kw in error_str for kw in ["rate_limit", "rate limit", "too many requests", "429", "quota", "resource_exhausted"]):
            return "rate_limit", True, 10.0
        if any(kw in error_str for kw in ["overloaded", "503", "502", "500", "server error", "internal server", "service unavailable"]):
            return "server_error", True, 5.0
        if any(kw in error_str for kw in ["timeout", "timed out", "deadline", "connection"]):
            return "timeout", True, 3.0
        if any(kw in error_str for kw in ["context_length", "max_tokens", "token limit", "too many tokens", "context window"]):
            return "context_overflow", False, 0.0
        if any(kw in error_str for kw in ["auth", "unauthorized", "401", "403", "forbidden", "invalid api key", "invalid key"]):
            return "auth_error", False, 0.0
        if any(kw in error_str for kw in ["model_not_found", "model not", "does not exist"]):
            return "model_error", False, 0.0

        return "unknown", True, 2.0

    async def _call_llm(self, prompt: str, max_retries: int = 3) -> str:
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                logger.info(f"===== 正在调用 LLM，提示词长度: {len(prompt)} =====")

                if hasattr(self.llm_client, 'chat'):
                    response = await asyncio.to_thread(self.llm_client.chat, prompt)
                elif hasattr(self.llm_client, 'invoke'):
                    response = await asyncio.to_thread(self.llm_client.invoke, prompt)
                    if hasattr(response, 'content'):
                        response = response.content
                else:
                    logger.error("LLM客户端不支持调用")
                    return "LLM客户端不支持调用"

                logger.info(f"===== LLM 响应长度: {len(response)} =====")
                return response

            except Exception as e:
                last_error = e
                error_category, retryable, base_delay = self._classify_llm_error(e)

                logger.error(f"LLM调用异常(尝试 {attempt + 1}/{max_retries + 1}): [{error_category}] {e}")

                if not retryable or attempt >= max_retries:
                    logger.error(f"LLM调用最终失败: [{error_category}] 不可重试或已达最大重试次数")
                    return f"LLM调用失败: {str(e)}"

                delay = min(base_delay * (2 ** attempt), 60.0)
                logger.info(f"将在 {delay:.1f} 秒后重试(尝试 {attempt + 2}/{max_retries + 1})...")
                await asyncio.sleep(delay)

        return f"LLM调用失败: {str(last_error)}"
            
    async def _search_rag(self, query: str, task_id: str):
        self._update_status(task_id, AgentStatus.SEARCHING_RAG, f"正在检索知识库: {query[:50]}...")
        
        if not self.rag_manager:
            return "RAG未连接"
            
        try:
            if hasattr(self.rag_manager, 'retrieve'):
                results = await asyncio.to_thread(self.rag_manager.retrieve, query, 5)
                if results:
                    formatted = []
                    for i, r in enumerate(results):
                        content = str(r.get("content", str(r)))[:500]
                        source = r.get("source", "unknown")
                        formatted.append(f"【结果{i+1}】来源: {source}\n{content}")
                    return "\n\n".join(formatted)
                return "无相关结果"
        except Exception as e:
            logger.error(f"RAG检索失败: {e}")
            return f"RAG检索失败: {str(e)}"
        return "RAG不可用"
    
    def _parse_json_response(self, response: str) -> Tuple[Optional[dict], bool, str]:
        """
        健壮的JSON解析方法，处理多种格式问题
        
        Args:
            response: LLM响应字符串
            
        Returns:
            Tuple[解析后的JSON对象或None, 是否解析成功, 错误信息]
        """
        if not response or not isinstance(response, str):
            return None, False, "响应为空或不是字符串"
            
        cleaned_response = response.strip()
        
        # 策略1: 移除markdown代码块标记（支持多种格式）
        code_block_patterns = ['```json', '```JSON', '```python', '```']
        for pattern in code_block_patterns:
            if pattern in cleaned_response:
                parts = cleaned_response.split(pattern)
                if len(parts) > 1:
                    cleaned_response = parts[1].strip()
                    break
        
        # 移除结尾的```标记和其他可能的后缀
        for suffix in ['```', '</response>', '</task>', '-->', '---', 'END']:
            if cleaned_response.endswith(suffix):
                cleaned_response = cleaned_response[:-len(suffix)].strip()
        
        # 策略2: 如果响应以非JSON字符开头，尝试找到第一个{
        # 支持Unicode全角大括号
        json_start = cleaned_response.find('{')
        if json_start < 0:
            json_start = cleaned_response.find('｛')  # 全角大括号
        
        if json_start >= 0:
            cleaned_response = cleaned_response[json_start:]
        else:
            # 策略3: 尝试从响应中提取看起来像JSON的部分
            # 查找包含 action 和 thought 的行
            # 尝试匹配 {"action"...} 或 {'action'...} 模式
            json_pattern = r'\{[\s\S]*?\}'
            matches = re.findall(json_pattern, response)
            if matches:
                # 选择最长的匹配（可能包含完整的JSON）
                cleaned_response = max(matches, key=len)
            else:
                return None, False, "无法找到JSON起始标记{"
        
        # 转换全角括号为半角
        cleaned_response = cleaned_response.replace('｛', '{').replace('｝', '}')
        
        # 查找完整的JSON对象（处理嵌套情况）
        json_start = cleaned_response.find('{')
        json_end = cleaned_response.rfind('}')
        
        if json_start < 0 or json_end <= json_start:
            return None, False, "无法找到完整的JSON对象"
        
        json_str = cleaned_response[json_start:json_end+1]
        
        # 尝试修复常见的JSON格式问题
        try:
            # 首先尝试直接解析，不做任何修改
            action_json = json.loads(json_str)
            return action_json, True, "解析成功"
            
        except json.JSONDecodeError as e:
            # 尝试更多修复策略
            error_pos = e.pos
            error_msg = str(e)
            
            # 策略1: 处理完全单引号JSON（所有引号都是单引号）
            # 当整个JSON都使用单引号时，需要特殊处理
            if json_str.count("'") > json_str.count('"'):
                # 先尝试简单的单引号转双引号（适用于字符串值不含单引号的情况）
                json_str_fixed = json_str.replace("'", "\"")
                try:
                    action_json = json.loads(json_str_fixed)
                    return action_json, True, f"修复全单引号JSON后解析成功: {error_msg}"
                except json.JSONDecodeError:
                    pass
            
            # 策略2: 处理单引号问题 - 只替换键名的单引号（如 'key': 或 'key' :）
            # 使用正则表达式只匹配键名模式，避免替换字符串值中的单引号
            json_str_fixed = re.sub(r"('([^']+)')\s*:", r'"\2":', json_str)
            try:
                action_json = json.loads(json_str_fixed)
                return action_json, True, f"修复单引号键名后解析成功: {error_msg}"
            except json.JSONDecodeError:
                pass
            
            # 策略3: 处理末尾逗号问题
            json_str_fixed = re.sub(r',\s*([}\]])', r'\1', json_str)
            try:
                action_json = json.loads(json_str_fixed)
                return action_json, True, f"修复末尾逗号后解析成功: {error_msg}"
            except json.JSONDecodeError:
                pass
            
            # 策略4: 处理换行符问题
            json_str_fixed = json_str.replace('\n', '\\n').replace('\r', '\\r')
            try:
                action_json = json.loads(json_str_fixed)
                return action_json, True, f"修复换行符后解析成功: {error_msg}"
            except json.JSONDecodeError:
                pass
            
            # 策略5: 组合策略2+策略3（单引号键名+末尾逗号）
            json_str_fixed = re.sub(r"('([^']+)')\s*:", r'"\2":', json_str)
            json_str_fixed = re.sub(r',\s*([}\]])', r'\1', json_str_fixed)
            try:
                action_json = json.loads(json_str_fixed)
                return action_json, True, f"修复单引号+末尾逗号后解析成功: {error_msg}"
            except json.JSONDecodeError:
                pass
            
            # 策略6: 组合策略2+策略3+策略4（单引号键名+末尾逗号+换行符）
            json_str_fixed = re.sub(r"('([^']+)')\s*:", r'"\2":', json_str)
            json_str_fixed = re.sub(r',\s*([}\]])', r'\1', json_str_fixed)
            json_str_fixed = json_str_fixed.replace('\n', '\\n').replace('\r', '\\r')
            try:
                action_json = json.loads(json_str_fixed)
                return action_json, True, f"组合修复后解析成功: {error_msg}"
            except json.JSONDecodeError:
                pass
            
            # 策略7: 处理未转义的引号（简单版本）
            json_str_fixed = re.sub(r'(?<!\\)"(?=[^"]*":)', '\\"', json_str)
            try:
                action_json = json.loads(json_str_fixed)
                return action_json, True, f"修复未转义引号后解析成功: {error_msg}"
            except json.JSONDecodeError:
                pass
            
            # 策略8: 策略1+策略3（全单引号+末尾逗号）
            if json_str.count("'") > json_str.count('"'):
                json_str_fixed = json_str.replace("'", "\"")
                json_str_fixed = re.sub(r',\s*([}\]])', r'\1', json_str_fixed)
                try:
                    action_json = json.loads(json_str_fixed)
                    return action_json, True, f"修复全单引号+末尾逗号后解析成功: {error_msg}"
                except json.JSONDecodeError:
                    pass
            
            # 策略9: 尝试使用更宽松的解析器（partial-json）
            try:
                from partial_json import loads as partial_loads
                action_json = partial_loads(json_str)
                # 验证基本结构
                if isinstance(action_json, dict) and 'action' in action_json:
                    return action_json, True, f"使用partial-json解析成功: {error_msg}"
            except ImportError:
                pass
            except Exception:
                pass
            
            return None, False, f"JSON解析失败: {error_msg}"
    
    def _fallback_solve(self, task_folder: str, question: Question):
        """内置解题逻辑，当LLM解析失败时使用"""
        content = question.content
        
        # 检测base64相关题目
        if 'dict:' in content and ('base' in content.lower() or '64' in content.lower()):
            # 提取字典和密文
            import re
            dict_match = re.search(r'dict:\s*(\{.*?\})', content)
            cipher_match = re.search(r'chipertext?\s*:\s*(\S+)', content)
            
            if dict_match and cipher_match:
                dict_str = dict_match.group(1)
                ciphertext = cipher_match.group(1)
                
                # 生成Python脚本
                script = f'''import ast

# 解析字典
dict_map = ast.literal_eval("{dict_str}")
print("字典长度:", len(dict_map))

# 构建反向映射
rev_map = {{v: k for k, v in dict_map.items()}}
print("反向映射构建完成")

ciphertext = "{ciphertext}"
print("密文:", ciphertext)

# 将密文转换为数字序列
nums = []
for c in ciphertext:
    if c in rev_map:
        nums.append(rev_map[c])
    else:
        print(f"警告: 字符 {{c}} 不在映射表中")
        nums.append(0)

print("数字序列长度:", len(nums))

# 转换为二进制
bits = ""
for n in nums:
    bits += format(n, '06b')

print("二进制长度:", len(bits))

# 转换为字节
result_bytes = bytearray()
for i in range(0, len(bits) - 7, 8):
    byte_bits = bits[i:i+8]
    result_bytes.append(int(byte_bits, 2))

print("解码结果:", result_bytes.decode('utf-8', errors='replace'))
'''
                return {
                    "thought": "检测到自定义base64编码题目，生成解码脚本",
                    "action": "write_file",
                    "action_input": {"file_path": f"{task_folder}/solve.py", "content": script}
                }
        
        # 默认：查看目录内容
        return {
            "thought": "内置逻辑：查看目录内容",
            "action": "execute_command",
            "action_input": {"command": "ls -la && pwd"}
        }
        
    def _build_react_graph(self, task_id: str, task_folder: str, question: Question, cmd_executor, read_agent, edit_agent):
        """基于 LangGraph StateGraph 构建 ReAct 解题工作流
        
        返回编译好的 LangGraph 应用，包含 think→act→observe 三个节点和条件路由。
        """
        async def think_node(state: ReActState) -> dict:
            result = self.task_status.get(task_id)
            if not result:
                return {"error": "任务不存在", "finished": True}
            
            # 上下文压缩检查
            if self._estimate_context_length(state["conversation_history"], state["system_prompt"]) > COMPACTION_THRESHOLD_CHARS:
                fallback_question = Question(
                    id=task_id, title=result.title or "", content=result.content or "",
                    type=QuestionType.MISC, difficulty=QuestionDifficulty.MEDIUM
                )
                compacted = await self._compact_context(task_id, state["conversation_history"], state["system_prompt"], fallback_question)
            
            step_count = state["step_count"] + 1
            self._update_status(task_id, AgentStatus.THINKING, f"正在思考第 {step_count} 步")
            
            current_prompt = state["system_prompt"] + "\n\n【对话历史】\n"
            if state["conversation_history"]:
                current_prompt += "\n".join(state["conversation_history"])
            current_prompt += "\n\n请给出下一步操作:"
            
            llm_start = time.time()
            response = await self._call_llm(current_prompt)
            if result:
                result.total_llm_calls += 1
                result.total_llm_time += time.time() - llm_start
            
            action_json, parse_success, parse_error = self._parse_json_response(response)
            parse_fail_count = state["parse_fail_count"]
            skip_act = False
            doom_loop = False
            observation = ""
            
            if not parse_success:
                parse_fail_count += 1
                if parse_fail_count >= state.get("max_parse_fails", 5):
                    logger.warning("连续解析失败达到上限，切换到内置解题逻辑")
                    action_json = self._fallback_solve(task_folder, question)
                    parse_fail_count = 0
                else:
                    delay = min(2 ** parse_fail_count * 0.1, 5.0)
                    logger.info(f"指数退避等待 {delay:.2f} 秒后重试")
                    await asyncio.sleep(delay)
                    if parse_fail_count <= 2:
                        action_json = {
                            "thought": f"JSON解析失败({parse_fail_count}/5): {parse_error}。重新获取环境信息",
                            "action": "execute_command",
                            "action_input": {"command": "ls -la && pwd"},
                        }
                    else:
                        action_json = {
                            "thought": f"JSON解析失败({parse_fail_count}/5): {parse_error}。检查当前状态",
                            "action": "execute_command",
                            "action_input": {"command": "ls -la && echo '---' && whoami && date"},
                        }
            
            thought = action_json.get("thought", "")
            action = action_json.get("action", "finish")
            action_input = action_json.get("action_input", {})
            
            if self._detect_doom_loop(result, action, action_input):
                logger.warning(f"检测到Doom Loop: 连续{DOOM_LOOP_THRESHOLD}次执行相同操作 {action}")
                doom_loop = True
                skip_act = True
                observation = f"【系统警告】检测到你连续{DOOM_LOOP_THRESHOLD}次执行了完全相同的操作，这可能是死循环。请换一种方式解决问题，或使用ask_user向用户寻求帮助。"
            
            return {
                "step_count": step_count,
                "parse_fail_count": parse_fail_count,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": observation,
                "doom_loop": doom_loop,
                "skip_act": skip_act,
                "error": "",
                "ssh_lost": False,
                "finished": False,
                "final_answer": "",
                "confidence": 0.0,
                "needs_user_input": False,
                "user_input_question": "",
            }
        
        async def act_node(state: ReActState) -> dict:
            result = self.task_status.get(task_id)
            if not result:
                return {"finished": True, "error": "任务不存在"}
            
            self._save_context(task_id, f"Step {state['step_count']}:\nThought: {state['thought']}\nAction: {state['action']}\nAction Input: {json.dumps(state['action_input'])}")
            logger.info(f"步骤 {state['step_count']}: {state['action']}")
            
            observation = ""
            ssh_lost = False
            finished = False
            final_answer = ""
            confidence = 0.0
            needs_user_input = False
            user_input_question = ""
            
            step = ReActStep(
                step_id=state["step_count"], thought=state["thought"],
                action=state["action"], action_input=state["action_input"],
                timestamp=time.time(), time_start=time.time(), status="running"
            )
            result.steps.append(step)
            tool_start = time.time()
            
            if state["action"] == "execute_command":
                command = state["action_input"].get("command", "")
                self._update_status(task_id, AgentStatus.EXECUTING_COMMAND, f"执行命令: {command[:80]}...")
                cmd_result = await cmd_executor.execute_cmd(command)
                
                if cmd_result.get("connection_lost", False):
                    logger.warning("SSH连接丢失，任务暂停")
                    result.status = "paused"; result.error = "SSH连接丢失"
                    self._update_status(task_id, AgentStatus.IDLE, "等待SSH重连...")
                    step.status = "paused"; step.observation = "SSH连接丢失，任务已暂停"
                    self._save_tasks()
                    return {"ssh_lost": True, "finished": True, "observation": "SSH连接丢失"}
                
                if not cmd_result.get("success", False):
                    dep_info = self._detect_dependency_error(command, cmd_result)
                    if dep_info:
                        install_cmd, reason = dep_info
                        self._update_status(task_id, AgentStatus.WAITING_CONFIRMATION, f"等待确认: {reason}")
                        if await self._wait_for_confirmation(task_id, install_cmd, reason):
                            self._update_status(task_id, AgentStatus.EXECUTING_COMMAND, f"安装依赖: {install_cmd[:80]}...")
                            install_result = await cmd_executor.execute_cmd(install_cmd, timeout=120)
                            if install_result.get("success", False):
                                self._update_status(task_id, AgentStatus.EXECUTING_COMMAND, f"重新执行: {command[:80]}...")
                                retry_result = await cmd_executor.execute_cmd(command)
                                observation = f"依赖安装成功，重新执行结果:\n{retry_result.get('stdout','')}\n{retry_result.get('stderr','')}" if retry_result.get("success") else f"依赖安装成功但原始命令仍失败:\n{retry_result.get('stderr','')}"
                            else:
                                observation = f"依赖安装失败:\n{install_result.get('stderr','')}\n原始错误:\n{cmd_result.get('stderr','')}"
                        else:
                            observation = f"命令执行失败(用户拒绝安装依赖):\n{cmd_result.get('stderr','')}\n建议命令: {install_cmd}"
                    else:
                        observation = f"命令执行失败:\n{cmd_result.get('stderr','')}"
                else:
                    observation = f"命令执行成功:\nstdout: {cmd_result.get('stdout','')}\nstderr: {cmd_result.get('stderr','')}"
            
            elif state["action"] == "read_file":
                file_path = state["action_input"].get("file_path", "")
                self._update_status(task_id, AgentStatus.READING_FILE, f"读取文件: {file_path}")
                read_result = await read_agent.read_file(file_path)
                if read_result.get("success"):
                    observation = f"文件类型: {read_result.get('file_type','')}\n编码: {read_result.get('encoding','unknown')}\n文件内容:\n{read_result.get('content','')}"
                    if read_result.get('warning'): observation += f"\n警告: {read_result['warning']}"
                else:
                    observation = f"读取失败: {read_result.get('error','')}"
                    if read_result.get('file_type') == "zip": observation += f"\n提示: 这是一个ZIP文件，请先解压"
                    if read_result.get('suggestion'): observation += f"\n建议命令: {read_result['suggestion']}"
            
            elif state["action"] == "write_file":
                file_path = state["action_input"].get("file_path", "")
                content = state["action_input"].get("content", "")
                self._update_status(task_id, AgentStatus.EDITING_FILE, f"写入文件: {file_path}")
                write_result = await edit_agent.write_file(file_path, content)
                observation = f"文件写入成功: {file_path}" if write_result.get("success") else f"写入失败:\n{write_result.get('error','')}"
            
            elif state["action"] == "search_rag":
                query = state["action_input"].get("query", "")
                observation = await self._search_rag(query, task_id)
            
            elif state["action"] == "ask_user":
                question_text = state["action_input"].get("question", "请提供更多信息以继续解题")
                needs_user_input = True
                user_input_question = question_text
                user_response = await self._wait_for_user_input(task_id, question_text)
                observation = f"用户反馈: {user_response}" if user_response else "用户未提供输入"
            
            elif state["action"] == "finish":
                final_answer = state["action_input"].get("answer", "")
                confidence = state["action_input"].get("confidence", 0.0)
                result.final_answer = final_answer
                result.confidence = confidence
                result.status = "completed"
                step.status = "completed"
                step.observation = f"已提交答案: {final_answer}"
                step.time_end = time.time()
                if final_answer:
                    summary_prompt = f"题目: {result.title}\n已得到答案: {final_answer}\n请总结解题过程"
                    result.summary = await self._call_llm(summary_prompt)
                self._save_tasks()
                self._update_status(task_id, AgentStatus.COMPLETED, "答案已提交")
                finished = True
                observation = f"已提交答案: {final_answer}"
            else:
                observation = f"未知动作: {state['action']}"
            
            observation, was_truncated = self._truncate_observation(observation)
            step.observation = observation
            step.truncated = was_truncated
            step.status = "completed"
            step.time_end = time.time()
            
            return {
                "observation": observation, "ssh_lost": ssh_lost,
                "finished": finished, "final_answer": final_answer,
                "confidence": confidence, "needs_user_input": needs_user_input,
                "user_input_question": user_input_question,
            }
        
        async def observe_node(state: ReActState) -> dict:
            conv_history = list(state["conversation_history"])
            conv_history.append(f"Step {state['step_count']}:\nThought: {state['thought']}\nAction: {state['action']} {state['action_input']}\nObservation: {state['observation']}")
            self._save_context(task_id, conv_history[-1])
            return {"conversation_history": conv_history}
        
        def route_after_think(state: ReActState) -> str:
            if state["doom_loop"] or state["skip_act"]:
                return "observe"
            return "act"
        
        def should_continue(state: ReActState) -> str:
            if state["finished"] or state["ssh_lost"] or state["step_count"] >= state["max_steps"]:
                return "end"
            return "continue"
        
        graph = StateGraph(ReActState)
        graph.add_node("think", think_node)
        graph.add_node("act", act_node)
        graph.add_node("observe", observe_node)
        graph.set_entry_point("think")
        graph.add_conditional_edges("think", route_after_think, {"act": "act", "observe": "observe"})
        graph.add_edge("act", "observe")
        graph.add_conditional_edges("observe", should_continue, {"continue": "think", "end": END})
        graph = graph.compile()
        graph = graph.with_config({"recursion_limit": MAX_STEPS_DEFAULT * 6})
        return graph
    
    async def solve(self, question: Question):
        task_id = question.id

        if task_id in self.task_status and self.task_status[task_id].status in ("preparing", "paused"):
            result = self.task_status[task_id]
            result.status = "running"
            result.updated_at = time.time()
            self._save_tasks()
        else:
            result = SolutionResult(
                question_id=task_id,
                title=question.title,
                content=question.content,
                created_at=time.time(),
                updated_at=time.time()
            )
            self.task_status[task_id] = result
            self._save_tasks()
        
        ssh_status = self.ssh_agent.get_status() if self.ssh_agent else {}
        if not ssh_status.get("connected", False):
            logger.warning("SSH未连接，任务将暂停")
            result.status = "paused"
            result.error = "SSH未连接，请先连接SSH后再继续"
            self._update_status(task_id, AgentStatus.IDLE, "等待SSH连接...")
            return result
            
        try:
            task_folder = await self._initialize_task_environment(task_id, question)
            result.task_folder = task_folder
            
            from agent.cmd_execute_agent_ssh import CmdExecuteAgentSSH
            cmd_executor = CmdExecuteAgentSSH(self.ssh_agent, task_folder)
            
            read_agent = ReadFileAgentSSH(cmd_executor)
            edit_agent = EditFileAgentSSH(cmd_executor)
            
            system_prompt = self._build_system_prompt(task_folder, question)
            
            conversation_history = []
            step_count = 0
            max_steps = MAX_STEPS_DEFAULT
            parse_fail_count = 0
            max_parse_fails = 5
            last_parse_success_time = time.time()
            
            self._save_context(task_id, f"题目: {question.title}\n内容: {question.content}")
            
            self._update_status(task_id, AgentStatus.INITIALIZING, "任务环境初始化完成，开始解题")
            
            # ---- LangGraph ReAct 工作流 ----
            app = self._build_react_graph(task_id, task_folder, question, cmd_executor, read_agent, edit_agent)
            
            initial_state = ReActState(
                conversation_history=[],
                system_prompt=system_prompt,
                task_folder=task_folder,
                step_count=0,
                max_steps=MAX_STEPS_DEFAULT,
                parse_fail_count=0,
                max_parse_fails=5,
                thought="",
                action="",
                action_input={},
                observation="",
                finished=False,
                final_answer="",
                confidence=0.0,
                error="",
                ssh_lost=False,
                doom_loop=False,
                skip_act=False,
                needs_user_input=False,
                user_input_question="",
            )
            
            async for event in app.astream_events(initial_state, config={"recursion_limit": MAX_STEPS_DEFAULT * 3}, version="v2"):
                if event["event"] == "on_chain_end" and event["name"] == "LangGraph":
                    final_state = event["data"].get("output", {})
                    if final_state.get("finished"):
                        result.status = "completed" if final_state.get("final_answer") else "failed"
                        if final_state.get("final_answer"):
                            result.error = None
                    if final_state.get("final_answer"):
                        result.final_answer = final_state["final_answer"]
                        result.confidence = final_state.get("confidence", 0.0)
                    if final_state.get("step_count", 0) >= final_state.get("max_steps", MAX_STEPS_DEFAULT):
                        result.status = "failed"
                        result.error = f"已达到最大步骤数({final_state.get('max_steps')})"
                        self._update_status(task_id, AgentStatus.FAILED, "任务失败：达到最大步骤数")
                    if final_state.get("ssh_lost"):
                        result.status = "paused"
                        result.error = "SSH连接丢失"
                    if final_state.get("needs_user_input"):
                        result.needs_user_input = True
                        result.user_input_question = final_state.get("user_input_question", "")
                    break
            
            self._save_tasks()
            
        except Exception as e:
            logger.error(f"任务执行异常: {e}")
            import traceback
            result.status = "failed"
            result.error = str(e) + "\n" + traceback.format_exc()
            self._update_status(task_id, AgentStatus.FAILED, f"任务失败: {str(e)[:50]}...")
            
        return result
        
    def get_task_status(self, task_id: str):
        return self.task_status.get(task_id)
        
    def get_all_tasks(self):
        return list(self.task_status.values())
        
    async def delete_task(self, task_id: str) -> bool:
        if task_id not in self.task_status:
            logger.warning(f"任务 {task_id} 不存在")
            return False
            
        task_info = self.task_status[task_id]
        task_folder = task_info.task_folder
        
        # 删除远程服务器上的任务文件夹
        if self.ssh_agent and task_folder:
            try:
                logger.info(f"[删除任务] 正在删除远程文件夹: {task_folder}")
                cmd_executor = CmdExecuteAgentSSH(self.ssh_agent, task_folder)
                logger.info(f"[删除任务] 创建CmdExecuteAgentSSH实例成功")
                logger.info(f"[删除任务] 调用execute_cmd执行: rm -rf {task_folder}")
                result = await cmd_executor.execute_cmd(f"rm -rf {task_folder}")
                logger.info(f"[删除任务] execute_cmd返回结果: {result}")
                if result is None:
                    logger.error(f"[删除任务] execute_cmd返回None")
                elif result.get("success", False):
                    logger.info(f"[删除任务] 远程文件夹删除成功: {task_folder}")
                else:
                    logger.error(f"[删除任务] 远程文件夹删除失败: {result.get('stderr', '未知错误')}")
            except Exception as e:
                logger.error(f"[删除任务] 删除远程文件夹异常: {e}")
                import traceback
                logger.error(f"[删除任务] 异常堆栈: {traceback.format_exc()}")
        else:
            if not self.ssh_agent:
                logger.warning(f"[删除任务] SSH未连接，跳过远程文件夹删除")
            if not task_folder:
                logger.warning(f"[删除任务] 任务文件夹为空，跳过远程文件夹删除")
                
        # 删除本地任务状态
        del self.task_status[task_id]
        self._save_tasks()
        logger.info(f"[删除任务] 任务 {task_id} 已删除")
        return True
        
    def verify_task(self, task_id: str) -> bool:
        if task_id not in self.task_status:
            return False
            
        self.task_status[task_id].verified = True
        self.task_status[task_id].verified_at = time.time()
        self._save_tasks()
        logger.info(f"任务 {task_id} 已标记为验证通过")
        return None
        
    async def continue_task(self, task_id: str, user_message: Optional[str] = None, uploaded_files: Optional[List[str]] = None) -> Optional[SolutionResult]:
        if task_id not in self.task_status:
            return None
            
        result = self.task_status[task_id]
        
        ssh_status = self.ssh_agent.get_status() if self.ssh_agent else {}
        if not ssh_status.get("connected", False):
            logger.error("SSH未连接，无法继续任务")
            result.error = "SSH未连接，请先连接SSH"
            return result
            
        if result.status not in ("paused", "failed", "completed"):
            logger.warning(f"任务 {task_id} 状态为 {result.status}，无法继续（仅支持 paused/failed/completed 状态）")
            return result
            
        try:
            result.error = None

            if user_message:
                user_step = ReActStep(
                    step_id=len(result.steps) + 1,
                    thought="",
                    action="user_message",
                    action_input={"message": user_message},
                    observation="",
                    status="completed",
                    timestamp=time.time(),
                    time_start=time.time(),
                    time_end=time.time(),
                )
                result.steps.append(user_step)

            task_folder = result.task_folder or f"/tmp/ctf_task_{task_id.replace('task_', '')}"
            
            from agent.cmd_execute_agent_ssh import CmdExecuteAgentSSH
            cmd_executor = CmdExecuteAgentSSH(self.ssh_agent, task_folder)
            
            read_agent = ReadFileAgentSSH(cmd_executor)
            edit_agent = EditFileAgentSSH(cmd_executor)
            
            fallback_question = Question(
                id=task_id,
                title=result.title or "",
                content=result.content or "",
                type=QuestionType.MISC,
                difficulty=QuestionDifficulty.MEDIUM
            )
            
            system_prompt = self._build_system_prompt(task_folder, fallback_question)
            
            conversation_history = []
            
            if result.status == "completed" and result.final_answer:
                conversation_history.append(f"【重要上下文】此题目的答案已经提交: {result.final_answer}\n当前是答案提交后的继续对话模式，你应作为智能助手响应用户的后续需求。")
            
            saved_context = self._load_context(task_id)
            if saved_context:
                conversation_history.append(f"【历史上下文】\n{saved_context}")
            
            for step in result.steps:
                if step.status == "completed":
                    conversation_history.append(f"Step {step.step_id}:\nThought: {step.thought}\nAction: {step.action} {step.action_input}\nObservation: {step.observation}")
            
            if uploaded_files and len(uploaded_files) > 0:
                files_info = "\n".join([f"- {filename}" for filename in uploaded_files])
                conversation_history.append(f"【用户上传文件】\n{files_info}\n\n请分析这些文件并根据用户需求进行处理。")
                self._save_context(task_id, f"Uploaded Files: {', '.join(uploaded_files)}")
            
            if user_message:
                conversation_history.append(f"User: {user_message}")
                self._save_context(task_id, f"User Message: {user_message}")
            self._update_status(task_id, AgentStatus.THINKING, "任务继续中...")
            result.status = "running"
            result.updated_at = time.time()
            self._save_tasks()
            
            # ---- LangGraph ReAct 工作流（同 solve() 一致） ----
            app = self._build_react_graph(task_id, task_folder, fallback_question, cmd_executor, read_agent, edit_agent)
            
            initial_state = ReActState(
                conversation_history=conversation_history,
                system_prompt=system_prompt,
                task_folder=task_folder,
                step_count=len(result.steps),
                max_steps=len(result.steps) + MAX_STEPS_DEFAULT,
                parse_fail_count=0,
                max_parse_fails=5,
                thought="",
                action="",
                action_input={},
                observation="",
                finished=False,
                final_answer="",
                confidence=0.0,
                error="",
                ssh_lost=False,
                doom_loop=False,
                skip_act=False,
                needs_user_input=False,
                user_input_question="",
            )
            
            async for event in app.astream_events(initial_state, config={"recursion_limit": MAX_STEPS_DEFAULT * 3}, version="v2"):
                if event["event"] == "on_chain_end" and event["name"] == "LangGraph":
                    final_state = event["data"].get("output", {})
                    if final_state.get("finished"):
                        result.status = "completed" if final_state.get("final_answer") else "failed"
                        if final_state.get("final_answer"):
                            result.error = None
                    if final_state.get("final_answer"):
                        result.final_answer = final_state["final_answer"]
                        result.confidence = final_state.get("confidence", 0.0)
                    if final_state.get("step_count", 0) >= final_state.get("max_steps", len(result.steps) + MAX_STEPS_DEFAULT):
                        result.status = "failed"
                        result.error = f"已达到最大步骤数({final_state.get('max_steps')})"
                        self._update_status(task_id, AgentStatus.FAILED, "任务失败：达到最大步骤数")
                    if final_state.get("ssh_lost"):
                        result.status = "paused"
                        result.error = "SSH连接丢失"
                    if final_state.get("needs_user_input"):
                        result.needs_user_input = True
                        result.user_input_question = final_state.get("user_input_question", "")
                    break
            
            self._save_tasks()
            
        except Exception as e:
            logger.error(f"任务执行异常: {e}")
            import traceback
            result.status = "failed"
            result.error = str(e) + "\n" + traceback.format_exc()
            self._update_status(task_id, AgentStatus.FAILED, f"任务失败: {str(e)[:50]}...")
            
        return result

    def _detect_dependency_error(self, command: str, cmd_result: dict) -> Optional[Tuple[str, str]]:
        if cmd_result.get("success", False):
            return None

        stderr = cmd_result.get("stderr", "")
        stdout = cmd_result.get("stdout", "")
        combined = (stderr + " " + stdout).lower()

        install_command = None
        reason = None

        pip_patterns = [
            (r"modulenotfounderror\s*:\s*no\s*module\s+named\s*['\"]?(\S+?)['\"]?", "pip install"),
            (r"importerror\s*:\s*cannot\s+import\s+name\s*['\"]?(\S+?)['\"]?", "pip install"),
            (r"no\s+module\s+named\s*['\"]?(\S+?)['\"]?", "pip install"),
        ]

        apt_patterns = [
            (r"command\s+not\s+found\s*:\s*(\S+)", None),
            (r"(\S+):\s+command\s+not\s+found", None),
            (r"unable\s+to\s+locate\s+package\s+(\S+)", "apt install"),
            (r"e:\s*unable\s+to\s+locate\s+package\s+(\S+)", "apt install"),
            (r"package\s*['\"]?(\S+?)['\"]?\s*is\s+not\s+available", "apt install"),
        ]

        for pattern, pkg_prefix in pip_patterns:
            match = re.search(pattern, combined, re.IGNORECASE)
            if match:
                module_name = match.group(1).strip("'\"")
                install_command = f"pip install {module_name}"
                reason = f"Python模块缺失: {module_name}"
                return install_command, reason

        for pattern, cmd_template in apt_patterns:
            match = re.search(pattern, combined, re.IGNORECASE)
            if match:
                pkg_name = match.group(1).strip("'\"")
                install_command = f"apt-get update && apt-get install -y {pkg_name}"
                reason = f"系统命令/包缺失: {pkg_name}"
                return install_command, reason

        if "permission denied" in combined and ("pip install" in command.lower() or "install" in command.lower()):
            install_command = command
            reason = "权限不足，需要确认是否使用sudo执行"
            return install_command, reason

        return None

    async def _wait_for_confirmation(self, task_id: str, command: str, reason: str) -> bool:
        event = asyncio.Event()
        self._pending_confirmations[task_id] = event

        if task_id in self.task_status:
            self.task_status[task_id].pending_command = command
            self.task_status[task_id].pending_command_reason = reason
            self.task_status[task_id].agent_status = AgentStatus.WAITING_CONFIRMATION
            self.task_status[task_id].status = "waiting_confirmation"
            self.task_status[task_id].current_status_text = f"等待用户确认: {reason}"
            self.task_status[task_id].updated_at = time.time()
            self._save_tasks()
            logger.info(f"任务 {task_id} 等待用户确认执行命令: {command}")

        try:
            await asyncio.wait_for(event.wait(), timeout=300)
        except asyncio.TimeoutError:
            logger.warning(f"任务 {task_id} 等待用户确认超时，默认拒绝")
            self._confirmation_results[task_id] = False

        self._pending_confirmations.pop(task_id, None)
        result = self._confirmation_results.pop(task_id, False)

        if task_id in self.task_status:
            self.task_status[task_id].pending_command = None
            self.task_status[task_id].pending_command_reason = None
            self.task_status[task_id].status = "running"
            self.task_status[task_id].updated_at = time.time()

        logger.info(f"任务 {task_id} 用户确认结果: {'同意' if result else '拒绝'}")
        return result

    async def _wait_for_user_input(self, task_id: str, question: str) -> str:
        event = asyncio.Event()
        self._pending_user_inputs[task_id] = event

        if task_id in self.task_status:
            self.task_status[task_id].user_input_question = question
            self.task_status[task_id].agent_status = AgentStatus.WAITING_USER_INPUT
            self.task_status[task_id].status = "waiting_user_input"
            self.task_status[task_id].current_status_text = f"需要用户输入: {question[:80]}"
            self.task_status[task_id].updated_at = time.time()
            self._save_tasks()
            logger.info(f"任务 {task_id} 等待用户输入: {question}")

        try:
            await asyncio.wait_for(event.wait(), timeout=600)
        except asyncio.TimeoutError:
            logger.warning(f"任务 {task_id} 等待用户输入超时，使用空输入继续")
            self._user_input_results[task_id] = ""

        self._pending_user_inputs.pop(task_id, None)
        user_response = self._user_input_results.pop(task_id, "")

        if task_id in self.task_status:
            self.task_status[task_id].user_input_question = None
            self.task_status[task_id].status = "running"
            self.task_status[task_id].updated_at = time.time()

        logger.info(f"任务 {task_id} 收到用户输入: {user_response[:100]}")
        return user_response

    def confirm_command(self, task_id: str, approved: bool) -> bool:
        if task_id not in self._pending_confirmations:
            logger.warning(f"任务 {task_id} 没有待确认的命令")
            return False

        self._confirmation_results[task_id] = approved
        event = self._pending_confirmations.get(task_id)
        if event:
            event.set()
        return True

    def provide_user_input(self, task_id: str, user_input: str) -> bool:
        if task_id not in self._pending_user_inputs:
            logger.warning(f"任务 {task_id} 没有等待用户输入")
            return False

        self._user_input_results[task_id] = user_input
        event = self._pending_user_inputs.get(task_id)
        if event:
            event.set()
        return True

    def export_task(self, task_id: str) -> Optional[str]:
        if task_id not in self.task_status:
            return None
            
        task_info = self.task_status[task_id]
        
        if not os.path.exists(EXPORT_DIR):
            os.makedirs(EXPORT_DIR)
            
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"task_{task_id}_{timestamp}.md"
        filepath = os.path.join(EXPORT_DIR, filename)
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("# CTF 解题报告\n\n")
                
                f.write("## 题目信息\n\n")
                f.write(f"- **题目ID**: {task_info.question_id}\n")
                if task_info.title:
                    f.write(f"- **题目名称**: {task_info.title}\n")
                if task_info.content:
                    f.write(f"- **题目描述**:\n\n{task_info.content}\n\n")
                f.write(f"- **任务状态**: {task_info.status}\n")
                f.write(f"- **验证状态**: {'已验证' if task_info.verified else '未验证'}\n")
                if task_info.flag_correct is not None:
                    f.write(f"- **Flag标记**: {'✅ 正确' if task_info.flag_correct else '❌ 错误'}\n")
                f.write(f"- **创建时间**: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(task_info.created_at))}\n")
                f.write(f"- **更新时间**: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(task_info.updated_at))}\n")
                if task_info.verified_at:
                    f.write(f"- **验证时间**: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(task_info.verified_at))}\n")
                f.write(f"- **工作目录**: {task_info.task_folder}\n")
                f.write("\n---\n\n")
                
                f.write("## 解题步骤\n\n")
                
                for step in task_info.steps:
                    f.write(f"### 步骤 {step.step_id}\n\n")
                    f.write(f"- **时间**: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(step.timestamp))}\n")
                    if step.time_start and step.time_end:
                        elapsed = step.time_end - step.time_start
                        f.write(f"- **耗时**: {elapsed:.2f}秒\n")
                    f.write(f"- **状态**: {step.status}\n")
                    if step.truncated:
                        f.write(f"- **输出已截断**: 是\n")
                    if step.compacted:
                        f.write(f"- **输出已压缩**: 是\n")
                    f.write(f"\n**思考**:\n\n{step.thought}\n\n")
                    f.write(f"**动作**: `{step.action}`\n\n")
                    f.write(f"**输入**:\n\n```json\n{json.dumps(step.action_input, ensure_ascii=False, indent=2)}\n```\n\n")
                    if step.observation:
                        f.write(f"**观察**:\n\n```\n{step.observation}\n```\n\n")
                    f.write("---\n\n")
                
                f.write("## 最终答案\n\n")
                f.write(f"- **答案**: `{task_info.final_answer or '无'}`\n")
                f.write(f"- **置信度**: {task_info.confidence:.2f}\n\n")
                
                if task_info.summary:
                    f.write("## 解题总结\n\n")
                    f.write(f"{task_info.summary}\n\n")
                
                if task_info.error:
                    f.write("## 错误信息\n\n")
                    f.write(f"```\n{task_info.error}\n```\n\n")
                
                f.write("## 性能统计\n\n")
                f.write(f"| 指标 | 值 |\n|------|----|\n")
                f.write(f"| 总步骤数 | {len(task_info.steps)} |\n")
                f.write(f"| 上下文压缩次数 | {task_info.compaction_count} |\n")
                f.write(f"| LLM调用次数 | {task_info.total_llm_calls} |\n")
                f.write(f"| LLM总耗时 | {task_info.total_llm_time:.2f}秒 |\n")
                f.write(f"| 工具执行总耗时 | {task_info.total_tool_time:.2f}秒 |\n")
                total_time = task_info.updated_at - task_info.created_at if task_info.created_at > 0 else 0
                f.write(f"| 任务总耗时 | {total_time:.2f}秒 |\n\n")
                
                saved_context = self._load_context(task_id)
                if saved_context:
                    f.write("## 对话上下文记录\n\n")
                    f.write(f"```\n{saved_context}\n```\n\n")
            
            logger.info(f"任务 {task_id} 已导出到 {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"导出任务失败: {e}")
            return None

