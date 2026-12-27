
import re
import logging
import asyncio
from typing import Dict, Any, Optional, List, Tuple

logger = logging.getLogger("CmdExecuteAgentSSH")


# ==================== 安全机制配置 ====================
# 危险命令模式列表（命令黑名单）
FORBIDDEN_PATTERNS: List[Tuple[str, str]] = [
    (r'\brm\s+(-[rfRF]+\s+)*/\s*($|\s)',          '禁止删除根目录 (rm -rf /)'),
    (r'\brm\s+(-[rfRF]+\s+)*/\*',                  '禁止递归删除根目录下所有文件'),
    (r'\brm\s+(-[rfRF]+\s+)*~\s*($|\s)',           '禁止删除用户主目录'),
    (r'\bmkfs\.',                                   '禁止格式化磁盘 (mkfs)'),
    (r'\bmkfs\s+',                                  '禁止格式化磁盘 (mkfs)'),
    (r'\bdd\s+.*of=/dev/(sd|hd|nvme|xvd)',         '禁止直接写入磁盘设备 (dd of=/dev/...)'),
    (r':\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:', '禁止 Fork 炸弹 :(){ :|:& };:'),
    (r'>\s*/dev/sd[a-z]',                          '禁止覆写磁盘设备文件'),
    (r'\bchattr\s+-i\s+/',                         '禁止修改根目录不可变属性'),
    (r'\bshutdown\b',                               '禁止关机命令'),
    (r'\breboot\b',                                 '禁止重启命令'),
    (r'\bhalt\b',                                   '禁止停机命令'),
    (r'\bpoweroff\b',                               '禁止断电命令'),
    (r'\binit\s+0\b',                               '禁止 init 0 关机'),
    (r'\binit\s+6\b',                               '禁止 init 6 重启'),
    (r'>\s*/etc/passwd',                            '禁止覆写系统密码文件'),
    (r'>\s*/etc/shadow',                            '禁止覆写系统密码文件'),
    (r'\bcrontab\s+-r\b',                           '禁止删除所有定时任务'),
    (r'\buserdel\s+root',                           '禁止删除 root 用户'),
    (r'\bpasswd\s+root',                            '禁止修改 root 密码'),
    (r'\b:>/dev/null\s*&\s*while',                  '禁止可能的拒绝服务循环'),
    (r'\bwget\s+.*\|\s*sh\b',                       '禁止管道执行远程脚本'),
    (r'\bcurl\s+.*\|\s*sh\b',                       '禁止管道执行远程脚本'),
    (r'\bcurl\s+.*\|\s*bash\b',                     '禁止管道执行远程脚本'),
]

# 输出长度限制（防止内存溢出）
MAX_OUTPUT_LINES = 10000
MAX_OUTPUT_CHARS = 1024 * 1024  # 1MB

# 默认超时（秒）
DEFAULT_TIMEOUT = 60
MAX_TIMEOUT = 600  # 单个命令最长 10 分钟


def validate_command(command: str) -> Tuple[bool, Optional[str]]:
    """
    命令安全性验证
    
    Args:
        command: 待验证的命令字符串
    
    Returns:
        (is_safe, error_message): 安全返回 (True, None)，危险返回 (False, 拦截原因)
    """
    if not command or not command.strip():
        return False, "命令为空"
    
    for pattern, reason in FORBIDDEN_PATTERNS:
        if re.search(pattern, command, re.IGNORECASE):
            logger.warning(f"[安全拦截] 命令: {command} | 原因: {reason}")
            return False, f"安全拦截: {reason}"
    
    return True, None


def truncate_output(output: str, max_lines: int = MAX_OUTPUT_LINES, 
                    max_chars: int = MAX_OUTPUT_CHARS) -> Tuple[str, bool]:
    """
    输出长度截断
    
    Args:
        output: 原始输出
        max_lines: 最大行数
        max_chars: 最大字符数
    
    Returns:
        (truncated_output, is_truncated): 截断后的输出和是否截断标志
    """
    if not output:
        return output, False
    
    truncated = False
    
    if len(output) > max_chars:
        output = output[:max_chars]
        truncated = True
    
    lines = output.split('\n')
    if len(lines) > max_lines:
        output = '\n'.join(lines[:max_lines])
        truncated = True
    
    if truncated:
        output += f"\n\n[输出已截断: 超过 {max_lines} 行或 {max_chars} 字符]"
    
    return output, truncated


class CmdExecuteAgentSSH:
    def __init__(self, ssh_agent, task_folder: str):
        self.ssh_agent = ssh_agent
        self.task_folder = task_folder
        
    async def execute_cmd(self, command: str, timeout: int = DEFAULT_TIMEOUT, 
                          cwd: Optional[str] = None, skip_dir_check: bool = False):
        try:
            # ========== 安全机制 1: 命令黑名单验证 ==========
            is_safe, error_msg = validate_command(command)
            if not is_safe:
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": error_msg,
                    "command": command,
                    "blocked_by_security": True
                }
            
            # ========== 安全机制 2: 超时控制 ==========
            if timeout <= 0:
                timeout = DEFAULT_TIMEOUT
            if timeout > MAX_TIMEOUT:
                logger.warning(f"超时时间 {timeout}s 超过上限，已强制为 {MAX_TIMEOUT}s")
                timeout = MAX_TIMEOUT
            
            work_dir = cwd or self.task_folder
            
            ssh_status = self.ssh_agent.get_status() if self.ssh_agent else {}
            if not ssh_status.get("connected", False):
                logger.warning("SSH未连接，任务将暂停")
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": "SSH未连接",
                    "command": command,
                    "connection_lost": True
                }
                
            if not hasattr(self.ssh_agent, 'execute'):
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": "SSH Agent 不支持 execute 方法",
                    "command": command
                }
            
            if not skip_dir_check:
                check_dir_cmd = f"ls -ld {work_dir} 2>/dev/null || echo 'DIR_NOT_EXISTS'"
                result_check = await asyncio.to_thread(
                    self.ssh_agent.execute,
                    check_dir_cmd,
                    timeout=timeout
                )
                
                if "DIR_NOT_EXISTS" in result_check.get("stdout", ""):
                    logger.warning(f"工作目录不存在: {work_dir}，不使用 cd 命令")
                    full_cmd = command
                else:
                    full_cmd = f"cd {work_dir} && {command}" if work_dir else command
            else:
                full_cmd = command
                
            logger.info(f"执行命令: {full_cmd} (timeout={timeout}s)")
            
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.ssh_agent.execute,
                        full_cmd,
                        timeout=timeout
                    ),
                    timeout=timeout + 5
                )
            except asyncio.TimeoutError:
                logger.error(f"命令执行超时（>{timeout}s）: {command}")
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": f"命令执行超时（超过 {timeout} 秒，已强制终止）",
                    "command": command,
                    "timeout": True
                }
            
            # ========== 安全机制 3: 输出长度限制 ==========
            stdout_raw = result.get("stdout", "")
            stderr_raw = result.get("stderr", "")
            stdout, stdout_truncated = truncate_output(stdout_raw)
            stderr, stderr_truncated = truncate_output(stderr_raw)
            
            if stdout_truncated or stderr_truncated:
                logger.warning(f"命令输出过长已截断: {command}")
            
            return {
                "success": True,
                "stdout": stdout,
                "stderr": stderr,
                "command": command,
                "output_truncated": stdout_truncated or stderr_truncated
            }
        except Exception as e:
            logger.error(f"执行命令异常: {e}")
            return {
                "success": False,
                "stdout": "",
                "stderr": str(e),
                "command": command
            }
