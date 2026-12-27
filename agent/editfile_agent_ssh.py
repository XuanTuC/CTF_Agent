
import logging
import asyncio
from typing import Dict, Any
from agent.cmd_execute_agent_ssh import CmdExecuteAgentSSH

logger = logging.getLogger("EditFileAgentSSH")

class EditFileAgentSSH:
    def __init__(self, cmd_executor: CmdExecuteAgentSSH):
        self.cmd_executor = cmd_executor
        
    async def write_file(self, file_path: str, content: str):
        try:
            escaped_content = content.replace('$', '\\$').replace('`', '\\`').replace('"', '\\"')
            cmd = f'cat > "{file_path}" << \'EOF\'\n{content}\nEOF'
            
            logger.info(f"写入文件: {file_path}")
            result = await self.cmd_executor.execute_cmd(cmd, timeout=120)
            
            if result["success"]:
                return {"success": True, "file_path": file_path}
            else:
                return {"success": False, "file_path": file_path, "error": result["stderr"]}
        except Exception as e:
            logger.error(f"写入文件异常: {e}")
            return {"success": False, "file_path": file_path, "error": str(e)}
            
    async def append_file(self, file_path: str, content: str):
        try:
            cmd = f'cat >> "{file_path}" << \'EOF\'\n{content}\nEOF'
            logger.info(f"追加内容到文件: {file_path}")
            result = await self.cmd_executor.execute_cmd(cmd, timeout=60)
            
            if result["success"]:
                return {"success": True, "file_path": file_path}
            else:
                return {"success": False, "file_path": file_path, "error": result["stderr"]}
        except Exception as e:
            logger.error(f"追加文件异常: {e}")
            return {"success": False, "file_path": file_path, "error": str(e)}
            
    async def create_dir(self, dir_path: str):
        try:
            cmd = f"mkdir -p '{dir_path}'"
            logger.info(f"创建目录: {dir_path}")
            result = await self.cmd_executor.execute_cmd(cmd)
            
            if result["success"]:
                return {"success": True, "dir_path": dir_path}
            else:
                return {"success": False, "dir_path": dir_path, "error": result["stderr"]}
        except Exception as e:
            logger.error(f"创建目录异常: {e}")
            return {"success": False, "dir_path": dir_path, "error": str(e)}
            
    async def delete_file(self, file_path: str):
        try:
            cmd = f"rm -f '{file_path}'"
            logger.info(f"删除文件: {file_path}")
            result = await self.cmd_executor.execute_cmd(cmd)
            
            if result["success"]:
                return {"success": True, "file_path": file_path}
            else:
                return {"success": False, "file_path": file_path, "error": result["stderr"]}
        except Exception as e:
            logger.error(f"删除文件异常: {e}")
            return {"success": False, "file_path": file_path, "error": str(e)}

    async def replace_content(self, file_path: str, old_str: str, new_str: str):
        try:
            old_str_escaped = old_str.replace("/", "\\/").replace("&", "\\&")
            new_str_escaped = new_str.replace("/", "\\/").replace("&", "\\&")
            cmd = f"sed -i 's/{old_str_escaped}/{new_str_escaped}/g' '{file_path}'"
            logger.info(f"替换文件内容: {file_path}")
            result = await self.cmd_executor.execute_cmd(cmd)
            
            if result["success"]:
                return {"success": True, "file_path": file_path}
            else:
                return {"success": False, "file_path": file_path, "error": result["stderr"]}
        except Exception as e:
            logger.error(f"替换内容异常: {e}")
            return {"success": False, "file_path": file_path, "error": str(e)}

