
import logging
import asyncio
from typing import Dict, Any, Optional
from agent.cmd_execute_agent_ssh import CmdExecuteAgentSSH

logger = logging.getLogger("ReadFileAgentSSH")

class ReadFileAgentSSH:
    def __init__(self, cmd_executor: CmdExecuteAgentSSH):
        self.cmd_executor = cmd_executor
        
    async def read_file(self, file_path: str):
        try:
            if not file_path:
                return {"success": False, "content": "", "error": "未指定文件路径"}
                
            logger.info(f"读取文件: {file_path}")
            
            # 先检测文件类型
            file_type_result = await self.cmd_executor.execute_cmd(f"file '{file_path}'")
            file_type = file_type_result.get("stdout", "").strip() if file_type_result.get("success") else ""
            
            # 检查是否是zip文件
            if ".zip" in file_path.lower() or "Zip archive" in file_type:
                logger.warning(f"尝试读取zip文件，需要先解压: {file_path}")
                return {
                    "success": False,
                    "content": "",
                    "error": f"文件 {file_path} 是ZIP压缩文件，请先使用 unzip 命令解压后再读取",
                    "file_type": "zip",
                    "suggestion": f"执行命令: unzip {file_path}"
                }
            
            # 检测文件编码（使用chardet）
            encoding_result = await self.cmd_executor.execute_cmd(
                f"python3 -c \"import chardet; result = chardet.detect(open('{file_path}', 'rb').read()); print(result.get('encoding', 'unknown'))\""
            )
            detected_encoding = encoding_result.get("stdout", "utf-8").strip() if encoding_result.get("success") else "utf-8"
            
            logger.info(f"文件类型: {file_type}, 检测到编码: {detected_encoding}")
            
            # 尝试用检测到的编码读取文件
            # 使用Python读取并处理编码问题，提高健壮性
            read_command = f"""python3 -c '''
import sys
try:
    with open('{file_path}', 'rb') as f:
        content = f.read()
    
    # 尝试多种编码解码
    encodings = ['{detected_encoding}', 'utf-8', 'gbk', 'gb2312', 'big5', 'cp1252']
    decoded_content = None
    last_error = None
    
    for enc in encodings:
        try:
            decoded_content = content.decode(enc)
            print("[ENCODING]", enc)
            print(decoded_content)
            sys.exit(0)
        except UnicodeDecodeError as e:
            last_error = str(e)
            continue
    
    # 如果都失败，返回十六进制和字符串表示
    print("[ENCODING] binary")
    print("[HEX]", content.hex()[:200], "...")
    try:
        print("[STRINGS]", content.decode(errors="ignore")[:200], "...")
    except:
        pass
    print("[ERROR] 无法解码文件，尝试的编码:", encodings)
except Exception as e:
    print("[ERROR]", str(e))
''' """
            
            result = await self.cmd_executor.execute_cmd(read_command)
            
            if result["success"]:
                stdout = result["stdout"]
                # 解析编码信息
                encoding = "unknown"
                content = stdout
                
                if stdout.startswith("[ENCODING] "):
                    lines = stdout.split('\n')
                    if lines:
                        encoding_line = lines[0]
                        encoding = encoding_line.replace("[ENCODING] ", "").strip()
                        # 获取实际内容（去掉编码行）
                        content = '\n'.join(lines[1:]).strip()
                
                return {
                    "success": True,
                    "content": content,
                    "file_path": file_path,
                    "file_type": file_type,
                    "encoding": encoding,
                    "detected_encoding": detected_encoding
                }
            else:
                # 如果Python命令失败，尝试用cat读取（作为备用）
                logger.warning(f"Python读取失败，尝试cat: {result.get('stderr', '')}")
                cat_result = await self.cmd_executor.execute_cmd(f"cat '{file_path}'")
                
                if cat_result["success"]:
                    return {
                        "success": True,
                        "content": cat_result["stdout"],
                        "file_path": file_path,
                        "file_type": file_type,
                        "encoding": "unknown",
                        "warning": "使用cat读取，可能存在编码问题"
                    }
                else:
                    return {
                        "success": False,
                        "content": "",
                        "error": cat_result.get("stderr", "无法读取文件"),
                        "file_type": file_type
                    }
        except Exception as e:
            logger.error(f"读取文件异常: {e}")
            import traceback
            logger.error(f"异常堆栈: {traceback.format_exc()}")
            return {"success": False, "content": "", "error": str(e)}
            
    async def list_dir(self, dir_path: str = ""):
        try:
            path = dir_path or "."
            logger.info(f"列出目录: {path}")
            result = await self.cmd_executor.execute_cmd(f"ls -la '{path}'")
            
            if result["success"]:
                return {
                    "success": True,
                    "files": result["stdout"],
                    "path": path
                }
            else:
                return {
                    "success": False,
                    "files": "",
                    "error": result["stderr"]
                }
        except Exception as e:
            logger.error(f"列出目录异常: {e}")
            return {"success": False, "files": "", "error": str(e)}
            
    async def file_exists(self, file_path: str):
        try:
            result = await self.cmd_executor.execute_cmd(f"test -f '{file_path}' && echo 'exists' || echo 'not_exists'")
            return "exists" in result["stdout"]
        except Exception as e:
            logger.error(f"检查文件存在异常: {e}")
            return False

    async def get_file_info(self, file_path: str):
        try:
            result = await self.cmd_executor.execute_cmd(f"stat -c 'size=%s,time=%Y,perm=%a' '{file_path}'")
            if result["success"]:
                return {"success": True, "info": result["stdout"]}
            return {"success": False, "info": "", "error": result["stderr"]}
        except Exception as e:
            logger.error(f"获取文件信息异常: {e}")
            return {"success": False, "info": "", "error": str(e)}

