"""
SSH Agent - 通过SSH连接远程服务器执行命令

功能：
1. 连接云服务器 (sandbox.example.invalid)
2. 接收主Agent发送的命令，转发到服务器执行
3. 将执行结果返回给主Agent
4. 支持命令超时、安全限制等

配置信息从 Agent_Config.json 的 ssh_config 字段读取
"""

import os
import json
import logging
import time
import threading
from typing import Optional, Dict, List
from dataclasses import dataclass, field

import paramiko

logger = logging.getLogger("SSH_Agent")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "Agent_Config.json")

FORBIDDEN_PATTERNS = [
    "^rm -rf /$",
    "^rm -rf / ",
    "mkfs.",
    "dd if=",
    ":(){:|:&};:",
    "> /dev/sd",
    "chmod -R 777 /",
    "chown -R",
    "passwd root",
    "useradd",
    "userdel",
    "iptables -F",
    "systemctl stop",
    "shutdown",
    "reboot",
    "init 0",
    "init 6",
]


@dataclass
class SSHConfig:
    host: str = "sandbox.example.invalid"
    port: int = 22
    username: str = "root"
    password: str = ""
    key_path: str = ""
    key_password: str = ""
    timeout: int = 30
    max_output_length: int = 50000
    allowed_commands: List[str] = field(default_factory=list)
    blocked_commands: List[str] = field(default_factory=list)


class SSHConnection:
    def __init__(self, config: SSHConfig):
        self.config = config
        self.client: Optional[paramiko.SSHClient] = None
        self._connected = False
        self._lock = threading.Lock()

    @staticmethod
    def _load_private_key(key_path: str, key_password: str = "") -> Optional[paramiko.PKey]:
        key_types = [
            paramiko.RSAKey,
            paramiko.Ed25519Key,
            paramiko.ECDSAKey,
        ]
        try:
            key_types.append(paramiko.DSSKey)
        except AttributeError:
            pass
        for key_type in key_types:
            try:
                if key_password:
                    return key_type.from_private_key_file(key_path, password=key_password)
                else:
                    return key_type.from_private_key_file(key_path)
            except paramiko.PasswordRequiredException:
                logger.error(f"密钥 {key_path} 需要密码，但未提供")
                return None
            except paramiko.SSHException:
                continue
            except Exception:
                continue
        logger.error(f"无法识别密钥格式: {key_path}")
        return None

    def connect(self) -> bool:
        if self._connected and self.client:
            try:
                transport = self.client.get_transport()
                if transport and transport.is_active():
                    return True
            except Exception:
                pass
            self.disconnect()

        try:
            self.client = paramiko.SSHClient()
            self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

            connect_kwargs = {
                "hostname": self.config.host,
                "port": self.config.port,
                "username": self.config.username,
                "timeout": self.config.timeout,
            }

            if self.config.key_path:
                # 处理相对路径：相对于项目根目录
                key_path = os.path.expanduser(self.config.key_path)
                if not os.path.isabs(key_path):
                    # 如果是相对路径，相对于BASE_DIR
                    key_path = os.path.join(BASE_DIR, key_path)
                # 确保路径在所有平台上都正确
                key_path = os.path.normpath(key_path)
                if os.path.exists(key_path):
                    pkey = self._load_private_key(key_path, self.config.key_password)
                    if pkey:
                        connect_kwargs["pkey"] = pkey
                    else:
                        logger.warning(f"无法加载SSH密钥: {key_path}, 尝试密码认证")
                else:
                    logger.warning(f"SSH密钥文件不存在: {key_path}, 尝试密码认证")

            if "pkey" not in connect_kwargs and "key_filename" not in connect_kwargs:
                if self.config.password:
                    connect_kwargs["password"] = self.config.password
                else:
                    logger.error("未提供密码或密钥，无法连接")
                    return False

            self.client.connect(**connect_kwargs)
            self._connected = True
            logger.info(f"SSH连接成功: {self.config.username}@{self.config.host}:{self.config.port}")
            return True

        except paramiko.AuthenticationException as e:
            logger.error(f"SSH认证失败: {e}")
            self._connected = False
            return False
        except paramiko.SSHException as e:
            logger.error(f"SSH连接异常: {e}")
            self._connected = False
            return False
        except Exception as e:
            logger.error(f"SSH连接失败: {e}")
            self._connected = False
            return False

    def disconnect(self):
        if self.client:
            try:
                self.client.close()
            except Exception:
                pass
        self._connected = False
        self.client = None
        logger.info("SSH连接已断开")

    def execute(self, command: str, timeout: Optional[int] = None) -> Dict:
        with self._lock:
            if not self._connected or not self.client:
                if not self.connect():
                    return {
                        "success": False,
                        "stdout": "",
                        "stderr": "SSH未连接，且自动重连失败",
                        "exit_code": -1,
                        "command": command,
                    }

            try:
                transport = self.client.get_transport()
                if not transport or not transport.is_active():
                    logger.info("SSH连接已断开，尝试重连...")
                    if not self.connect():
                        return {
                            "success": False,
                            "stdout": "",
                            "stderr": "SSH重连失败",
                            "exit_code": -1,
                            "command": command,
                        }

            except Exception:
                if not self.connect():
                    return {
                        "success": False,
                        "stdout": "",
                        "stderr": "SSH连接检查失败，重连也失败",
                        "exit_code": -1,
                        "command": command,
                    }

            exec_timeout = timeout or self.config.timeout

            try:
                logger.info(f"执行命令: {command}")
                stdin, stdout, stderr = self.client.exec_command(
                    command, timeout=exec_timeout
                )

                exit_code = stdout.channel.recv_exit_status()

                stdout_str = stdout.read().decode("utf-8", errors="replace")
                stderr_str = stderr.read().decode("utf-8", errors="replace")

                if len(stdout_str) > self.config.max_output_length:
                    stdout_str = (
                        stdout_str[: self.config.max_output_length]
                        + f"\n... (输出被截断，总长度: {len(stdout_str)})"
                    )
                if len(stderr_str) > self.config.max_output_length:
                    stderr_str = (
                        stderr_str[: self.config.max_output_length]
                        + f"\n... (输出被截断，总长度: {len(stderr_str)})"
                    )

                result = {
                    "success": exit_code == 0,
                    "stdout": stdout_str,
                    "stderr": stderr_str,
                    "exit_code": exit_code,
                    "command": command,
                }

                logger.info(f"命令执行完成: exit_code={exit_code}")
                if exit_code != 0 and stderr_str:
                    logger.warning(f"命令stderr: {stderr_str[:200]}")

                return result

            except paramiko.SSHException as e:
                logger.error(f"SSH命令执行异常: {e}")
                self._connected = False
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": f"SSH执行异常: {str(e)}",
                    "exit_code": -1,
                    "command": command,
                }
            except Exception as e:
                logger.error(f"命令执行失败: {e}")
                self._connected = False
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": f"命令执行失败: {str(e)}",
                    "exit_code": -1,
                    "command": command,
                }

    @property
    def is_connected(self) -> bool:
        if not self._connected or not self.client:
            return False
        try:
            transport = self.client.get_transport()
            return transport is not None and transport.is_active()
        except Exception:
            return False

    def upload_file(self, local_data: bytes, remote_path: str) -> Dict:
        with self._lock:
            if not self._connected or not self.client:
                if not self.connect():
                    return {"success": False, "message": "SSH未连接，且自动重连失败"}

            try:
                transport = self.client.get_transport()
                if not transport or not transport.is_active():
                    if not self.connect():
                        return {"success": False, "message": "SSH重连失败"}
            except Exception:
                if not self.connect():
                    return {"success": False, "message": "SSH连接检查失败，重连也失败"}

            try:
                import io
                sftp = self.client.open_sftp()
                try:
                    remote_dir = os.path.dirname(remote_path)
                    if remote_dir:
                        try:
                            sftp.stat(remote_dir)
                        except FileNotFoundError:
                            self.client.exec_command(f"mkdir -p {remote_dir}")
                            import time
                            time.sleep(0.3)

                    with io.BytesIO(local_data) as bio:
                        sftp.putfo(bio, remote_path)

                    try:
                        stat = sftp.stat(remote_path)
                        logger.info(f"SFTP上传成功: {remote_path} ({stat.st_size} bytes)")
                    except Exception:
                        pass

                    return {"success": True, "message": f"文件上传成功: {remote_path}", "remote_path": remote_path}
                finally:
                    sftp.close()
            except Exception as e:
                logger.error(f"SFTP上传失败: {e}")
                return {"success": False, "message": f"SFTP上传失败: {str(e)}"}


class SSHAgent:
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or CONFIG_PATH
        self.ssh_config = SSHConfig()
        self.connection: Optional[SSHConnection] = None
        self._command_history: List[Dict] = []
        self._max_history = 100
        self._load_config()

    def _load_config(self):
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = json.load(f)

            ssh_cfg = config.get("ssh_config", {})
            self.ssh_config = SSHConfig(
                host=ssh_cfg.get("host", "sandbox.example.invalid"),
                port=ssh_cfg.get("port", 22),
                username=ssh_cfg.get("username", "root"),
                password=ssh_cfg.get("password", ""),
                key_path=ssh_cfg.get("key_path", ""),
                key_password=ssh_cfg.get("key_password", ""),
                timeout=ssh_cfg.get("timeout", 30),
                max_output_length=ssh_cfg.get("max_output_length", 50000),
                allowed_commands=ssh_cfg.get("allowed_commands", []),
                blocked_commands=ssh_cfg.get("blocked_commands", []),
            )

            logger.info(
                f"SSH配置加载完成: {self.ssh_config.username}@{self.ssh_config.host}:{self.ssh_config.port}"
            )

        except FileNotFoundError:
            logger.warning(f"配置文件不存在: {self.config_path}，使用默认配置")
        except json.JSONDecodeError as e:
            logger.error(f"配置文件JSON格式错误: {e}")
        except Exception as e:
            logger.error(f"加载配置失败: {e}")

    def _validate_command(self, command: str) -> Optional[str]:
        cmd_stripped = command.strip().lower()

        for pattern in FORBIDDEN_PATTERNS:
            # 使用正则表达式匹配
            import re
            if re.search(pattern, cmd_stripped):
                return f"命令包含危险操作: {pattern}"

        if self.ssh_config.blocked_commands:
            for blocked in self.ssh_config.blocked_commands:
                if blocked.lower() in cmd_stripped:
                    return f"命令被阻止: {blocked}"

        if self.ssh_config.allowed_commands:
            allowed = False
            for allowed_cmd in self.ssh_config.allowed_commands:
                if cmd_stripped.startswith(allowed_cmd.lower()):
                    allowed = True
                    break
            if not allowed:
                return "命令不在允许列表中"

        return None

    def connect(self) -> Dict:
        self.connection = SSHConnection(self.ssh_config)
        success = self.connection.connect()
        if success:
            return {
                "success": True,
                "message": f"已连接到 {self.ssh_config.host}:{self.ssh_config.port}",
                "host": self.ssh_config.host,
                "username": self.ssh_config.username,
            }
        else:
            return {
                "success": False,
                "message": f"连接 {self.ssh_config.host}:{self.ssh_config.port} 失败",
                "host": self.ssh_config.host,
            }

    def disconnect(self) -> Dict:
        if self.connection:
            self.connection.disconnect()
            self.connection = None
            return {"success": True, "message": "SSH连接已断开"}
        return {"success": True, "message": "无活跃连接"}

    def execute(self, command: str, timeout: Optional[int] = None, skip_validation: bool = False) -> Dict:
        if not skip_validation:
            validation_error = self._validate_command(command)
            if validation_error:
                logger.warning(f"命令被拒绝: {command} - 原因: {validation_error}")
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": validation_error,
                    "exit_code": -1,
                    "command": command,
                }

        if not self.connection or not self.connection.is_connected:
            logger.info("SSH未连接，尝试自动连接...")
            connect_result = self.connect()
            if not connect_result["success"]:
                return {
                    "success": False,
                    "stdout": "",
                    "stderr": f"自动连接失败: {connect_result['message']}",
                    "exit_code": -1,
                    "command": command,
                    "connection_lost": True,  # 标记连接丢失
                }

        result = self.connection.execute(command, timeout=timeout)

        self._command_history.append({
            "command": command,
            "timestamp": time.time(),
            "success": result["success"],
            "exit_code": result["exit_code"],
        })
        if len(self._command_history) > self._max_history:
            self._command_history = self._command_history[-self._max_history:]

        return result

    def execute_batch(self, commands: List[str], timeout: Optional[int] = None) -> List[Dict]:
        results = []
        for cmd in commands:
            result = self.execute(cmd, timeout=timeout)
            results.append(result)
            if not result["success"]:
                logger.warning(f"批量执行中断: 命令 '{cmd}' 失败")
                break
        return results

    def get_status(self) -> Dict:
        connected = self.connection.is_connected if self.connection else False
        return {
            "connected": connected,
            "host": self.ssh_config.host,
            "port": self.ssh_config.port,
            "username": self.ssh_config.username,
            "command_history_count": len(self._command_history),
            "last_command": self._command_history[-1] if self._command_history else None,
        }

    def get_command_history(self, limit: int = 20) -> List[Dict]:
        return self._command_history[-limit:]

    def test_connection(self) -> Dict:
        result = self.execute("echo 'SSH_AGENT_TEST_OK'", skip_validation=True)
        if result["success"] and "SSH_AGENT_TEST_OK" in result["stdout"]:
            return {
                "success": True,
                "message": "SSH连接测试成功",
                "host": self.ssh_config.host,
                "latency_ms": None,
            }
        return {
            "success": False,
            "message": f"SSH连接测试失败: {result.get('stderr', '未知错误')}",
            "host": self.ssh_config.host,
        }

    def upload_file(self, local_data: bytes, remote_path: str) -> Dict:
        if not self.connection or not self.connection.is_connected:
            logger.info("SSH未连接，尝试自动连接...")
            connect_result = self.connect()
            if not connect_result["success"]:
                return {"success": False, "message": f"自动连接失败: {connect_result['message']}"}

        result = self.connection.upload_file(local_data, remote_path)
        return result


ssh_agent: Optional[SSHAgent] = None


def get_ssh_agent() -> SSHAgent:
    global ssh_agent
    if ssh_agent is None:
        ssh_agent = SSHAgent()
    return ssh_agent


def init_ssh_agent(config_path: Optional[str] = None) -> SSHAgent:
    global ssh_agent
    ssh_agent = SSHAgent(config_path)
    return ssh_agent


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    agent = SSHAgent()

    print("=" * 50)
    print("  SSH Agent 交互测试")
    print("=" * 50)

    status = agent.get_status()
    print(f"\n当前状态: {json.dumps(status, indent=2, ensure_ascii=False)}")

    print(f"\n正在连接 {agent.ssh_config.host}...")
    result = agent.connect()
    print(f"连接结果: {json.dumps(result, indent=2, ensure_ascii=False)}")

    if result["success"]:
        test_result = agent.test_connection()
        print(f"测试结果: {json.dumps(test_result, indent=2, ensure_ascii=False)}")

        if test_result["success"]:
            commands = [
                "uname -a",
                "whoami",
                "pwd",
                "ls -la",
                "df -h",
            ]

            print("\n--- 执行测试命令 ---")
            for cmd in commands:
                print(f"\n> {cmd}")
                exec_result = agent.execute(cmd)
                if exec_result["success"]:
                    print(exec_result["stdout"][:500])
                else:
                    print(f"错误: {exec_result['stderr']}")

        agent.disconnect()
        print("\n连接已断开")

    print("\n命令历史:")
    for h in agent.get_command_history():
        print(f"  [{h['exit_code']}] {h['command']}")
