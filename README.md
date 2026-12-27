# CTF Agent - 基于 RAG 增强和远程沙箱的 CTF 辅助系统

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green.svg)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Latest-orange.svg)](https://langchain.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

一个智能 CTF（Capture The Flag）辅助系统，结合 RAG（检索增强生成）技术和远程 SSH 沙箱，为 CTF 竞赛提供智能解题辅助。

## ✨ 核心特性

- 🔍 **RAG 知识增强** - 支持多格式文档解析、语义分块、向量检索
- 🤖 **ReAct 自主推理** - 基于 Reasoning + Acting 范式的智能 Agent
- 🐚 **远程沙箱执行** - SSH 连接远程服务器，安全执行命令和代码
- 📊 **LangGraph 工作流** - 多状态图编排，实现复杂解题流程
- 🌐 **Web 可视化界面** - 基于 FastAPI 的 RESTful API 和前端界面

## 📸 系统截图

![系统架构](docs/system_architecture.png)

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      Web Frontend                            │
│                    (index.html)                              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Backend                           │
│                      (main.py)                               │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ RAG Module  │  │ SSH Agent   │  │  ReAct Solver Agent │  │
│  │             │  │             │  │                     │  │
│  │ ┌─────────┐ │  │ ┌─────────┐ │  │  ┌───────────────┐  │  │
│  │ │ Docling │ │  │ │ Paramiko│ │  │  │  LangGraph    │  │  │
│  │ │ Parser  │ │  │ │  SSH    │ │  │  │  Workflow     │  │  │
│  │ └─────────┘ │  │ └─────────┘ │  │  └───────────────┘  │  │
│  │ ┌─────────┐ │  │             │  │                     │  │
│  │ │ Chonkie │ │  │ ┌─────────┐ │  │  ┌───────────────┐  │  │
│  │ │ Chunker │ │  │ │ Command │ │  │  │  DeepSeek LLM │  │  │
│  │ └─────────┘ │  │ │ Filter  │ │  │  │  API          │  │  │
│  │ ┌─────────┐ │  │ └─────────┘ │  │  └───────────────┘  │  │
│  │ │ ChromaDB│ │  │             │  │                     │  │
│  │ └─────────┘ │  └─────────────┘  └─────────────────────┘  │
│  └─────────────┘                                            │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
              ┌───────────────────────────┐
              │    Remote SSH Sandbox     │
              │    (Linux Server)         │
              └───────────────────────────┘
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- Linux 服务器（用于 SSH 沙箱）
- DeepSeek API Key 或其他 OpenAI 兼容 API

### 2. 克隆项目

```bash
git clone https://github.com/your-username/ctf-agent.git
cd ctf-agent
```

### 3. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 4. 下载模型

按照 Hugging Face 官方推荐的离线模式做法，**首次部署时需要先下载所有模型**：

```bash
# 一键下载所有模型（自动使用 hf-mirror.com 镜像）
python download_models.py
```

该脚本会下载以下模型到 `models/` 目录：
- `docling-project/docling-layout-heron` - 文档布局检测
- `ds4sd/docling-models` (v2.3.0) - TableFormer 表格识别
- `minishlab/potion-base-8M` - Chonkie 语义分块

下载完成后，服务以**离线模式**运行（`HF_HUB_OFFLINE=1`），不再发起任何网络请求。

如需手动下载特定模型：

```bash
# 设置 Hugging Face 镜像（国内用户）
set HF_ENDPOINT=https://hf-mirror.com

# 下载 Embedding 模型
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B', local_dir='RAG/models/Qwen3-Embedding-0.6B')"
```

### 5. 配置

编辑 `Agent_Config.json`：

```json
{
  "openai_api_key": "your-api-key",
  "openai_base_url": "https://api.deepseek.com",
  "llm_config": {
    "model": "deepseek-chat",
    "temperature": 1.0
  },
  "ssh_config": {
    "host": "your-server-ip",
    "port": 22,
    "username": "root",
    "key_path": "agent/agent.pem",
    "timeout": 30
  }
}
```

### 6. 生成 SSH 密钥

```bash
ssh-keygen -t rsa -b 4096 -f agent/agent.pem
ssh-copy-id -i agent/agent.pem.pub user@server-ip
```

### 7. 启动服务

```bash
python main.py
```

访问 http://localhost:8000 打开 Web 界面。

## 📁 项目结构

```
ctf-agent/
├── main.py                 # 主程序入口
├── rag_module.py           # RAG 模块
├── Agent_Config.json       # 配置文件
├── requirements.txt        # 依赖列表
│
├── agent/                  # Agent 模块
│   ├── ssh_agent.py        # SSH 连接管理
│   ├── solver_agent.py     # ReAct 解题 Agent
│   ├── cmd_execute_agent_ssh.py
│   ├── readfile_agent_ssh.py
│   ├── editfile_agent_ssh.py
│   └── agent.pem           # SSH 密钥
│
├── RAG/                    # RAG 数据目录
│   ├── data/               # 知识库文档
│   ├── models/             # Embedding 模型
│   └── chroma_db/          # 向量数据库
│
├── models/                 # Hugging Face 模型缓存
│
├── docs/                   # 文档
│   ├── 系统文档.md
│   ├── 外部资源.md
│   └── 改进建议.md
│
├── logs/                   # 日志
├── data/                   # 运行时数据
└── index.html              # Web 前端
```

## 🔧 核心模块

### RAG 模块

- **文档解析**: Docling（支持 PDF/Word/Excel/PPT/图片）
- **智能分块**: Chonkie（语义分块/递归分块/Token分块）
- **向量化**: Qwen3-Embedding-0.6B
- **向量存储**: ChromaDB

### SSH 沙箱

- 安全的远程命令执行
- 命令白名单/黑名单过滤
- 超时控制和输出截断
- 文件上传/下载

### ReAct Agent

- 基于 LangGraph 的状态工作流
- 自动推理-行动循环
- 上下文压缩机制
- 死循环检测

## 📖 API 文档

启动服务后访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

主要 API 端点：

| 端点 | 方法 | 描述 |
|------|------|------|
| `/analyze` | POST | 题目分析 |
| `/suggestion` | POST | 解题建议 |
| `/api/solve` | POST | 自动解题 |
| `/rag/query` | POST | RAG 检索 |
| `/rag/upload` | POST | 上传文档 |
| `/rag/rebuild` | POST | 重建索引 |
| `/ssh/execute` | POST | 执行命令 |

## 🔑 支持的 LLM 服务

| 服务商 | API 地址 | 模型 |
|--------|----------|------|
| DeepSeek | https://api.deepseek.com | deepseek-chat |
| OpenAI | https://api.openai.com/v1 | gpt-4 |
| 通义千问 | https://dashscope.aliyuncs.com/compatible-mode/v1 | qwen-turbo |
| 智谱 AI | https://open.bigmodel.cn/api/paas/v4 | glm-4 |
| Ollama | http://localhost:11434/v1 | llama3 |

## 📚 文档

- [系统文档](docs/系统文档.md) - 详细的系统架构和模块说明
- [外部资源](docs/外部资源.md) - 模型、API 等外部资源清单
- [改进建议](docs/改进建议.md) - 论文与实际项目的差异分析

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 提交 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- [LangChain](https://langchain.com/) - LLM 应用框架
- [Docling](https://github.com/docling-project/docling) - 文档解析
- [Chonkie](https://github.com/chonkie-inc/chonkie) - 智能分块
- [ChromaDB](https://www.trychroma.com/) - 向量数据库
- [DeepSeek](https://deepseek.com/) - 大语言模型服务

## ⚠️ 免责声明

本项目仅供学习和研究目的。请勿将本工具用于任何非法活动或违反 CTF 竞赛规则的行为。使用本工具所产生的一切后果由使用者自行承担。

---

**Star ⭐ 本项目以获取最新更新！**



set HF_ENDPOINT=https://hf-mirror.com
set HF_HUB_OFFLINE=0
python -c "from huggingface_hub import snapshot_download; snapshot_download('minishlab/potion-base-8M', cache_dir=r'models')"