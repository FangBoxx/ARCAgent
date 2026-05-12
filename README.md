# ARC (Academic Retrieval Core)

基于大语言模型的本地学术文献智能检索助手，支持语义搜索与原文精读验证。

## 功能特性

- **语义检索**：基于 `BAAI/bge-m3` 嵌入模型，对本地 PDF 论文进行稠密向量检索
- **精读验证**：针对准确率、F1 分数、mAP 等精确数值，自动调用 `read_pdf_page` 回查原文，避免幻觉
- **引用标注**：回答末尾自动标注来源文件名与页码
- **MCP 支持**：提供 MCP Server，可将检索能力接入 Claude Desktop 等支持 MCP 的客户端
- **流式输出**：最终回答以打字机效果流式呈现

## 项目结构

```
.
├── agent.py          # 主程序：LLM 对话循环与工具调度
├── tools.py          # 工具实现：语义检索 + PDF 页面读取
├── build_db.py       # 向量库构建：将 papers/ 下的 PDF 转为 ChromaDB
├── mcp_server.py     # MCP Server：对外暴露 search_local_papers 能力
├── requirements.txt  # Python 依赖
├── .env              # API 密钥（需自行创建，已加入 .gitignore）
├── papers/           # 存放学术论文 PDF
└── arc_database/     # ChromaDB 向量数据库（运行时自动生成）
```

## 快速开始

### 1. 安装依赖

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置 API 密钥

在项目根目录创建 `.env` 文件：

```bash
MOONSHOT_API_KEY=your_moonshot_api_key_here
```

> 目前默认使用 [Moonshot AI](https://platform.moonshot.cn/)（Kimi）作为底层模型，如需切换其他兼容 OpenAI API 的服务商，修改 `agent.py` 中的 `base_url` 与 `MODEL` 即可。

### 3. 准备论文

将需要检索的学术论文 PDF 放入 `papers/` 目录。

### 4. 构建向量数据库

```bash
python build_db.py
```

首次运行会自动下载 `BAAI/bge-m3` 嵌入模型，并将所有 PDF 切片、向量化后存入 `arc_database/`。

- 如需新增论文，放入 `papers/` 后重新运行即可（会自动覆盖重建）。
- `chunk_size=1200`, `chunk_overlap=200`，可根据论文密度自行调整。

### 5. 启动对话

```bash
python agent.py
```

输入学术问题即可开始检索对话，输入 `quit` 或 `exit` 退出。

## 使用示例

```
==================================================
  ARC (Academic Retrieval Core) 已启动
  输入 'quit' 或 'exit' 退出
==================================================

ARC > 多任务学习中权重分配有哪些方法？

[ARC 思考中] 决定调用工具: search_local_papers
  执行: search_local_papers({'query': 'multi-task learning weight allocation methods', 'top_k': 8})
  工具返回结果长度: 3842 字符

[ARC] 根据检索结果，多任务学习中的权重分配方法主要包括...
（来源：多任务-语义分割+深度估计.pdf 第 3 页）
```

## MCP 集成（可选）

`mcp_server.py` 将 `search_local_papers` 封装为 MCP Tool，可被外部客户端调用。

以 Claude Desktop 为例，在配置中添加：

```json
{
  "mcpServers": {
    "arc-retrieval": {
      "command": "/path/to/venv/bin/python",
      "args": ["/path/to/mcp_server.py"]
    }
  }
}
```

配置后，Claude Desktop 即可通过 MCP 调用本地论文检索。

## 工具说明

| 工具 | 作用 | 调用时机 |
|------|------|----------|
| `search_local_papers` | 语义检索本地论文库，返回相关文本片段及页码 | 用户提问时**第一步**调用 |
| `read_pdf_page` | 读取指定 PDF 的指定页面全文 | 涉及**精确数值**（准确率、F1、mAP 等）时**必须**调用验证 |

## 依赖

- Python >= 3.10
- `openai` — OpenAI API 兼容客户端
- `langchain` / `langchain-community` — PDF 加载与文本分割
- `chromadb` — 向量数据库
- `pymupdf` — PDF 解析
- `sentence-transformers` — 嵌入模型
- `mcp` — MCP Server SDK
- `python-dotenv` — 环境变量管理

## 注意事项

- `.env`、`.DS_Store`、`__pycache__/`、`arc_database/` 等已加入 `.gitignore`，不会进入版本控制。
- 向量数据库 `arc_database/` 体积较大，首次构建后建议保留本地副本，避免重复处理。
- 如需更换嵌入模型，修改 `build_db.py` 与 `tools.py` 中的 `HuggingFaceEmbeddings(model_name=...)` 即可。
