# Agent Framework

自建 AI Agent 框架 — 从零手写 Agent Loop、Tool System、RAG Agent 底层引擎。

## 项目结构

```
agent-framework/
├── loop_v1.py     # Agent Loop 最小原型（76 行，1 个工具）
├── loop_v2.py     # 4 工具 Agent（193 行，迷你版 Hermes）
└── loop_v3.py     # RAG Agent（374 行，5 工具 + ChromaDB 知识检索）
```

## 三代迭代

| 版本 | 行数 | 工具数 | 能力 |
|------|------|--------|------|
| v1 | 76 | 1 | get_current_time — 理解 Agent Loop 基本原理 |
| v2 | 193 | 4 | + read_file / write_file / terminal — 能读代码、改文件、跑命令 |
| v3 | 374 | 5 | + search_knowledge — ChromaDB 向量检索，RAG Agent 底层闭环 |

## 核心架构

```
TOOLS（说明书）        execute_tool（手）
     │                      │
     │    LLM 看完说明书     │
     │    决定调哪个工具      │
     │         │             │
     └────┬────┘             │
          │                  │
     while True ◄────────────┘
          │
     messages → 不断膨胀 → LLM 每轮都能看到全部历史
          │
     LLM 不调工具了 → break → 结束
```

加任何新工具只需两步：TOOLS 加 JSON 定义 + execute_tool 加 elif 分支。Agent Loop 不需改一行。

## 技术栈

- **LLM**：DeepSeek API（openai 兼容协议）
- **向量数据库**：ChromaDB（PersistentClient）
- **Embedding**：bge-small-zh-v1.5（384 维，中文语义模型）
- **知识库**：3 份 A 股年报，1683 个文本块
- **API 密钥管理**：python-dotenv + .env

## RAG Agent 验证（loop_v3.py）

```
问：茅台 2025 年营业收入是多少？
答：1,687.75 亿元，同比 -1.08%
    （茅台酒 +0.39%，系列酒 -9.76%）
```

数据流：LLM → search_knowledge → bge 向量化 → ChromaDB 检索 → 命中 1683 块年报 → LLM 组织答案。

## 前置条件

- Python 3.9+
- DeepSeek API Key（在 `.env` 中配置）
- ChromaDB 知识库（需先运行 rag-project 入库流程）
- sentence-transformers 模型已缓存（bge-small-zh-v1.5）

## 运行

```bash
# Agent Loop 原型
python3 loop_v1.py

# 4 工具 Agent（迷你 Hermes）
python3 loop_v2.py

# RAG Agent（需要 ChromaDB 知识库）
python3 loop_v3.py
```

## License

MIT
