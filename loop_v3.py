"""
loop_v3.py — RAG Agent 最小内核
===============================
从 loop_v2.py（4 个通用工具）升级，加入第 5 个工具 search_knowledge。
Agent 现在能搜索向量知识库（ChromaDB + bge 中文模型），
读完检索结果后生成答案 —— 这是「rag-agent」的最底层引擎。

架构：TOOLS（LLM看的说明书） + execute_tool（真正干活的手） + while True（心跳循环）
"""

import json
import os
import subprocess
from datetime import datetime

# ── 第三方库 ───────────────────────────────────────────────
from openai import OpenAI                     # DeepSeek API（兼容 OpenAI 协议）
from dotenv import load_dotenv                # 从 .env 读密钥，不硬编码
import chromadb                               # 向量数据库客户端，存着 1683 块年报文本
from sentence_transformers import SentenceTransformer  # 把文字变成 384 维向量

# ── 初始化 ─────────────────────────────────────────────────
# 从 rag-project 复用 API 密钥（DeepSeek 和 ChromaDB 共用同一个 .env）
load_dotenv('/Users/ns/Projects/AI工程/rag-project/.env')

# DeepSeek 客户端（LLM 的大脑）
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"       # 不是 openai.com，是关键区别
)

# Embedding 模型（把文字变成向量的「翻译官」）
# bge-small-zh-v1.5：中文语义模型，384 维，轻量但中文效果很好
# local_files_only=True：强制离线加载，不走网络（模型已缓存到本地）
os.environ["HF_HUB_OFFLINE"] = "1"
embed_model = SentenceTransformer(
    "BAAI/bge-small-zh-v1.5",
    local_files_only=True
)

# ChromaDB 向量数据库（连接 rag-project 已建好的知识库）
# 路径：rag-project/backend/chroma_data/，存着 3 份年报的 1683 个文本块
chroma_path = '/Users/ns/Projects/AI工程/rag-project/backend/chroma_data'
chroma_client = chromadb.PersistentClient(path=chroma_path)
collection = chroma_client.get_collection(name="annual_reports")


# ╔══════════════════════════════════════════════════════════╗
# ║  零件 1：TOOLS — 给 LLM 看的「工具说明书」              ║
# ║  这些 JSON 一行 Python 都没执行，纯粹是给 LLM 看的文档   ║
# ╚══════════════════════════════════════════════════════════╝

TOOLS = [

    # 工具 1：获取当前时间
    # 为什么需要？LLM 自己不知道现在几点，必须通过工具获取
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前的日期和时间，当你需要知道现在几点、今天几号时使用此工具",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []                    # 不需要任何参数
            }
        }
    },

    # 工具 2：读文件
    # LLM 看到这个定义就知道「要读文件 → 调 read_file → 传 path」
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取指定文件的内容，传入绝对路径，返回文件全部文本",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件的绝对路径"
                    }
                },
                "required": ["path"]              # path 必填
            }
        }
    },

    # 工具 3：写文件
    # LLM 调这个工具就能创建或覆盖文件
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "创建或覆盖写入文件，传入绝对路径和要写入的内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件的绝对路径"
                    },
                    "content": {
                        "type": "string",
                        "description": "要写入文件的完整内容"
                    }
                },
                "required": ["path", "content"]   # 两个都必填
            }
        }
    },

    # 工具 4：执行 Shell 命令
    # 最强大的工具 —— Agent 能操作整个系统
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "执行一条 shell 命令，返回 stdout 和 stderr。用于运行脚本、查看目录、安装包等",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "要执行的 shell 命令"
                    }
                },
                "required": ["command"]
            }
        }
    },

    # ── ★ 工具 5：搜索知识库（v3 新增，这就是 rag-agent 的核心）──
    # LLM 不知道年报里有什么，必须通过这个工具去查
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "在向量知识库中搜索与用户问题最相关的文档片段。"
                           "当用户询问事实性信息（如财报数据、公司信息）时，"
                           "你必须使用此工具检索知识库，而不是凭记忆回答。"
                           "返回最相关的 top-3 文档片段及其来源。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "用户的搜索问题，用完整的自然语言表达"
                    }
                },
                "required": ["query"]             # query 必填
            }
        }
    }
]


# ╔══════════════════════════════════════════════════════════╗
# ║  零件 2：execute_tool — 真正干活的手                    ║
# ║  LLM 只能说「我想调 X 工具」，这里才是真正执行的 Python  ║
# ║  设计原则：永远不抛异常，所有错误都转成字符串返回给 LLM  ║
# ╚══════════════════════════════════════════════════════════╝

def execute_tool(tool_name, arguments):
    """
    根据 LLM 决定的 tool_name，分发到对应的 Python 函数执行。

    参数:
        tool_name: str  — LLM 输出的工具名，如 "read_file"
        arguments: dict — LLM 填的参数，如 {"path": "/tmp/test.py"}

    返回:
        str — 工具执行结果，直接塞回 messages 给 LLM 看
    """

    # ── 工具 1：获取当前时间 ──
    if tool_name == "get_current_time":
        return datetime.now().isoformat(timespec="seconds")
        # isoformat: 输出 "2026-06-09T15:30:00"，ISO 8601 国际标准格式

    # ── 工具 2：读文件 ──
    elif tool_name == "read_file":
        path = arguments.get("path", "")
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            # 截断防御：防止把几十 MB 的日志文件塞进 messages
            # 5000 字符 ≈ 2500 个汉字，足够 LLM 理解文件内容
            if len(content) > 5000:
                content = content[:5000] + f"\n\n... (文件共 {len(content)} 字符，已截断)"
            return content
        except FileNotFoundError:
            # 文件不存在时返回错误信息，而非让程序崩溃
            # LLM 看到这个错误后可以换一个路径重试
            return json.dumps({"error": f"文件不存在: {path}"})
        except Exception as e:
            return json.dumps({"error": str(e)})

    # ── 工具 3：写文件 ──
    elif tool_name == "write_file":
        path = arguments.get("path", "")
        content = arguments.get("content", "")
        try:
            # 自动创建父目录。LLM 可能写 /a/b/c.py 但 /a/b/ 不存在
            # os.path.dirname("/a/b/c.py") → "/a/b"
            # "" or "." → 如果是相对路径就建在当前目录
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            # 返回确认信息，LLM 需要看到反馈才知道写入成功
            return json.dumps({"ok": True, "path": path, "bytes": len(content)})
        except Exception as e:
            return json.dumps({"error": str(e)})

    # ── 工具 4：执行 Shell 命令 ──
    elif tool_name == "terminal":
        cmd = arguments.get("command", "")
        try:
            result = subprocess.run(
                cmd,
                shell=True,              # 通过 /bin/sh 执行，支持管道和通配符
                capture_output=True,     # 抓取 stdout 和 stderr，不直接打印
                text=True,               # 返回 str 而非 bytes，LLM 可读
                timeout=30               # 30 秒保险丝，防止死循环命令
            )
            output = result.stdout
            if result.stderr:
                output += "\n[stderr]\n" + result.stderr
            # 命令成功但无输出时（如 mkdir），返回退出码
            if not output.strip():
                output = f"(exit_code={result.returncode})"
            return output
        except subprocess.TimeoutExpired:
            return json.dumps({"error": "命令超时（30秒）"})
        except Exception as e:
            return json.dumps({"error": str(e)})

    # ── ★ 工具 5：搜索知识库（v3 新增，rag-agent 的核心） ──
    elif tool_name == "search_knowledge":
        query = arguments.get("query", "")
        try:
            # 步骤 1：把用户问题变成向量
            # bge-small-zh-v1.5 输出 384 维浮点数向量
            # 语义相近的问题 → 向量也相近 → 能搜到相关内容
            query_vector = embed_model.encode(query).tolist()

            # 步骤 2：在 ChromaDB 中做语义检索
            # ChromaDB 内部用余弦相似度比较向量距离
            # n_results=3：返回最相关的 3 个文本块
            results = collection.query(
                query_embeddings=[query_vector],
                n_results=3,
                # include 指定要返回哪些字段
                include=["documents", "metadatas", "distances"]
            )

            # 步骤 3：拼接结果，让 LLM 能看懂
            # ChromaDB 返回的是嵌套列表：results["documents"][0] = ["块1", "块2", "块3"]
            if not results["documents"] or not results["documents"][0]:
                return "知识库中没有找到相关内容。"

            output_parts = []
            for i, (doc, meta, dist) in enumerate(zip(
                results["documents"][0],       # 文本内容
                results["metadatas"][0],       # 元数据（文件名、页码等）
                results["distances"][0]        # 向量距离（越小越相关）
            )):
                # 提取来源信息
                source = meta.get("source", "未知来源")
                # 距离转相关性分数：1.0 = 完全匹配，0.0 = 完全无关
                relevance = max(0, 1.0 - dist) if dist else 0
                output_parts.append(
                    f"[来源 {i+1}] {source} (相关度: {relevance:.2f})\n{doc}"
                )

            # 用分隔线拼接，LLM 能清楚看到每个结果
            return "\n\n---\n\n".join(output_parts)

        except Exception as e:
            return json.dumps({"error": f"知识库搜索失败: {str(e)}"})

    # ── 未知工具兜底 ──
    # 如果 LLM 返回了一个不存在的工具名，至少不会崩溃
    else:
        return json.dumps({"error": f"未知工具: {tool_name}"})


# ╔══════════════════════════════════════════════════════════╗
# ║  零件 3：对话记忆 + Agent Loop                          ║
# ║  messages 是 LLM 的「全部记忆」，每轮只追加不删除        ║
# ║  while True 是心跳 —— LLM 还在调工具就不停               ║
# ╚══════════════════════════════════════════════════════════╝

# 初始对话：系统角色 + 用户问题
# 这个问题会让 LLM 先去搜知识库，再回答
messages = [
    {
        "role": "system",
        "content": (
            "你是 Hermes，一个具有知识检索能力的 AI 助手。"
            "当用户询问事实性问题时，你必须先使用 search_knowledge 工具搜索知识库，"
            "然后基于检索结果回答。不要凭记忆编造数据。"
        )
    },
    {
        "role": "user",
        "content": "茅台2025年的营业收入是多少？同比变化了多少？"
    }
]

# ── Agent Loop 主循环 ────────────────────────────────────
print("=" * 60)
print("RAG Agent Loop v3 — 5 个工具 | 知识库就绪")
print("=" * 60)

turn = 0
while True:
    turn += 1
    print(f"\n--- 第 {turn} 轮 ---")

    # ★ 核心 API 调用：把全部记忆 + 全部工具传给 LLM
    # LLM 在同一轮可以决定：调工具 / 直接回答
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,       # LLM 看到从第一轮到现在的完整历史
        tools=TOOLS              # LLM 看到全部 5 个工具的使用说明
    )

    msg = response.choices[0].message

    # ── 分支 1：LLM 决定调工具 ──
    if msg.tool_calls:
        tool_names = [tc.function.name for tc in msg.tool_calls]
        print(f"  LLM 调用了 {len(msg.tool_calls)} 个工具: {tool_names}")

        # ① 把 LLM 的 tool_calls 响应加入记忆
        #    这一步告诉 LLM：「你说过要调这些工具」
        messages.append(msg)

        # ② 执行每个工具调用
        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            # json.loads：把 LLM 返回的 JSON 字符串转 Python 字典
            # 如 '{"query":"茅台营收"}' → {"query":"茅台营收"}
            args = json.loads(tool_call.function.arguments)
            result = execute_tool(name, args)

            # 打印摘要（太长就截断）
            preview = result[:150].replace("\n", " ")
            print(f"  {name} → {preview}...")

            # ③ 把工具执行结果塞回记忆
            #    这一步告诉 LLM：「这是你调工具得到的结果」
            messages.append({
                "role": "tool",                    # 必须是 "tool"
                "tool_call_id": tool_call.id,      # 必须和调用的 id 对应
                "content": result                  # 工具返回的文本
            })

        # ④ while True 自动继续下一轮 —— LLM 看到工具结果后再判断怎么办

    # ── 分支 2：LLM 直接回答（不调工具了） ──
    else:
        print(f"\n{'='*60}")
        print(f"LLM 最终回答:\n{msg.content}")
        print(f"{'='*60}")
        print(f"\nAgent Loop 结束。共 {turn} 轮。")

        # 统计本轮 messages 的总 token 量（可选，方便调试）
        if hasattr(response, 'usage'):
            print(f"Token 消耗: 输入={response.usage.prompt_tokens}, "
                  f"输出={response.usage.completion_tokens}")
        break
