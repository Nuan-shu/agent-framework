import json
import os
import subprocess
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv

# 从 rag-project 复用 API 密钥
load_dotenv('/Users/ns/Projects/AI工程/rag-project/.env')
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# ── 工具集定义（LLM 看到的「说明书」）──────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前的日期和时间，当你需要知道现在几点、今天几号时使用此工具",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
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
                "required": ["path"]
            }
        }
    },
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
                "required": ["path", "content"]
            }
        }
    },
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
    }
]

# ── 工具执行器（你的「手」）────────────────────────────────────

def execute_tool(tool_name, arguments):
    """根据 tool_name 分发到真正的 Python 函数"""
    
    if tool_name == "get_current_time":
        return datetime.now().isoformat(timespec="seconds")

    elif tool_name == "read_file":
        path = arguments.get("path", "")
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            # 防止大文件撑爆 token，截断到 5000 字符
            if len(content) > 5000:
                content = content[:5000] + f"\n\n... (文件共 {len(content)} 字符，已截断)"
            return content
        except FileNotFoundError:
            return json.dumps({"error": f"文件不存在: {path}"})
        except Exception as e:
            return json.dumps({"error": str(e)})

    elif tool_name == "write_file":
        path = arguments.get("path", "")
        content = arguments.get("content", "")
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return json.dumps({"ok": True, "path": path, "bytes": len(content)})
        except Exception as e:
            return json.dumps({"error": str(e)})

    elif tool_name == "terminal":
        cmd = arguments.get("command", "")
        try:
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=30
            )
            output = result.stdout
            if result.stderr:
                output += "\n[stderr]\n" + result.stderr
            if not output.strip():
                output = f"(exit_code={result.returncode})"
            return output
        except subprocess.TimeoutExpired:
            return json.dumps({"error": "命令超时（30秒）"})
        except Exception as e:
            return json.dumps({"error": str(e)})

    else:
        return json.dumps({"error": f"未知工具: {tool_name}"})

# ── 初始对话 ──────────────────────────────────────────────────

messages = [
    {"role": "system", "content": "你是 Hermes，一个有用的 AI 助手，你可以调用工具完成任务。"},
    {"role": "user", "content": "读取 /Users/ns/Projects/AI工程/agent-framework/loop_v1.py 的内容，然后告诉我这个文件做了什么"}
]

# ── Agent Loop ────────────────────────────────────────────────

print("=" * 50)
print("Agent Loop 开始")
print("=" * 50)

turn = 0
while True:
    turn += 1
    print(f"\n--- 第 {turn} 轮 ---")

    # 调用 LLM，传入当前 messages 和可用工具列表
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        tools=TOOLS
    )

    msg = response.choices[0].message

    # 情况 1：LLM 调用工具
    if msg.tool_calls:
        print(f"  LLM 决定调用工具: {msg.tool_calls[0].function.name}")

        # 把 LLM 的 tool_calls 响应加入对话
        messages.append(msg)

        # 执行每个工具调用
        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            result = execute_tool(name, args)
            print(f"  工具返回: {result[:200]}...")  # 只打印前 200 字符

            # 工具结果塞回 messages
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

    # 情况 2：LLM 直接回答（没有 tool_calls）
    else:
        print(f"  LLM 最终回答: {msg.content}")
        print("=" * 50)
        print("Agent Loop 结束")
        break
