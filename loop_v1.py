import json
from datetime import datetime

#工具集定义

Tools = [

    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前的日期和时间,当你需要知道现在几点,今天几号,当日日期时使用此工具",
            "paraments":{
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }

]
import os 
from openai import OpenAI
from dotenv import load_dotenv
# 从rog-project 复用API密钥
load_dotenv('/Users/ns/Projects/AI工程/rag-project/.env')
client = OpenAI(
    api_key = os.getenv("DEEPSEEK_API_KEY"),
    base_url = "https://api.deepseek.com"
)

def excute_tool(tool_name, arguments):
    """根据tool_name分发到真正的python函数"""
    if tool_name == "get_current_time":
        return datetime.now().isoformat(timespec="seconds")
    


    else:
        return json.dumps({"error": f"未知工具 : {tool_name}"})
    
# 初始对话:系统提示 + 用户问题
messages = [
    {"role": "system","content": "你是 Hermes, 一个有用的AI助手,你可以调用工具完成任务."},
    {"role":"user","content": "现在几点了?今天是什么日期?"}
]

print("=" * 50)
print("Agent Loop 开始")
print("=" *  50)

turn = 0
while True:
    turn +=1
    print(f"\n--- 第 {turn} 轮 ---")
    # 调用LLM,传入当前message和可用工具列表
    response = client.chat.completions.create(
        model = "deepseek-chat",
        messages = messages,
        tools = Tools
    )

    msg = response.choices[0].message

    # 情况1:LLM调用工具
    if msg.tool_calls:
        print(f" LLM决定调用工具: {msg.tool_calls[0].function.name}")

        # 把LLM的tool_calls相应加入对话
        messages.append(msg)

        # 执行每个工具调用
        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            result = excute_tool(name,args)
            print(f" 工具返回: {result}")

            # 工具结果返回 message
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })
    # 情况2: LLM直接回答(没有tool_calls)
    else:
        print(f"LLM最终回答: {msg.content}")
        print("=" * 50)
        print("Agent loop 结束")
        break

