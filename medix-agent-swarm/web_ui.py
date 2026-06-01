#!/usr/bin/env python3
"""
MediX 多智能体医疗助手 - 网页界面
启动后自动打开浏览器，直接在网页中对话
"""
import asyncio
import sys
import os
from pathlib import Path

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import gradio as gr
from swarm import process_with_swarm


def chat_respond(message, history, session_id):
    if not message.strip():
        return "", history

    result = asyncio.run(process_with_swarm(message, session_id=session_id))

    mode = "群体智能模式" if result.get('swarm_enabled') else "单Agent模式"
    agents_count = len(result.get('agents_involved', []))
    timeout = result.get('timeout_occurred', False)

    header = f"**[{mode}]**"
    if result.get('swarm_enabled'):
        header += f" {agents_count}个Agent协作"
        if timeout:
            header += " (部分超时)"

    answer = result.get('answer', '抱歉，未能获取回答')
    suggestions = result.get('suggestions', [])
    disclaimer = result.get('disclaimer', '')

    full_response = f"{header}\n\n{answer}"

    if suggestions:
        full_response += "\n\n**核心建议：**\n"
        for i, s in enumerate(suggestions, 1):
            full_response += f"{i}. {s}\n"

    if disclaimer:
        full_response += f"\n---\n*{disclaimer}*"

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": full_response})
    return "", history


def create_ui():
    import uuid
    from datetime import datetime
    session_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:8]}"

    with gr.Blocks() as demo:
        gr.Markdown(
            """
            # MediX 多智能体医疗助手
            ### 智能群体协作系统 - 输入健康问题即可咨询
            """
        )

        chatbot = gr.Chatbot(height=600)

        with gr.Row():
            msg_input = gr.Textbox(
                placeholder="请输入您的健康问题，例如：高血压怎么治疗？",
                show_label=False,
                scale=9,
                autofocus=True,
            )
            send_btn = gr.Button("发送", variant="primary", scale=1)

        gr.Markdown(
            """
            ---
            **说明：** 系统会自动判断使用单Agent还是多Agent协作(Swarm)模式。
            本系统仅供健康咨询参考，不构成医疗诊断建议。如有紧急情况请立即就医。
            """
        )

        session_id_state = gr.State(value=session_id)

        msg_input.submit(
            chat_respond,
            inputs=[msg_input, chatbot, session_id_state],
            outputs=[msg_input, chatbot],
        )

        send_btn.click(
            chat_respond,
            inputs=[msg_input, chatbot, session_id_state],
            outputs=[msg_input, chatbot],
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        inbrowser=True,
        share=False,
    )
