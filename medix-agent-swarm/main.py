#!/usr/bin/env python3
"""
MediX多智能体医疗助手 - 主入口
交互式对话；可选 -v / --verbose 开启详细日志
"""
import asyncio
import sys
import os
import time
from pathlib import Path
from loguru import logger

if sys.platform == 'win32':
    import ctypes
    ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    ctypes.windll.kernel32.SetConsoleCP(65001)
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from swarm import process_with_swarm


def setup_logger(verbose: bool = False):
    logger.remove()
    if verbose:
        logger.add(
            sys.stderr,
            format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
            level="DEBUG"
        )
    else:
        logger.add(
            sys.stderr,
            format="<level>{level: <8}</level> | <level>{message}</level>",
            level="INFO"
        )


async def interactive_mode():
    print("\n" + "=" * 60)
    print(" " * 15 + "MediX 多智能体医疗助手")
    print(" " * 15 + "智能群体协作系统")
    print("=" * 60 + "\n")

    print("[*] 使用说明：")
    print("  - 直接输入您的健康问题")
    print("  - 系统会自动判断使用单Agent还是多Agent协作")
    print("  - 输入 'exit' 或 'quit' 退出")
    print("  - 输入 'clear' 清屏")
    print("  - 输入 'help' 查看帮助")
    print("\n" + "-" * 60 + "\n")

    conversation_count = 0

    import uuid
    from datetime import datetime
    session_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:8]}"
    logger.info(f"Interactive session started with session_id: {session_id}")

    while True:
        try:
            user_input = input("[?] 您的问题：").strip()

            if not user_input:
                continue

            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n[*] 感谢使用，祝您健康！\n")
                break

            if user_input.lower() == 'clear':
                print("\033[2J\033[H")
                continue

            if user_input.lower() == 'help':
                print("\n[*] 帮助信息：")
                print("  exit/quit - 退出程序")
                print("  clear     - 清屏")
                print("  help      - 显示帮助")
                print("  其他输入  - 作为健康问题进行咨询\n")
                continue

            conversation_count += 1
            print(f"\n[+] 智能协作系统启动中... (第 {conversation_count} 次咨询)\n")

            start_time = time.time()
            result = await process_with_swarm(user_input, session_id=session_id)
            end_time = time.time()

            execution_time = end_time - start_time

            if result.get('swarm_enabled'):
                agents_count = len(result.get('agents_involved', []))
                timeout_occurred = result.get('timeout_occurred', False)

                if timeout_occurred and agents_count == 0:
                    print(f"[!] 群体智能模式：系统超时，所有Agent未完成")
                elif timeout_occurred:
                    print(f"[!] 群体智能模式：{agents_count} 个Agent完成（部分超时）")
                else:
                    print(f"[Swarm] 群体智能模式：{agents_count} 个Agent协作")
            else:
                print(f"[Agent] 单Agent模式")

            print(f"[Time] 执行时间：{execution_time:.2f} 秒")

            print("\n[Answer] 回答：")
            print("-" * 60)
            print(result['answer'])
            print("-" * 60)

            if result.get('suggestions'):
                print(f"\n[Tips] 核心建议 ({len(result['suggestions'])}条)：")
                for i, suggestion in enumerate(result['suggestions'], 1):
                    print(f"  {i}. {suggestion}")

            print(f"\n{result['disclaimer']}")
            print("\n" + "=" * 60 + "\n")

        except KeyboardInterrupt:
            print("\n\n[*] 检测到中断信号，退出程序...\n")
            break
        except Exception as e:
            logger.error(f"处理请求时出错: {e}")
            print(f"\n[Error] 抱歉，处理您的问题时出现错误：{e}\n")


def main():
    verbose = '-v' in sys.argv or '--verbose' in sys.argv
    setup_logger(verbose)

    try:
        asyncio.run(interactive_mode())
    except Exception as e:
        logger.error(f"程序运行出错: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
