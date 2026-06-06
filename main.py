"""
Local Coding Copilot — main entry point.
Run: python main.py
"""

import asyncio
from agents.supervisor import SupervisorAgent


async def main():
    supervisor = SupervisorAgent()
    print("\n🤖  Local Coding Copilot ready. Type 'exit' to quit, 'reset' to clear history.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() == "exit":
            break
        if user_input.lower() == "reset":
            supervisor.reset()
            print("History cleared.\n")
            continue

        response = await supervisor.run(user_input)
        print(f"\nCopilot: {response}\n")


if __name__ == "__main__":
    asyncio.run(main())
