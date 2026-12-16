import asyncio

from dotenv import load_dotenv

from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


# cargo el .env, pido el cliente y pregunto 2 veces:
# una normal y otra en streaming
async def main():
    load_dotenv()

    config = ModelConfig(temperature=0.7, max_tokens=2048)
    try:
        client = AsyncLLMManager(config).get_client()
    except ValueError as e:
        print(e)
        return

    messages = [ChatMessage(role="user", content="¿Qué es la entropía? Respondé corto.")]

    print(f"Usando {client.model}\n")

    print("--- Normal ---")
    print(await client.generate(messages))

    print("\n--- Streaming ---")
    async for token in client.stream(messages):
        print(token, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
