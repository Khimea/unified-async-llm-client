import os

from clients import AnthropicClient, OpenAIClient


class AsyncLLMManager:
    # leo del .env q proveedor quiero usar
    def __init__(self, config):
        self.config = config
        self.provider = os.getenv("LLM_PROVIDER", "openai").lower()

    # segun el proveedor devuelvo un cliente u otro (factory)
    # asi el main no se entera cual es
    # si falta algo tiro ValueError
    def get_client(self):
        if self.provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            model = os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
            client_class = OpenAIClient
        elif self.provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            model = os.getenv("ANTHROPIC_MODEL") or "claude-opus-5-5"
            client_class = AnthropicClient
        else:
            raise ValueError(f"LLM_PROVIDER tiene que ser openai o anthropic, no '{self.provider}'")

        if not api_key:
            raise ValueError("Falta la API key en el .env")

        return client_class(api_key, model, self.config)
