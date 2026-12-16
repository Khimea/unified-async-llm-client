from abc import ABC, abstractmethod

import anthropic
import httpx2
import openai


class BaseLLMClient(ABC):
    # aca guardo lo q usan todos: key, modelo y config
    def __init__(self, api_key, model, config):
        self.api_key = api_key
        self.model = model
        self.config = config

    # todos los clientes tienen q tener generate (respuesta entera)
    # si la clase hija no lo hace, python no te deja crearla
    @abstractmethod
    async def generate(self, messages):
        pass

    # y stream (de a pedacitos). el yield es para q sea generador
    @abstractmethod
    async def stream(self, messages):
        yield ""


class OpenAIClient(BaseLLMClient):
    # creo el cliente ASYNC, si uso el comun se traba todo
    def __init__(self, api_key, model, config):
        super().__init__(api_key, model, config)
        self.client = openai.AsyncOpenAI(api_key=api_key)

    # mando los mensajes y espero la respuesta con await
    # model_dump pasa el objeto de pydantic a diccionario
    # si falla devuelvo un texto, asi no se rompe
    # ojo con el orden de los except, APIError va ultimo xq agarra todo
    async def generate(self, messages):
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[m.model_dump() for m in messages],
                temperature=self.config.temperature,
                max_completion_tokens=self.config.max_tokens,
            )
            return response.choices[0].message.content
        except openai.AuthenticationError:
            return "Error: la API key no es válida"
        except openai.RateLimitError:
            return "Error: llegaste al límite de uso (o no tenés saldo)"
        except openai.APIConnectionError:
            return "Error: no se pudo conectar, revisá tu internet"
        except openai.APIError as e:
            return f"Error de la API: {e}"

    # lo mismo pero con stream=True, va llegando de a chunks
    # algunos vienen vacios x eso el if
    # httpx2 es por si se corta internet a la mitad
    async def stream(self, messages):
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[m.model_dump() for m in messages],
                temperature=self.config.temperature,
                max_completion_tokens=self.config.max_tokens,
                stream=True,
            )
            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except openai.AuthenticationError:
            yield "Error: la API key no es válida"
        except openai.RateLimitError:
            yield "Error: llegaste al límite de uso (o no tenés saldo)"
        except (openai.APIConnectionError, httpx2.HTTPError):
            yield "Error: no se pudo conectar, revisá tu internet"
        except openai.APIError as e:
            yield f"Error de la API: {e}"


class AnthropicClient(BaseLLMClient):
    # igual q openai pero con anthropic
    def __init__(self, api_key, model, config):
        super().__init__(api_key, model, config)
        self.client = anthropic.AsyncAnthropic(api_key=api_key)

    # anthropic no quiere el system junto con los mensajes, lo separo
    def separar_system(self, messages):
        system = ""
        chat = []
        for m in messages:
            if m.role == "system":
                system += m.content
            else:
                chat.append(m.model_dump())
        return system, chat

    # respuesta entera. viene en bloques y junto solo los de texto
    # temperature no se manda, la api ya no la acepta
    async def generate(self, messages):
        system, chat = self.separar_system(messages)
        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=self.config.max_tokens,
                system=system,
                messages=chat,
            )
            text = ""
            for block in response.content:
                if block.type == "text":
                    text += block.text
            return text
        except anthropic.AuthenticationError:
            return "Error: la API key no es válida"
        except anthropic.RateLimitError:
            return "Error: llegaste al límite de uso (o no tenés saldo)"
        except anthropic.APIConnectionError:
            return "Error: no se pudo conectar, revisá tu internet"
        except anthropic.APIError as e:
            return f"Error de la API: {e}"

    # stream: text_stream ya trae el texto solo, mas facil q openai
    # el async with cierra la conexion cuando termina
    async def stream(self, messages):
        system, chat = self.separar_system(messages)
        try:
            async with self.client.messages.stream(
                model=self.model,
                max_tokens=self.config.max_tokens,
                system=system,
                messages=chat,
            ) as response:
                async for text in response.text_stream:
                    yield text
        except anthropic.AuthenticationError:
            yield "Error: la API key no es válida"
        except anthropic.RateLimitError:
            yield "Error: llegaste al límite de uso (o no tenés saldo)"
        except (anthropic.APIConnectionError, httpx2.HTTPError):
            yield "Error: no se pudo conectar, revisá tu internet"
        except anthropic.APIError as e:
            yield f"Error de la API: {e}"
