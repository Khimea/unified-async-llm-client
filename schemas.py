from typing import Literal

from pydantic import BaseModel, Field


# un mensaje. el rol solo puede ser uno de esos 3
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


# config del modelo, pydantic valida los limites
# ge = mayor o igual, le = menor o igual, gt = mayor
class ModelConfig(BaseModel):
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=1024, gt=0)
