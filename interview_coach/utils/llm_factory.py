"""Factory для создания LLM моделей (OpenAI или Mistral)."""

from typing import Optional
from langchain_core.language_models.chat_models import BaseChatModel

from ..config import Config


def create_llm(
    temperature: float = 0.7,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
) -> BaseChatModel:
    """Create an LLM instance based on configuration.
    
    Args:
        temperature: Model temperature (0.0 - 1.0).
        api_key: API key (uses config if not provided).
        model: Model name (uses config if not provided).
        provider: LLM provider - "openai" or "mistral" (uses config if not provided).
        
    Returns:
        LangChain chat model instance.
    """
    provider = provider or Config.LLM_PROVIDER
    api_key = api_key or Config.get_api_key()
    model = model or Config.get_model()
    
    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(
            model=model,
            api_key=api_key,
            temperature=temperature,
            timeout=300,  # 5 минут таймаут
            max_retries=3,  # Стандартное количество попыток
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=temperature,
            timeout=120,
            max_retries=3,
        )

