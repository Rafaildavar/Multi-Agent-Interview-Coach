"""Конфигурация системы интервью."""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Конфигурация приложения."""
    
    # LLM Provider
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    
    # OpenAI
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")
    
    # Mistral
    MISTRAL_API_KEY: str = os.getenv("MISTRAL_API_KEY", "")
    MISTRAL_MODEL: str = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
    
    # Interview settings
    MAX_TURNS: int = int(os.getenv("MAX_TURNS", "15"))
    DEFAULT_DIFFICULTY: int = int(os.getenv("DEFAULT_DIFFICULTY", "2"))
    
    # Difficulty range
    MIN_DIFFICULTY: int = 1
    MAX_DIFFICULTY: int = 5
    
    # Stop commands
    STOP_COMMANDS: list[str] = [
        "стоп интервью",
        "стоп игра", 
        "завершить интервью",
        "конец интервью",
        "давай фидбэк",
        "stop interview",
        "end interview",
    ]
    
    @classmethod
    def get_api_key(cls) -> str:
        """Возвращает API ключ в зависимости от провайдера."""
        if cls.LLM_PROVIDER == "mistral":
            return cls.MISTRAL_API_KEY
        return cls.OPENAI_API_KEY
    
    @classmethod
    def get_model(cls) -> str:
        """Возвращает название модели в зависимости от провайдера."""
        if cls.LLM_PROVIDER == "mistral":
            return cls.MISTRAL_MODEL
        return cls.OPENAI_MODEL
    
    @classmethod
    def validate(cls) -> bool:
        """Проверяет валидность конфигурации."""
        api_key = cls.get_api_key()
        if not api_key:
            provider = cls.LLM_PROVIDER.upper()
            key_name = "MISTRAL_API_KEY" if provider == "mistral" else "OPENAI_API_KEY"
            raise ValueError(f"{key_name} не установлен. Создайте .env файл.")
        return True


config = Config()
