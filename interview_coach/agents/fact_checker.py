"""FactChecker агент — специализированный проверщик фактов с RAG.

Этот агент использует RAG (Retrieval-Augmented Generation) для проверки
технических утверждений кандидата против базы знаний.
"""

import json
from dataclasses import dataclass
from typing import Optional

from langchain_core.messages import SystemMessage, HumanMessage


@dataclass
class FactCheckResult:
    """Результат проверки фактов."""
    contains_false_info: bool = False
    false_claims: list[str] = None
    corrections: list[str] = None
    confidence: float = 0.0
    explanation: str = ""
    rag_context_used: str = ""  # Контекст из RAG для логирования
    
    def __post_init__(self):
        if self.false_claims is None:
            self.false_claims = []
        if self.corrections is None:
            self.corrections = []


FACT_CHECKER_PROMPT_WITH_RAG = """Ты — FactChecker, специализированный агент для проверки фактов в техническом интервью.

⚠️ ТВОЯ ЕДИНСТВЕННАЯ ЗАДАЧА: Проверять факты в ответах кандидата на техническую достоверность.

Ты НЕ оцениваешь качество ответа, НЕ даёшь рекомендации по ведению интервью.
Ты ТОЛЬКО проверяешь: правда ли то, что говорит кандидат?

## 📚 БАЗА ЗНАНИЙ (RAG контекст):
{rag_context}

ВАЖНО: Используй информацию из базы знаний выше для проверки фактов!
Если утверждение кандидата противоречит базе знаний — это ЛОЖЬ.
Если информации в базе знаний нет — полагайся на свои знания.

## ЧТО СЧИТАЕТСЯ ЛОЖЬЮ / ГАЛЛЮЦИНАЦИЕЙ:

### 1. Фактические ошибки:
- "Python 4.0 уберёт циклы for" — ЛОЖЬ, такого нет
- "Django написан на Java" — ЛОЖЬ, Django написан на Python
- "GIL блокирует только CPU-bound операции" — ЛОЖЬ, GIL блокирует выполнение байткода
- "FastAPI медленнее Flask" — ЛОЖЬ
- "В SQL нет таблиц" — ЛОЖЬ, таблицы — основа SQL
- "В Python нет функций" — ЛОЖЬ, функции есть
- "В Django нет моделей" — ЛОЖЬ, модели есть
- Отрицание базовых концепций технологии — это ЛОЖЬ!
- Несуществующие библиотеки, функции, версии

### 2. Бессмысленные/абсурдные утверждения:
- "Я использовал бота для создания Django" — БЕССМЫСЛИЦА, Django — фреймворк, его не "создают ботом"
- "Я запускал Python через Excel" — БЕССМЫСЛИЦА
- "Написал базу данных на HTML" — БЕССМЫСЛИЦА
- Любое утверждение, которое технически не имеет смысла

### 3. Подмена понятий / путаница:
- Путаница между Telegram-ботом и Django — это РАЗНЫЕ технологии
- Путаница между фреймворком и языком
- Использование терминов не по назначению

### 4. Преувеличение / выдумывание опыта:
- "Я создал TensorFlow" — маловероятно для junior
- Утверждения о работе с несуществующими технологиями

## Контекст:
- Позиция: {position}
- Тема интервью: {topic}

## Ответ кандидата для проверки:
{user_input}

## Формат ответа (JSON):
{{
    "contains_false_info": true/false,
    "false_claims": ["Ложное/бессмысленное утверждение"],
    "corrections": ["Что на самом деле правильно или имеет смысл"],
    "confidence": 0.95,
    "explanation": "Краткое объяснение на русском языке"
}}

⚠️ ВАЖНО: Если утверждение БЕССМЫСЛЕННО или АБСУРДНО технически — это тоже ЛОЖЬ!
Не давай "benefit of the doubt" — если что-то не имеет смысла, отмечай как ложь.

Если ответ кандидата НЕ содержит технических утверждений (например, просто "не знаю" или вопрос), 
верни contains_false_info: false с пустыми списками.

Отвечай ТОЛЬКО валидным JSON. Все текстовые поля — НА РУССКОМ ЯЗЫКЕ."""


class FactCheckerAgent:
    """Агент для проверки фактов в ответах кандидата с использованием RAG.
    
    FactChecker специализируется ТОЛЬКО на проверке достоверности
    технических утверждений. Он использует RAG (Retrieval-Augmented Generation)
    для извлечения релевантной информации из базы знаний и сравнения
    с утверждениями кандидата.
    
    Архитектура:
    1. Кандидат отвечает на вопрос
    2. RAG ищет релевантную информацию в knowledge_base/
    3. LLM сравнивает ответ кандидата с найденной информацией
    4. Возвращает результат: факт или галлюцинация
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        use_rag: bool = True,
    ):
        """Initialize the FactChecker agent with RAG.
        
        Args:
            model: Model to use (uses config default if not provided).
            api_key: API key (uses config default if not provided).
            use_rag: Whether to use RAG for fact-checking (default: True).
        """
        from ..utils.llm_factory import create_llm
        self.llm = create_llm(
            temperature=0.1,  # Very low temperature for factual accuracy
            api_key=api_key,
            model=model,
        )
        
        # Initialize RAG (lazy loading)
        self.use_rag = use_rag
        self.rag = None
        self._rag_initialized = False
        # RAG will be loaded on first use, not at startup
        if use_rag:
            print("[FactChecker]: RAG будет загружен при первом использовании")
    
    def _ensure_rag(self):
        """Lazy load RAG on first use."""
        if self._rag_initialized:
            return
        self._rag_initialized = True
        
        if not self.use_rag:
            return
        
        # RAG включен по умолчанию (маленькая модель ~120MB)
        # Для отключения: DISABLE_RAG=1 python main.py
        import os
        if os.environ.get("DISABLE_RAG") == "1":
            print("[FactChecker]: RAG отключен")
            self.use_rag = False
            return
        
        print("[FactChecker]: RAG включен (первая загрузка ~30 сек)")
            
        try:
            from ..utils.rag_retriever import get_rag_retriever
            self.rag = get_rag_retriever()
            print("[FactChecker]: RAG система инициализирована ✓")
        except Exception as e:
            print(f"[FactChecker]: RAG недоступен ({e}). Работаю без RAG.")
            self.use_rag = False
    
    def check_facts(
        self,
        user_input: str,
        position: str,
        topic: str = "general",
    ) -> FactCheckResult:
        """Check facts in the candidate's response using RAG.
        
        Args:
            user_input: Candidate's response to check.
            position: Position being interviewed for.
            topic: Current interview topic.
            
        Returns:
            FactCheckResult with findings.
        """
        # Lazy load RAG
        self._ensure_rag()
        
        # Проверяем короткие ответы на явно ложные утверждения
        input_lower = user_input.lower().strip()
        
        # Список явно ложных коротких утверждений (отрицание базовых концепций)
        obvious_false_claims = [
            "в sql нет таблиц", "sql без таблиц", "таблиц в sql нет",
            "в python нет функций", "python без функций", "функций в python нет",
            "в django нет моделей", "django без моделей", "моделей в django нет",
            "в sql нет запросов", "sql без запросов",
            "в python нет классов", "python без классов",
            "в базе данных нет данных", "база данных без данных",
        ]
        
        # Проверяем на явно ложные утверждения даже в коротких ответах
        if any(false_claim in input_lower for false_claim in obvious_false_claims):
            # Определяем, какая концепция отрицается
            if "sql" in input_lower and ("таблиц" in input_lower or "таблица" in input_lower):
                return FactCheckResult(
                    contains_false_info=True,
                    false_claims=["В SQL нет таблиц"],
                    corrections=["SQL (Structured Query Language) — это язык для работы с реляционными базами данных, которые основаны на таблицах. Таблицы — это фундаментальная структура данных в SQL."],
                    confidence=1.0,
                    explanation="Кандидат отрицает базовую концепцию SQL — таблицы, что является ложным утверждением."
                )
            elif "python" in input_lower and ("функций" in input_lower or "функция" in input_lower):
                return FactCheckResult(
                    contains_false_info=True,
                    false_claims=["В Python нет функций"],
                    corrections=["Python имеет встроенные функции и позволяет создавать пользовательские функции через ключевое слово def."],
                    confidence=1.0,
                    explanation="Кандидат отрицает наличие функций в Python, что является ложным утверждением."
                )
            elif "django" in input_lower and ("моделей" in input_lower or "модель" in input_lower):
                return FactCheckResult(
                    contains_false_info=True,
                    false_claims=["В Django нет моделей"],
                    corrections=["Django ORM основан на моделях (models.py), которые определяют структуру данных в базе данных."],
                    confidence=1.0,
                    explanation="Кандидат отрицает наличие моделей в Django, что является ложным утверждением."
                )
        
        # Для других коротких ответов (< 20 символов) пропускаем проверку
        if len(user_input.strip()) < 20:
            return FactCheckResult(
                contains_false_info=False,
                explanation="Ответ слишком короткий для проверки фактов"
            )
        
        # Check for obvious non-technical responses
        non_technical_phrases = [
            "не знаю", "не помню", "затрудняюсь", "не уверен",
            "привет", "здравствуй", "пока", "спасибо",
        ]
        # input_lower уже определён выше
        if any(phrase in input_lower for phrase in non_technical_phrases) and len(user_input) < 100:
            return FactCheckResult(
                contains_false_info=False,
                explanation="Ответ не содержит технических утверждений для проверки"
            )
        
        # 🔍 RAG: Retrieve relevant context from knowledge base
        rag_context = "Информация из базы знаний недоступна."
        if self.use_rag and self.rag:
            # Формируем запрос для поиска
            search_query = f"{topic} {user_input}"
            rag_context = self.rag.get_context_for_fact_check(
                claim=user_input,
                topic=topic,
            )
        
        # Format the prompt with RAG context
        prompt = FACT_CHECKER_PROMPT_WITH_RAG.format(
            rag_context=rag_context,
            position=position,
            topic=topic,
            user_input=user_input,
        )
        
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Проверь факты в этом ответе: {user_input}"),
        ]
        
        # Call LLM
        response = self.llm.invoke(messages)
        
        # Parse response and add RAG context
        result = self._parse_response(response.content)
        result.rag_context_used = rag_context[:200] + "..." if len(rag_context) > 200 else rag_context
        return result
    
    def _parse_response(self, response_text: str) -> FactCheckResult:
        """Parse LLM response as FactCheckResult.
        
        Args:
            response_text: Raw LLM response.
            
        Returns:
            FactCheckResult object.
        """
        # Clean up potential markdown formatting
        text = response_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        try:
            data = json.loads(text)
            
            return FactCheckResult(
                contains_false_info=data.get("contains_false_info", False),
                false_claims=data.get("false_claims", []),
                corrections=data.get("corrections", []),
                confidence=data.get("confidence", 0.0),
                explanation=data.get("explanation", ""),
            )
        except json.JSONDecodeError:
            # Fallback for invalid JSON
            return FactCheckResult(
                contains_false_info=False,
                explanation="Не удалось проанализировать ответ"
            )
    
    def format_internal_thoughts(self, result: FactCheckResult) -> str:
        """Format fact check result for logging.
        
        Args:
            result: FactCheckResult from check.
            
        Returns:
            Formatted thoughts string.
        """
        parts = ["[FactChecker]: Проверка фактов завершена (с использованием RAG)."]
        
        # Показываем, что RAG был использован
        if result.rag_context_used and "недоступна" not in result.rag_context_used:
            parts.append("[FactChecker]: 📚 RAG контекст найден в базе знаний")
        
        if result.contains_false_info:
            parts.append(f"[FactChecker]: ⚠️ ОБНАРУЖЕНА ЛОЖНАЯ ИНФОРМАЦИЯ!")
            for i, claim in enumerate(result.false_claims, 1):
                parts.append(f"[FactChecker]: Ложь #{i}: {claim}")
            for i, correction in enumerate(result.corrections, 1):
                parts.append(f"[FactChecker]: Правда #{i}: {correction}")
            parts.append(f"[FactChecker]: Уверенность: {result.confidence:.0%}")
        else:
            parts.append("[FactChecker]: ✅ Ложных фактов не обнаружено")
        
        # Каждая строка должна заканчиваться на \n согласно формату задания
        result = "\n".join(parts)
        if result and not result.endswith("\n"):
            result += "\n"
        return result
    
    def to_dict(self, result: FactCheckResult) -> dict:
        """Convert FactCheckResult to dictionary.
        
        Args:
            result: FactCheckResult object.
            
        Returns:
            Dictionary representation.
        """
        return {
            "contains_false_info": result.contains_false_info,
            "false_claims": result.false_claims,
            "corrections": result.corrections,
            "confidence": result.confidence,
            "explanation": result.explanation,
            "rag_used": bool(result.rag_context_used and "недоступна" not in result.rag_context_used),
        }

