"""Interviewer Agent - Conducts the interview dialogue with the candidate.

Вопросы генерируются LLM динамически на основе:
- Позиции и грейда кандидата
- Его опыта
- Предыдущих ответов
- Текущей сложности
"""

from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from ..prompts.templates import INTERVIEWER_SYSTEM_PROMPT, GREETING_PROMPT
from ..graph.state import InterviewState, ObserverOutput, AnswerQuality, InterviewPhase
from ..utils.llm_factory import create_llm


class InterviewerAgent:
    """Agent that conducts the interview dialogue.
    
    The Interviewer is the "visible" agent that:
    1. Generates technical questions dynamically via LLM
    2. Adapts questions to candidate's level and responses
    3. Responds to candidate's questions
    4. Handles off-topic and hallucinations gracefully
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """Initialize the Interviewer agent.
        
        Args:
            model: Model to use (uses config default if not provided).
            api_key: API key (uses config default if not provided).
        """
        self.llm = create_llm(
            temperature=0.7,  # Higher temperature for more natural dialogue
            api_key=api_key,
            model=model,
        )
        self._current_topic: Optional[str] = None
        self._current_question: Optional[str] = None
    
    def _format_conversation_history(self, history: list[dict[str, str]]) -> str:
        """Format conversation history for the prompt.
        
        Args:
            history: List of message dicts with 'role' and 'content'.
            
        Returns:
            Formatted string of conversation.
        """
        if not history:
            return "Начало интервью."
        
        formatted = []
        for msg in history[-10:]:  # Last 10 messages for context
            role = "Кандидат" if msg["role"] == "user" else "Вы"
            formatted.append(f"{role}: {msg['content']}")
        
        return "\n".join(formatted)
    
    def _format_observer_instructions(self, observer_output: Optional[ObserverOutput]) -> str:
        """Format Observer's analysis as instructions.
        
        Args:
            observer_output: Output from the Observer agent.
            
        Returns:
            Formatted instructions string.
        """
        if observer_output is None:
            return "Нет инструкций — начни с приветствия и первого вопроса."
        
        instructions = []
        
        # Quality assessment
        instructions.append(f"Качество ответа кандидата: {observer_output.answer_quality.value}")
        instructions.append(f"Пояснение: {observer_output.quality_explanation}")
        
        # Special situations
        if observer_output.is_hallucination:
            instructions.append("⚠️ ВАЖНО: Кандидат сказал неправду/галлюцинацию! Мягко, но ТВЁРДО исправь его!")
        
        if observer_output.is_off_topic:
            instructions.append("⚠️ Кандидат уходит от темы. Верни его к интервью.")
        
        if observer_output.is_candidate_question:
            instructions.append("ℹ️ Кандидат задал вопрос о компании/работе. ОБЯЗАТЕЛЬНО ответь на него!")
        
        # Action suggestion
        action_hints = {
            "ask_followup": "Задай уточняющий вопрос по текущей теме",
            "next_topic": "Переходи к следующей теме",
            "simplify": "Упрости вопрос или дай подсказку — кандидат затрудняется",
            "clarify": "Попроси кандидата уточнить ответ",
            "answer_question": "Сначала ответь на вопрос кандидата, потом продолжай",
            "correct_hallucination": "Исправь ложную информацию от кандидата",
            "redirect": "Верни кандидата к теме интервью",
        }
        action = observer_output.suggested_action
        instructions.append(f"Рекомендуемое действие: {action_hints.get(action, action)}")
        
        # Specific hints
        if observer_output.suggested_response_hints:
            instructions.append(f"Подсказка: {observer_output.suggested_response_hints}")
        
        return "\n".join(instructions)
    
    def _get_topic_suggestions(self, state: InterviewState) -> str:
        """Get suggested topics based on position and what's already covered.
        
        Args:
            state: Current interview state.
            
        Returns:
            String with topic suggestions for the LLM.
        """
        covered = set(state["topics_covered"])
        position_lower = state["position"].lower()
        
        # Define topics by position
        if any(term in position_lower for term in ["ml", "machine learning", "data scientist", "ai"]):
            all_topics = [
                "bias-variance tradeoff", "метрики классификации (ROC-AUC, PR-AUC, F1)",
                "несбалансированные классы", "кросс-валидация", "feature engineering",
                "градиентный бустинг (XGBoost, LightGBM)", "нейронные сети (backpropagation)",
                "Transformers и attention", "регуляризация в DL", "оптимизаторы (Adam, SGD)",
                "MLOps и data drift", "A/B тесты для ML", "ML pipeline в продакшене",
                "рекомендательные системы", "NLP и embeddings"
            ]
        elif "data engineer" in position_lower:
            all_topics = [
                "SQL оптимизация", "индексы и партиционирование", "ETL пайплайны",
                "хранилища данных (DWH)", "Spark и распределённые вычисления",
                "data quality", "оркестрация (Airflow)", "streaming (Kafka)"
            ]
        elif "backend" in position_lower:
            all_topics = [
                "Python типы данных", "декораторы и контекст-менеджеры", "GIL и многопоточность",
                "async/await", "SQL и ORM", "индексы и оптимизация запросов",
                "REST API дизайн", "микросервисы", "кэширование", "очереди сообщений"
            ]
        else:
            all_topics = [
                "основы программирования", "структуры данных", "алгоритмы",
                "базы данных", "системный дизайн", "работа в команде"
            ]
        
        # Filter out covered topics
        available = [t for t in all_topics if t.lower() not in [c.lower() for c in covered]]
        
        if not available:
            return "Основные темы уже затронуты. Можно углубиться в любую тему или завершить интервью."
        
        return f"Рекомендуемые темы для вопросов: {', '.join(available[:5])}"
    
    def generate_greeting(self, state: InterviewState) -> str:
        """Generate the initial greeting message.
        
        Args:
            state: Current interview state.
            
        Returns:
            Greeting message for the candidate.
        """
        prompt = GREETING_PROMPT.format(
            participant_name=state["participant_name"],
            position=state["position"],
            target_grade=state["target_grade"],
        )
        
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content="Начни интервью"),
        ]
        
        response = self.llm.invoke(messages)
        return response.content
    
    def generate_response(
        self,
        state: InterviewState,
        observer_output: Optional[ObserverOutput] = None,
    ) -> tuple[str, Optional[str], str]:
        """Generate a response to the candidate.
        
        LLM генерирует вопросы динамически на основе контекста!
        
        Args:
            state: Current interview state.
            observer_output: Analysis from the Observer agent.
            
        Returns:
            Tuple of (response_text, topic_of_question, internal_thoughts).
        """
        current_phase = state.get("current_phase", InterviewPhase.TECHNICAL.value)
        
        # Determine what action to take
        should_ask_question = (
            observer_output is None or  # First turn
            observer_output.suggested_action in ["next_topic", "ask_followup"] or
            (observer_output.is_candidate_question and 
             observer_output.suggested_action != "correct_hallucination")
        )
        
        # Get topic suggestions for LLM
        topic_suggestions = self._get_topic_suggestions(state)
        
        # Build instructions for question generation
        if should_ask_question and current_phase != InterviewPhase.ENDING.value:
            question_instruction = f"""
## ТВОЯ ЗАДАЧА — ЗАДАТЬ ВОПРОС:

{topic_suggestions}

**Правила генерации вопроса:**
1. Вопрос должен соответствовать сложности {state['current_difficulty']}/5
2. НЕ ПОВТОРЯЙ уже заданные вопросы: {', '.join(state.get('questions_asked', [])) or 'пока нет'}
3. Вопрос должен быть релевантен позиции: {state['position']}
4. Учитывай опыт кандидата: {state['experience']}
5. Если кандидат ответил плохо — упрости или дай подсказку
6. Если кандидат ответил отлично — усложни или углубись

**Сложность {state['current_difficulty']}/5 означает:**
- 1-2: Базовые вопросы (определения, простые концепции)
- 3: Практические вопросы (как бы ты сделал X, расскажи про опыт)
- 4-5: Продвинутые вопросы (архитектура, trade-offs, edge cases)
"""
        else:
            question_instruction = "Не задавай новый вопрос — отреагируй на сообщение кандидата."
        
        # Format the prompt
        prompt = INTERVIEWER_SYSTEM_PROMPT.format(
            position=state["position"],
            participant_name=state["participant_name"],
            target_grade=state["target_grade"],
            experience=state["experience"],
            current_phase=current_phase,
            current_turn=state["current_turn"],
            current_difficulty=state["current_difficulty"],
            topics_covered=", ".join(state["topics_covered"]) if state["topics_covered"] else "Ещё нет",
            conversation_history=self._format_conversation_history(state["conversation_history"]),
            observer_instructions=self._format_observer_instructions(observer_output),
            next_question=question_instruction,
        )
        
        # Call the LLM
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Ответь на сообщение кандидата: {state['current_user_input']}"),
        ]
        
        response = self.llm.invoke(messages)
        
        # Determine topic from response (simplified - LLM decides)
        topic = self._extract_topic_from_response(state, observer_output)
        
        # Format internal thoughts
        internal_thoughts = self._format_internal_thoughts_llm(observer_output, topic, state)
        
        return response.content, topic, internal_thoughts
    
    def _extract_topic_from_response(
        self,
        state: InterviewState,
        observer_output: Optional[ObserverOutput],
    ) -> Optional[str]:
        """Extract the topic being discussed from context.
        
        Args:
            state: Current state.
            observer_output: Observer analysis.
            
        Returns:
            Topic string or None.
        """
        # Use position to infer general topic area
        position_lower = state["position"].lower()
        
        if any(term in position_lower for term in ["ml", "machine learning", "data scientist"]):
            return "machine_learning"
        elif "data engineer" in position_lower:
            return "data_engineering"
        elif "backend" in position_lower:
            return "backend_development"
        else:
            return "technical"
    
    def _format_internal_thoughts_llm(
        self,
        observer_output: Optional[ObserverOutput],
        topic: Optional[str],
        state: InterviewState,
    ) -> str:
        """Format internal thoughts for logging (LLM-generated questions).
        
        Args:
            observer_output: Observer's analysis.
            topic: General topic area.
            state: Current state.
            
        Returns:
            Formatted internal thoughts string.
        """
        thoughts = []
        
        if observer_output:
            thoughts.append(f"[Interviewer]: Получил анализ от Observer: {observer_output.suggested_action}")
            
            if observer_output.is_hallucination:
                thoughts.append("[Interviewer]: Нужно исправить ложную информацию от кандидата")
            
            if observer_output.is_candidate_question:
                thoughts.append("[Interviewer]: Кандидат задал вопрос — отвечу на него")
            
            if observer_output.difficulty_adjustment != 0:
                direction = "усложняю" if observer_output.difficulty_adjustment > 0 else "упрощаю"
                thoughts.append(f"[Interviewer]: {direction.capitalize()} вопросы")
        
        thoughts.append(f"[Interviewer]: Генерирую вопрос для {state['position']} (сложность {state['current_difficulty']}/5)")
        
        # Каждая строка должна заканчиваться на \n согласно формату задания
        result = "\n".join(thoughts)
        if result and not result.endswith("\n"):
            result += "\n"
        return result
    
    
    def get_current_question(self) -> Optional[str]:
        """Get the current question being asked.
        
        Returns:
            The current question text or None.
        """
        return self._current_question
    
    def set_current_question(self, question: str) -> None:
        """Set the current question (from LLM response).
        
        Args:
            question: The question text.
        """
        self._current_question = question
    
    def reset(self) -> None:
        """Reset for a new interview session."""
        self._current_question = None
        self._current_topic = None
