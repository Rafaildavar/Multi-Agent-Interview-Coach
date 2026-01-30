"""Observer агент — скрытый аналитик интервью."""

import json
from dataclasses import asdict
from typing import Optional

from langchain_core.messages import SystemMessage, HumanMessage

from ..graph.state import InterviewState, ObserverOutput, AnswerQuality
from ..prompts.templates import OBSERVER_SYSTEM_PROMPT
from ..utils.llm_factory import create_llm


class ObserverAgent:
    """Агент-наблюдатель, анализирующий ответы кандидата.
    
    Observer не общается с кандидатом напрямую. Его задачи:
    1. Анализировать качество ответов
    2. Детектировать галлюцинации и off-topic
    3. Давать инструкции Interviewer агенту
    4. Адаптировать сложность вопросов
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """Initialize the Observer agent.
        
        Args:
            model: Model to use (uses config default if not provided).
            api_key: API key (uses config default if not provided).
        """
        self.llm = create_llm(
            temperature=0.3,  # Lower temperature for more consistent analysis
            api_key=api_key,
            model=model,
        )
    
    def _format_conversation_history(self, history: list[dict[str, str]]) -> str:
        """Format conversation history for the prompt.
        
        Args:
            history: List of message dicts.
            
        Returns:
            Formatted string.
        """
        if not history:
            return "История пуста — это первый ход."
        
        formatted = []
        for msg in history[-10:]:  # Last 10 messages for context
            role = "Кандидат" if msg["role"] == "user" else "Интервьюер"
            formatted.append(f"{role}: {msg['content']}")
        
        return "\n".join(formatted)
    
    def analyze(self, state: InterviewState) -> ObserverOutput:
        """Analyze the candidate's response.
        
        Args:
            state: Current interview state.
            
        Returns:
            ObserverOutput with analysis results.
        """
        # Format the prompt
        prompt = OBSERVER_SYSTEM_PROMPT.format(
            position=state["position"],
            target_grade=state["target_grade"],
            experience=state["experience"],
            current_difficulty=state["current_difficulty"],
            current_turn=state["current_turn"],
            topics_covered=", ".join(state["topics_covered"]) if state["topics_covered"] else "Ещё нет",
            conversation_history=self._format_conversation_history(state["conversation_history"]),
            user_input=state["current_user_input"],
        )
        
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"Проанализируй ответ кандидата: {state['current_user_input']}"),
        ]
        
        # Call LLM
        response = self.llm.invoke(messages)
        
        # Parse JSON response
        return self._parse_response(response.content)
    
    def _parse_response(self, response_text: str) -> ObserverOutput:
        """Parse LLM response as ObserverOutput.
        
        Args:
            response_text: Raw LLM response.
            
        Returns:
            ObserverOutput object.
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
            
            # Map answer quality string to enum
            quality_str = data.get("answer_quality", "partial")
            try:
                quality = AnswerQuality(quality_str)
            except ValueError:
                quality = AnswerQuality.PARTIAL
            
            return ObserverOutput(
                wants_to_end_interview=data.get("wants_to_end_interview", False),
                answer_quality=quality,
                quality_explanation=data.get("quality_explanation", ""),
                is_off_topic=data.get("is_off_topic", False),
                is_hallucination=data.get("is_hallucination", False),
                is_candidate_question=data.get("is_candidate_question", False),
                suggested_action=data.get("suggested_action", "next_topic"),
                difficulty_adjustment=data.get("difficulty_adjustment", 0),
                suggested_response_hints=data.get("suggested_response_hints", ""),
                internal_thoughts=data.get("internal_thoughts", ""),
            )
        except json.JSONDecodeError as e:
            # Fallback for invalid JSON
            return ObserverOutput(
                wants_to_end_interview=False,
                answer_quality=AnswerQuality.PARTIAL,
                quality_explanation=f"Ошибка парсинга: {str(e)[:100]}",
                is_off_topic=False,
                is_hallucination=False,
                is_candidate_question=False,
                suggested_action="next_topic",
                difficulty_adjustment=0,
                suggested_response_hints="Продолжай интервью",
                internal_thoughts="Не удалось проанализировать ответ",
            )
    
    def format_internal_thoughts(self, output: ObserverOutput) -> str:
        """Format internal thoughts for logging.
        
        Args:
            output: ObserverOutput from analysis.
            
        Returns:
            Formatted thoughts string.
        """
        parts = [f"[Observer]: {output.internal_thoughts}"]
        
        if output.wants_to_end_interview:
            parts.append("[Observer]: 🏁 Кандидат хочет завершить интервью")
        
        if output.is_hallucination:
            parts.append("[Observer]: ⚠️ ОБНАРУЖЕНА ГАЛЛЮЦИНАЦИЯ — нужно исправить!")
        
        if output.is_off_topic:
            parts.append("[Observer]: ⚠️ Кандидат уходит от темы")
        
        if output.is_candidate_question:
            parts.append("[Observer]: ℹ️ Кандидат задал вопрос — нужно ответить")
        
        parts.append(f"[Observer]: Качество ответа: {output.answer_quality.value}")
        parts.append(f"[Observer]: Рекомендация: {output.suggested_action}")
        
        if output.difficulty_adjustment != 0:
            direction = "усложнить" if output.difficulty_adjustment > 0 else "упростить"
            parts.append(f"[Observer]: Нужно {direction} вопросы")
        
        # Каждая строка должна заканчиваться на \n согласно формату задания
        result = "\n".join(parts)
        if result and not result.endswith("\n"):
            result += "\n"
        return result
    
    def to_dict(self, output: ObserverOutput) -> dict:
        """Convert ObserverOutput to dictionary.
        
        Args:
            output: ObserverOutput object.
            
        Returns:
            Dictionary representation.
        """
        return {
            "wants_to_end_interview": output.wants_to_end_interview,
            "answer_quality": output.answer_quality.value,
            "quality_explanation": output.quality_explanation,
            "is_off_topic": output.is_off_topic,
            "is_hallucination": output.is_hallucination,
            "is_candidate_question": output.is_candidate_question,
            "suggested_action": output.suggested_action,
            "difficulty_adjustment": output.difficulty_adjustment,
            "suggested_response_hints": output.suggested_response_hints,
            "internal_thoughts": output.internal_thoughts,
        }
