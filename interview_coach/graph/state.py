"""Определение состояния графа интервью."""

from enum import Enum
from typing import Annotated, TypedDict, Literal, Any
from pydantic import BaseModel, Field
from operator import add


class InterviewPhase(str, Enum):
    """Фазы интервью."""
    GREETING = "greeting"
    TECHNICAL = "technical"
    CANDIDATE_QUESTION = "candidate_question"
    ENDING = "ending"
    FEEDBACK = "feedback"


class AnswerQuality(str, Enum):
    """Качество ответа кандидата."""
    EXCELLENT = "excellent"
    GOOD = "good"
    PARTIAL = "partial"
    POOR = "poor"
    INCORRECT = "incorrect"


class Message(BaseModel):
    """Сообщение в истории диалога."""
    role: Literal["user", "assistant", "system"]
    content: str
    

class TopicScore(BaseModel):
    """Оценка по конкретной теме."""
    topic: str
    score: int = Field(ge=0, le=100, description="Оценка от 0 до 100")
    questions_asked: list[str] = Field(default_factory=list)
    correct_answers: list[str] = Field(default_factory=list)
    incorrect_answers: list[str] = Field(default_factory=list)
    notes: str = ""


class CandidateAnalysis(BaseModel):
    """Анализ кандидата."""
    # Hard skills
    topic_scores: dict[str, TopicScore] = Field(default_factory=dict)
    confirmed_skills: list[str] = Field(default_factory=list)
    knowledge_gaps: list[str] = Field(default_factory=list)
    
    # Soft skills (0-100)
    clarity_score: int = Field(default=50, ge=0, le=100)
    honesty_score: int = Field(default=50, ge=0, le=100)
    engagement_score: int = Field(default=50, ge=0, le=100)
    
    # Поведенческие флаги
    hallucination_detected: bool = False
    off_topic_count: int = 0
    questions_from_candidate: list[str] = Field(default_factory=list)
    
    # Общая оценка
    overall_performance: int = Field(default=50, ge=0, le=100)


class ObserverOutput(BaseModel):
    """Вывод Observer агента."""
    wants_to_end_interview: bool = False  # Хочет ли кандидат завершить интервью
    answer_quality: AnswerQuality = AnswerQuality.PARTIAL  # Качество ответа
    quality_explanation: str = ""  # Объяснение качества
    is_off_topic: bool = False  # Ушёл ли от темы
    is_hallucination: bool = False  # Есть ли галлюцинация
    is_candidate_question: bool = False  # Задал ли кандидат вопрос
    suggested_action: str = "next_topic"  # Действие для Interviewer
    difficulty_adjustment: int = 0  # Изменение сложности (-1, 0, +1)
    suggested_response_hints: str = ""  # Подсказки для ответа
    internal_thoughts: str = ""  # Внутренние мысли для логирования


class InterviewerOutput(BaseModel):
    """Вывод Interviewer агента."""
    response: str  # Ответ пользователю
    question_asked: str | None = None  # Заданный вопрос (если есть)
    topic: str | None = None  # Тема вопроса


def merge_messages(left: list[Message], right: list[Message]) -> list[Message]:
    """Объединяет списки сообщений."""
    return left + right


class InterviewState(TypedDict):
    """Состояние интервью для LangGraph."""
    
    # Информация о кандидате
    participant_name: str
    position: str
    grade: str  # Junior / Middle / Senior
    target_grade: str  # Целевой грейд (то же, что grade, но для совместимости)
    experience: str
    
    # История диалога
    conversation_history: Annotated[list[Message], merge_messages]
    
    # Текущий ввод пользователя
    current_user_input: str
    
    # Внутренние мысли (для логирования)
    internal_thoughts: Annotated[list[str], add]
    
    # Анализ кандидата
    candidate_analysis: CandidateAnalysis
    
    # Параметры интервью
    current_difficulty: int  # 1-5
    topics_covered: list[str]
    current_topic: str
    current_question: str | None  # Текущий вопрос
    questions_asked: list[str]  # Чтобы не повторяться
    
    # Счетчики
    turn_count: int
    current_turn: int  # Текущий ход
    
    # Текущая фаза и ответ
    current_phase: str  # greeting, technical, candidate_question, ending, feedback
    agent_response: str  # Ответ агента пользователю
    current_internal_thoughts: str  # Внутренние мысли для логирования
    end_reason: str | None  # Причина завершения
    
    # Вывод агентов
    observer_output: ObserverOutput | None
    interviewer_output: InterviewerOutput | None
    
    # Флаги управления потоком
    should_end: bool
    awaiting_feedback: bool


def create_initial_state(
    participant_name: str,
    position: str,
    grade: str,
    experience: str,
    initial_difficulty: int = 2
) -> InterviewState:
    """Создает начальное состояние интервью."""
    return InterviewState(
        participant_name=participant_name,
        position=position,
        grade=grade,
        target_grade=grade,  # Для совместимости с агентами
        experience=experience,
        conversation_history=[],
        current_user_input="",
        internal_thoughts=[],
        candidate_analysis=CandidateAnalysis(),
        current_difficulty=initial_difficulty,
        topics_covered=[],
        current_topic="",
        current_question=None,
        questions_asked=[],
        turn_count=0,
        current_turn=0,
        current_phase="greeting",
        agent_response="",
        current_internal_thoughts="",
        end_reason=None,
        observer_output=None,
        interviewer_output=None,
        should_end=False,
        awaiting_feedback=False,
    )


def update_candidate_analysis(
    analysis: CandidateAnalysis | dict[str, Any],
    topic: str,
    answer_quality: AnswerQuality | str,
    question: str | None = None,
    correct_answer: str | None = None,
    is_off_topic: bool = False,
    is_hallucination: bool = False,
) -> dict[str, Any]:
    """Обновляет анализ кандидата на основе ответа.
    
    Args:
        analysis: Текущий анализ (модель или словарь).
        topic: Тема вопроса.
        answer_quality: Качество ответа.
        question: Текст вопроса.
        correct_answer: Правильный ответ (если был неправильный).
        is_off_topic: Ушёл ли от темы.
        is_hallucination: Была ли галлюцинация.
        
    Returns:
        Обновлённый анализ как словарь.
    """
    # Конвертируем в словарь, если это модель
    if isinstance(analysis, CandidateAnalysis):
        analysis_dict = analysis.model_dump()
    else:
        analysis_dict = dict(analysis) if analysis else {}
    
    # Инициализируем поля, если их нет
    if "topic_assessments" not in analysis_dict:
        analysis_dict["topic_assessments"] = {}
    if "confirmed_skills" not in analysis_dict:
        analysis_dict["confirmed_skills"] = []
    if "knowledge_gaps" not in analysis_dict:
        analysis_dict["knowledge_gaps"] = []
    if "off_topic_attempts" not in analysis_dict:
        analysis_dict["off_topic_attempts"] = 0
    if "hallucination_attempts" not in analysis_dict:
        analysis_dict["hallucination_attempts"] = 0
    if "showed_honesty" not in analysis_dict:
        analysis_dict["showed_honesty"] = False
    if "asked_questions" not in analysis_dict:
        analysis_dict["asked_questions"] = False
    
    # Получаем строковое значение качества
    if isinstance(answer_quality, AnswerQuality):
        quality_str = answer_quality.value
    else:
        quality_str = str(answer_quality)
    
    # Обновляем оценку по теме
    if topic not in analysis_dict["topic_assessments"]:
        analysis_dict["topic_assessments"][topic] = {
            "score": 50,
            "questions": [],
            "correct": 0,
            "incorrect": 0,
        }
    
    topic_data = analysis_dict["topic_assessments"][topic]
    if question:
        topic_data["questions"].append(question)
    
    # Обновляем счётчики на основе качества
    if quality_str in ["excellent", "good"]:
        topic_data["correct"] += 1
        if topic not in analysis_dict["confirmed_skills"]:
            analysis_dict["confirmed_skills"].append(topic)
    elif quality_str in ["poor", "incorrect"]:
        topic_data["incorrect"] += 1
        if correct_answer:
            gap = {
                "topic": topic,
                "question": question or "",
                "correct_answer": correct_answer,
            }
            if gap not in analysis_dict["knowledge_gaps"]:
                analysis_dict["knowledge_gaps"].append(gap)
    
    # Обновляем общую оценку
    total = topic_data["correct"] + topic_data["incorrect"]
    if total > 0:
        topic_data["score"] = int((topic_data["correct"] / total) * 100)
    
    # Обновляем счётчики проблем
    if is_off_topic:
        analysis_dict["off_topic_attempts"] += 1
    
    if is_hallucination:
        analysis_dict["hallucination_attempts"] += 1
    
    return analysis_dict
