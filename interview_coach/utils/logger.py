"""JSON логгер для сохранения интервью — СТРОГО по формату задания."""

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class FinalFeedback:
    """Структура финального фидбэка по заданию.
    
    А. Вердикт (Decision)
    Б. Анализ Hard Skills (Technical Review)
    В. Анализ Soft Skills & Communication
    Г. Персональный Roadmap (Next Steps)
    """
    # А. Вердикт
    grade: str = "Junior"  # Junior / Middle / Senior
    hiring_recommendation: str = "No Hire"  # Hire / No Hire / Strong Hire
    confidence_score: int = 50  # 0-100%
    
    # Б. Hard Skills
    confirmed_skills: list[str] = field(default_factory=list)  # ✅ Темы с правильными ответами
    knowledge_gaps: list[dict[str, str]] = field(default_factory=list)  # ❌ С правильными ответами
    # Формат knowledge_gaps: [{"topic": "GIL", "question": "...", "correct_answer": "..."}]
    
    # В. Soft Skills (1-5 шкала)
    clarity_score: int = 3
    clarity_notes: str = ""
    honesty_score: int = 3
    honesty_notes: str = ""
    engagement_score: int = 3
    engagement_notes: str = ""
    
    # Г. Roadmap
    topics_to_improve: list[str] = field(default_factory=list)
    recommended_resources: list[dict[str, str]] = field(default_factory=list)
    # Формат: [{"topic": "...", "resource": "...", "url": "..."}]
    
    # Общее резюме
    overall_summary: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to structured dictionary for JSON."""
        return {
            # А. Вердикт
            "verdict": {
                "grade": self.grade,
                "hiring_recommendation": self.hiring_recommendation,
                "confidence_score": self.confidence_score,
            },
            # Б. Hard Skills
            "hard_skills": {
                "confirmed_skills": self.confirmed_skills,
                "knowledge_gaps": self.knowledge_gaps,
            },
            # В. Soft Skills
            "soft_skills": {
                "clarity": {
                    "score": self.clarity_score,
                    "notes": self.clarity_notes,
                },
                "honesty": {
                    "score": self.honesty_score,
                    "notes": self.honesty_notes,
                },
                "engagement": {
                    "score": self.engagement_score,
                    "notes": self.engagement_notes,
                },
            },
            # Г. Roadmap
            "roadmap": {
                "topics_to_improve": self.topics_to_improve,
                "recommended_resources": self.recommended_resources,
            },
            # Резюме
            "overall_summary": self.overall_summary,
        }


class InterviewLogger:
    """Логгер для записи интервью — СТРОГО по формату задания.
    
    Формат:
    {
        "participant_name": "Имя Фамилия",
        "turns": [
            {
                "turn_id": 1,
                "user_input": "...",
                "internal_thoughts": "[Observer]: ... [Interviewer]: ...",
                "agent_response": "..."
            }
        ],
        "final_feedback": {
            "verdict": {...},
            "hard_skills": {...},
            "soft_skills": {...},
            "roadmap": {...},
            "overall_summary": "..."
        }
    }
    """
    
    def __init__(self, log_dir: str = "logs"):
        """Initialize the logger."""
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.session_data: dict[str, Any] = {
            "participant_name": "",
            "turns": [],
            "final_feedback": None,
        }
        self.turn_count: int = 0
    
    def start_session(
        self,
        participant_name: str,
        position: str = "",
        target_grade: str = "",
        experience: str = "",
    ) -> None:
        """Start a new interview session."""
        self.session_data = {
            "participant_name": participant_name,
            "turns": [],
            "final_feedback": None,
        }
        self.turn_count = 0
    
    def log_turn(
        self,
        user_input: str,
        internal_thoughts: str,
        agent_response: str,
    ) -> None:
        """Log a single turn.
        
        Формат согласно заданию:
        {
            "turn_id": 1,
            "agent_visible_message": "<вопрос_агента>",
            "user_message": "<ответ_пользователя>",
            "internal_thoughts": "[agent_name]: <thought>\\n[agent_name]: <thought>\\n"
        }
        """
        self.turn_count += 1
        
        # Убеждаемся, что internal_thoughts заканчивается на \n
        formatted_thoughts = internal_thoughts.strip()
        if formatted_thoughts and not formatted_thoughts.endswith("\n"):
            formatted_thoughts += "\n"
        
        turn_data = {
            "turn_id": self.turn_count,
            "agent_visible_message": agent_response,
            "user_message": user_input,
            "internal_thoughts": formatted_thoughts,
        }
        
        self.session_data["turns"].append(turn_data)
    
    def set_final_feedback(self, feedback: FinalFeedback | dict[str, Any] | str) -> None:
        """Set the final feedback as STRING (according to assignment format).
        
        Согласно заданию, final_feedback должен быть строкой, а не объектом.
        """
        # Просто сохраняем как строку
        self.session_data["final_feedback"] = str(feedback)
    
    def save(self, filename: str | None = None) -> str:
        """Save the log — СТРОГО по формату."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = self.session_data["participant_name"].replace(" ", "_")[:20]
            if not safe_name:
                safe_name = "interview"
            filename = f"interview_log_{safe_name}_{timestamp}.json"
        
        filepath = self.log_dir / filename
        
        # Строгая структура
        output = {
            "participant_name": self.session_data["participant_name"],
            "turns": self.session_data["turns"],
            "final_feedback": self.session_data["final_feedback"],
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        
        return str(filepath)
    
    def get_session_data(self) -> dict[str, Any]:
        """Get the current session data."""
        return {
            "participant_name": self.session_data["participant_name"],
            "turns": self.session_data["turns"],
            "final_feedback": self.session_data["final_feedback"],
        }
