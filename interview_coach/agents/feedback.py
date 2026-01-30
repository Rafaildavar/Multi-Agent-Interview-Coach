"""Feedback Generator Agent - Creates structured final feedback for candidates.

Этот агент использует RAG для подбора персонализированных рекомендаций
по обучению на основе выявленных пробелов в знаниях.
"""

import json
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from ..prompts.templates import FEEDBACK_SYSTEM_PROMPT
from ..graph.state import InterviewState
from ..utils.logger import FinalFeedback
from ..utils.llm_factory import create_llm


class FeedbackGenerator:
    """Agent that generates comprehensive final feedback with RAG-based recommendations.
    
    The FeedbackGenerator creates a structured report including:
    1. Verdict (grade, hiring recommendation, confidence)
    2. Hard skills analysis (confirmed skills, knowledge gaps)
    3. Soft skills assessment (clarity, honesty, engagement)
    4. Personal roadmap with learning resources (RAG-powered!)
    
    RAG Integration:
    - Анализирует knowledge gaps кандидата
    - Ищет релевантные ресурсы в knowledge_base/resources/
    - Включает конкретные курсы, статьи, документацию в рекомендации
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        use_rag: bool = True,
    ):
        """Initialize the Feedback Generator with RAG.
        
        Args:
            model: Model to use (uses config default if not provided).
            api_key: API key (uses config default if not provided).
            use_rag: Whether to use RAG for resource recommendations.
        """
        self.llm = create_llm(
            temperature=0.3,  # Lower temperature for consistent, factual feedback
            api_key=api_key,
            model=model,
        )
        
        # Initialize RAG for resource recommendations (lazy loading)
        self.use_rag = use_rag
        self.rag = None
        self._rag_initialized = False
        if use_rag:
            print("[FeedbackGenerator]: RAG будет загружен при генерации фидбэка")
    
    def _ensure_rag(self):
        """Lazy load RAG on first use."""
        if self._rag_initialized:
            return
        self._rag_initialized = True
        
        if not self.use_rag:
            return
        
        # RAG включен по умолчанию (для отключения: DISABLE_RAG=1)
        import os
        if os.environ.get("DISABLE_RAG") == "1":
            print("[FeedbackGenerator]: RAG отключен")
            self.use_rag = False
            return
            
        try:
            from ..utils.rag_retriever import get_rag_retriever
            self.rag = get_rag_retriever()
            print("[FeedbackGenerator]: RAG система для рекомендаций инициализирована ✓")
        except Exception as e:
            print(f"[FeedbackGenerator]: RAG недоступен ({e}). Рекомендации будут общими.")
            self.use_rag = False
    
    def _format_conversation_history(self, history: list[dict[str, str]]) -> str:
        """Format the full conversation history.
        
        Args:
            history: List of message dicts.
            
        Returns:
            Formatted conversation string.
        """
        if not history:
            return "Интервью не проводилось."
        
        formatted = []
        for i, msg in enumerate(history, 1):
            role = "Кандидат" if msg["role"] == "user" else "Интервьюер"
            formatted.append(f"{i}. {role}: {msg['content']}")
        
        return "\n".join(formatted)
    
    def _format_candidate_analysis(self, analysis: dict[str, Any] | Any) -> str:
        """Format the candidate analysis data.
        
        Args:
            analysis: Candidate analysis dictionary or Pydantic model.
            
        Returns:
            Formatted analysis string.
        """
        # Конвертируем Pydantic модель в словарь, если нужно
        if hasattr(analysis, "model_dump"):
            analysis = analysis.model_dump()
        elif hasattr(analysis, "dict"):
            analysis = analysis.dict()
        elif not isinstance(analysis, dict):
            # Если это не словарь и не модель, создаём пустой словарь
            analysis = {}
        
        lines = []
        
        # Topic assessments
        topic_assessments = analysis.get("topic_assessments", {})
        if topic_assessments:
            lines.append("## Оценка по темам:")
            for topic, assessment in topic_assessments.items():
                lines.append(f"\n### {topic}")
                lines.append(f"- Правильных ответов: {assessment.get('correct_answers', 0)}")
                lines.append(f"- Частично правильных: {assessment.get('partial_answers', 0)}")
                lines.append(f"- Неправильных: {assessment.get('wrong_answers', 0)}")
                
                gaps = assessment.get("knowledge_gaps", [])
                if gaps:
                    lines.append("- Пробелы:")
                    for gap in gaps:
                        lines.append(f"  - Вопрос: {gap.get('question', 'N/A')}")
                        lines.append(f"    Правильный ответ: {gap.get('correct_answer', 'N/A')}")
        
        # Confirmed skills
        confirmed = analysis.get("confirmed_skills", [])
        if confirmed:
            lines.append(f"\n## Подтверждённые навыки: {', '.join(confirmed)}")
        
        # Knowledge gaps
        gaps = analysis.get("knowledge_gaps", [])
        if gaps:
            # Обрабатываем gaps - могут быть строки или словари
            gap_topics = []
            for gap in gaps:
                if isinstance(gap, dict):
                    gap_topics.append(gap.get("topic", "Неизвестная тема"))
                else:
                    gap_topics.append(str(gap))
            if gap_topics:
                lines.append(f"\n## Темы с пробелами: {', '.join(gap_topics)}")
        
        # Issues
        lines.append(f"\n## Проблемы:")
        lines.append(f"- Попытки уйти от темы: {analysis.get('off_topic_attempts', 0)}")
        lines.append(f"- Галлюцинации/ложные факты: {analysis.get('hallucination_attempts', 0)}")
        lines.append(f"- Честно признавал незнание: {'Да' if analysis.get('showed_honesty') else 'Нет'}")
        lines.append(f"- Задавал вопросы: {'Да' if analysis.get('asked_questions') else 'Нет'}")
        
        # Overall
        perf = analysis.get("overall_performance", 0)
        lines.append(f"\n## Общая производительность: {perf:.1%}")
        
        return "\n".join(lines)
    
    def _parse_response(self, response_text: str) -> dict[str, Any]:
        """Parse the LLM response as JSON.
        
        Args:
            response_text: Raw LLM response.
            
        Returns:
            Parsed JSON dict.
        """
        # Clean up potential markdown formatting
        text = response_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError as e:
            # Return a default feedback structure
            return {
                "verdict": {
                    "grade": "Junior",
                    "hiring_recommendation": "No Hire",
                    "confidence_score": 50,
                },
                "hard_skills": {
                    "confirmed_skills": [],
                    "knowledge_gaps": [],
                },
                "soft_skills": {
                    "clarity": {"score": 3, "notes": "Не удалось оценить"},
                    "honesty": {"score": 3, "notes": "Не удалось оценить"},
                    "engagement": {"score": 3, "notes": "Не удалось оценить"},
                },
                "roadmap": {
                    "topics_to_improve": ["Общие навыки программирования"],
                    "recommended_resources": [],
                },
                "overall_summary": f"Ошибка генерации фидбэка: {str(e)[:100]}",
            }
    
    def _generate_simple_feedback_without_llm(self, state: InterviewState, rag_resources: list[dict]) -> dict:
        """Генерирует простой фидбэк без использования LLM (fallback при ошибках API).
        
        Args:
            state: Состояние интервью.
            rag_resources: Ресурсы из RAG.
            
        Returns:
            Словарь с фидбэком в формате, ожидаемом _parse_response.
        """
        analysis = state.get("candidate_analysis", {})
        if hasattr(analysis, "model_dump"):
            analysis = analysis.model_dump()
        
        # Подсчитываем статистику
        topic_scores = analysis.get("topic_scores", {})
        total_questions = sum(len(ts.get("questions_asked", [])) for ts in topic_scores.values())
        correct_answers = sum(len(ts.get("correct_answers", [])) for ts in topic_scores.values())
        
        # Определяем grade
        if total_questions > 0:
            success_rate = correct_answers / total_questions
            if success_rate >= 0.7:
                grade = "Middle"
                hiring = "Hire"
                confidence = int(success_rate * 100)
            elif success_rate >= 0.5:
                grade = "Junior"
                hiring = "Hire"
                confidence = int(success_rate * 100)
            else:
                grade = "Junior"
                hiring = "No Hire"
                confidence = int(success_rate * 100)
        else:
            grade = "Junior"
            hiring = "No Hire"
            confidence = 50
        
        # Извлекаем знания
        confirmed_skills = analysis.get("confirmed_skills", [])
        knowledge_gaps_list = analysis.get("knowledge_gaps", [])
        
        # Форматируем knowledge gaps
        gaps_formatted = []
        for gap in knowledge_gaps_list:
            if isinstance(gap, dict):
                gaps_formatted.append({
                    "topic": gap.get("topic", "Неизвестная тема"),
                    "question": gap.get("question", ""),
                    "correct_answer": gap.get("correct_answer", "")
                })
            elif isinstance(gap, str):
                gaps_formatted.append({
                    "topic": gap,
                    "question": "",
                    "correct_answer": ""
                })
        
        # Формируем topics_to_improve
        topics_to_improve = []
        for gap in knowledge_gaps_list:
            if isinstance(gap, dict):
                topic = gap.get("topic", "")
                if topic and topic not in topics_to_improve:
                    topics_to_improve.append(topic)
            elif isinstance(gap, str) and gap not in topics_to_improve:
                topics_to_improve.append(gap)
        
        # Если нет пробелов, используем общие темы
        if not topics_to_improve:
            position = state.get("position", "").lower()
            if "python" in position or "backend" in position:
                topics_to_improve = ["Python", "базы данных"]
            else:
                topics_to_improve = ["программирование"]
        
        return {
            "verdict": {
                "grade": grade,
                "hiring_recommendation": hiring,
                "confidence_score": confidence,
            },
            "hard_skills": {
                "confirmed_skills": confirmed_skills,
                "knowledge_gaps": gaps_formatted,
            },
            "soft_skills": {
                "clarity": {
                    "score": 3,
                    "notes": "Оценка на основе анализа диалога"
                },
                "honesty": {
                    "score": 3 if analysis.get("showed_honesty") else 2,
                    "notes": "Честность: " + ("Да" if analysis.get("showed_honesty") else "Нет")
                },
                "engagement": {
                    "score": 3 if analysis.get("asked_questions") else 2,
                    "notes": "Вовлечённость: " + ("Да" if analysis.get("asked_questions") else "Нет")
                },
            },
            "roadmap": {
                "topics_to_improve": topics_to_improve[:5],
                "recommended_resources": rag_resources[:5] if rag_resources else [],
            },
            "overall_summary": f"Интервью завершено. Кандидат показал {correct_answers} правильных ответов из {total_questions} вопросов. Рекомендация: {hiring}.",
        }
    
    def _get_rag_resources(self, state: InterviewState) -> tuple[str, list[dict]]:
        """Получает рекомендации по ресурсам через RAG.
        
        Args:
            state: Состояние интервью с анализом кандидата.
            
        Returns:
            Tuple (контекст для промпта, список ресурсов).
        """
        # Lazy load RAG
        self._ensure_rag()
        
        if not self.use_rag or not self.rag:
            return "", []
        
        # Extract knowledge gaps from candidate analysis
        analysis = state.get("candidate_analysis", {})
        if hasattr(analysis, "model_dump"):
            analysis = analysis.model_dump()
        
        knowledge_gaps = []
        
        # Get gaps from topic scores
        topic_scores = analysis.get("topic_scores", {})
        for topic, score_data in topic_scores.items():
            if isinstance(score_data, dict):
                score = score_data.get("score", 50)
                if score < 60:  # Topic needs improvement
                    knowledge_gaps.append(topic)
        
        # Get explicit knowledge gaps
        explicit_gaps = analysis.get("knowledge_gaps", [])
        for gap in explicit_gaps:
            if isinstance(gap, dict):
                topic = gap.get("topic", "")
                if topic:
                    # Нормализуем тему - извлекаем ключевые слова
                    # Например: "Опыт работы с SQL" -> "SQL"
                    normalized = self._normalize_topic_for_rag(topic)
                    if normalized and normalized not in knowledge_gaps:
                        knowledge_gaps.append(normalized)
            elif isinstance(gap, str) and gap not in knowledge_gaps:
                normalized = self._normalize_topic_for_rag(gap)
                if normalized and normalized not in knowledge_gaps:
                    knowledge_gaps.append(normalized)
        
        # Add topics from questions asked if score is low
        if not knowledge_gaps:
            # Fallback: use position-related topics
            position = state.get("position", "").lower()
            if "python" in position or "backend" in position:
                knowledge_gaps = ["Python", "базы данных", "API"]
            elif "frontend" in position:
                knowledge_gaps = ["JavaScript", "React", "CSS"]
            else:
                knowledge_gaps = ["программирование", "алгоритмы"]
        
        # Get resources from RAG (оптимизация: один вызов вместо двух)
        if self.rag:
            try:
                # Получаем ресурсы один раз
                rag_resources = self.rag.get_learning_resources(knowledge_gaps[:5], k_per_topic=2)
                # Формируем контекст из уже полученных ресурсов (не делаем повторный поиск)
                if rag_resources:
                    rag_context = self._format_rag_context_for_prompt(rag_resources)
                else:
                    rag_context = ""
            except Exception as e:
                # Если ошибка, продолжаем без RAG ресурсов
                rag_context = ""
                rag_resources = []
        else:
            rag_context = ""
            rag_resources = []
        
        return rag_context, rag_resources
    
    def _format_rag_context_for_prompt(self, resources: list[dict]) -> str:
        """Форматирует ресурсы из RAG для промпта.
        
        Args:
            resources: Список ресурсов из RAG.
            
        Returns:
            Форматированный контекст для промпта.
        """
        if not resources:
            return ""
        
        lines = ["## Рекомендуемые ресурсы для изучения:"]
        for res in resources[:10]:  # Ограничиваем до 10 ресурсов
            topic = res.get("topic", "")
            name = res.get("resource", "")
            url = res.get("url", "")
            if name:
                line = f"- {topic}: {name}" if topic else f"- {name}"
                if url:
                    line += f" ({url})"
                lines.append(line)
        
        return "\n".join(lines)
    
    def _normalize_topic_for_rag(self, topic: str) -> str:
        """Нормализует тему для поиска в RAG.
        
        Извлекает ключевые слова из фраз типа "Опыт работы с SQL" -> "SQL"
        
        Args:
            topic: Исходная тема.
            
        Returns:
            Нормализованная тема.
        """
        topic_lower = topic.lower()
        
        # Список технических терминов для извлечения (в порядке приоритета)
        tech_keywords = [
            ("sql", "SQL"),
            ("python", "Python"),
            ("django", "Django"),
            ("javascript", "JavaScript"),
            ("react", "React"),
            ("css", "CSS"),
            ("html", "HTML"),
            ("git", "Git"),
            ("docker", "Docker"),
            ("kubernetes", "Kubernetes"),
            ("aws", "AWS"),
            ("postgresql", "PostgreSQL"),
            ("postgres", "PostgreSQL"),
            ("mysql", "MySQL"),
            ("mongodb", "MongoDB"),
            ("redis", "Redis"),
            ("nginx", "Nginx"),
            ("api", "API"),
            ("rest", "REST API"),
            ("graphql", "GraphQL"),
            ("machine learning", "Machine Learning"),
            ("ml", "Machine Learning"),
            ("deep learning", "Deep Learning"),
            ("neural networks", "Neural Networks"),
            ("data science", "Data Science"),
            ("pandas", "Pandas"),
            ("numpy", "NumPy"),
            ("tensorflow", "TensorFlow"),
            ("pytorch", "PyTorch"),
            ("algorithms", "Algorithms"),
            ("data structures", "Data Structures"),
            ("design patterns", "Design Patterns"),
            ("microservices", "Microservices"),
            ("monolith", "Monolith"),
            ("ci/cd", "CI/CD"),
            ("testing", "Testing"),
            ("unit tests", "Unit Testing"),
            ("базы данных", "базы данных"),
            ("бд", "базы данных"),
        ]
        
        # Ищем ключевые слова в теме (сначала длинные, потом короткие)
        tech_keywords.sort(key=lambda x: -len(x[0]))
        
        for keyword_lower, keyword_normalized in tech_keywords:
            if keyword_lower in topic_lower:
                return keyword_normalized
        
        # Если не нашли ключевое слово, убираем общие фразы
        topic_clean = topic
        for phrase in ["опыт работы с", "знание", "работа с", "изучение", "тема"]:
            if phrase in topic_lower:
                topic_clean = topic_lower.replace(phrase, "").strip()
                # Убираем лишние пробелы и знаки препинания
                topic_clean = topic_clean.strip(" ,.-")
                break
        
        # Если после очистки осталось что-то осмысленное, возвращаем
        if topic_clean and len(topic_clean) > 2:
            return topic_clean.capitalize()
        
        # Иначе возвращаем исходную тему
        return topic
    
    def generate(self, state: InterviewState) -> FinalFeedback:
        """Generate the final feedback for the candidate with RAG-powered recommendations.
        
        Args:
            state: Final interview state.
            
        Returns:
            FinalFeedback object with all assessments.
        """
        # 🔍 RAG: Get resource recommendations based on knowledge gaps
        rag_context, rag_resources = self._get_rag_resources(state)
        
        # Format the prompt with RAG context
        prompt = FEEDBACK_SYSTEM_PROMPT.format(
            participant_name=state["participant_name"],
            position=state["position"],
            target_grade=state["target_grade"],
            experience=state["experience"],
            conversation_history=self._format_conversation_history(state["conversation_history"]),
            candidate_analysis=self._format_candidate_analysis(state["candidate_analysis"]),
        )
        
        # Add RAG context if available
        if rag_context:
            prompt += f"\n\n{rag_context}\n\nИСПОЛЬЗУЙ ЭТИ РЕСУРСЫ в recommended_resources!"
        
        # Call the LLM
        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content="Сгенерируй финальный отчёт по интервью"),
        ]
        
        try:
            response = self.llm.invoke(messages)
            parsed = self._parse_response(response.content)
        except Exception as e:
            # Если ошибка API (например, 429 Rate Limit), создаём простой фидбэк без LLM
            error_str = str(e)
            if "429" in error_str or "rate limit" in error_str.lower() or "rate_limited" in error_str.lower():
                print("[WARNING] Rate limit exceeded, генерирую упрощённый фидбэк без LLM")
                parsed = self._generate_simple_feedback_without_llm(state, rag_resources)
            else:
                # Для других ошибок - пробрасываем
                raise
        except Exception as e:
            # Если ошибка API (например, 429 Rate Limit), создаём простой фидбэк без LLM
            error_str = str(e)
            if "429" in error_str or "rate limit" in error_str.lower() or "rate_limited" in error_str.lower():
                print("[WARNING] Rate limit exceeded, генерирую упрощённый фидбэк без LLM")
                parsed = self._generate_simple_feedback_without_llm(state, rag_resources)
            else:
                # Для других ошибок - пробрасываем
                raise
        
        # Convert to FinalFeedback
        verdict = parsed.get("verdict", {})
        hard_skills = parsed.get("hard_skills", {})
        soft_skills = parsed.get("soft_skills", {})
        roadmap = parsed.get("roadmap", {})
        
        # Merge RAG resources with LLM-generated ones
        llm_resources = roadmap.get("recommended_resources", [])
        final_resources = self._merge_resources(rag_resources, llm_resources)
        
        return FinalFeedback(
            # Verdict
            grade=verdict.get("grade", "Junior"),
            hiring_recommendation=verdict.get("hiring_recommendation", "No Hire"),
            confidence_score=verdict.get("confidence_score", 50),
            
            # Hard Skills
            confirmed_skills=hard_skills.get("confirmed_skills", []),
            knowledge_gaps=hard_skills.get("knowledge_gaps", []),
            
            # Soft Skills
            clarity_score=soft_skills.get("clarity", {}).get("score", 3),
            clarity_notes=soft_skills.get("clarity", {}).get("notes", ""),
            honesty_score=soft_skills.get("honesty", {}).get("score", 3),
            honesty_notes=soft_skills.get("honesty", {}).get("notes", ""),
            engagement_score=soft_skills.get("engagement", {}).get("score", 3),
            engagement_notes=soft_skills.get("engagement", {}).get("notes", ""),
            
            # Roadmap (with RAG resources!)
            topics_to_improve=roadmap.get("topics_to_improve", []),
            recommended_resources=final_resources,
            
            # Summary
            overall_summary=parsed.get("overall_summary", "Интервью завершено."),
        )
    
    def _merge_resources(
        self,
        rag_resources: list[dict],
        llm_resources: list[dict | str],
    ) -> list[dict]:
        """Объединяет ресурсы из RAG и LLM, избегая дубликатов.
        
        Args:
            rag_resources: Ресурсы из RAG (приоритетные, с URL).
            llm_resources: Ресурсы от LLM.
            
        Returns:
            Объединённый список ресурсов.
        """
        seen = set()
        result = []
        
        # RAG resources first (they have URLs!)
        for res in rag_resources:
            name = res.get("resource", "")
            if name and name not in seen:
                seen.add(name)
                result.append(res)
        
        # Then LLM resources
        for res in llm_resources:
            if isinstance(res, dict):
                name = res.get("resource", res.get("name", ""))
            else:
                name = str(res)
            
            if name and name not in seen:
                seen.add(name)
                if isinstance(res, dict):
                    result.append(res)
                else:
                    result.append({"resource": name, "topic": "", "url": ""})
        
        return result[:10]  # Limit to 10 resources
    
    def format_feedback_for_display(self, feedback: FinalFeedback) -> str:
        """Format the feedback for display to the candidate.
        
        Args:
            feedback: The FinalFeedback object.
            
        Returns:
            Formatted string for display.
        """
        lines = []
        lines.append("=" * 60)
        lines.append("📋 ФИНАЛЬНЫЙ ОТЧЁТ ПО ИНТЕРВЬЮ")
        lines.append("=" * 60)
        
        # Verdict
        lines.append("\n🎯 ВЕРДИКТ")
        lines.append("-" * 40)
        lines.append(f"  Уровень: {feedback.grade}")
        lines.append(f"  Рекомендация: {feedback.hiring_recommendation}")
        lines.append(f"  Уверенность оценки: {feedback.confidence_score}%")
        
        # Hard Skills
        lines.append("\n💻 ТЕХНИЧЕСКИЕ НАВЫКИ (Hard Skills)")
        lines.append("-" * 40)
        
        if feedback.confirmed_skills:
            lines.append("  ✅ Подтверждённые навыки:")
            for skill in feedback.confirmed_skills:
                lines.append(f"     • {skill}")
        
        if feedback.knowledge_gaps:
            lines.append("\n  ❌ Пробелы в знаниях:")
            for gap in feedback.knowledge_gaps:
                if isinstance(gap, dict):
                    topic = gap.get("topic", "Неизвестная тема")
                    question = gap.get("question", "")
                    answer = gap.get("correct_answer", "")
                    lines.append(f"     • {topic}")
                    if question:
                        lines.append(f"       Вопрос: {question}")
                    if answer:
                        lines.append(f"       Правильный ответ: {answer}")
                else:
                    lines.append(f"     • {gap}")
        
        # Soft Skills
        lines.append("\n🗣️ КОММУНИКАТИВНЫЕ НАВЫКИ (Soft Skills)")
        lines.append("-" * 40)
        lines.append(f"  Ясность изложения: {feedback.clarity_score}/5")
        if feedback.clarity_notes:
            lines.append(f"    → {feedback.clarity_notes}")
        lines.append(f"  Честность: {feedback.honesty_score}/5")
        if feedback.honesty_notes:
            lines.append(f"    → {feedback.honesty_notes}")
        lines.append(f"  Вовлечённость: {feedback.engagement_score}/5")
        if feedback.engagement_notes:
            lines.append(f"    → {feedback.engagement_notes}")
        
        # Roadmap
        lines.append("\n📚 ПЛАН РАЗВИТИЯ (Roadmap)")
        lines.append("-" * 40)
        
        if feedback.topics_to_improve:
            lines.append("  Темы для изучения:")
            for topic in feedback.topics_to_improve:
                lines.append(f"     • {topic}")
        
        if feedback.recommended_resources:
            lines.append("\n  Рекомендуемые ресурсы:")
            for resource in feedback.recommended_resources:
                if isinstance(resource, dict):
                    topic = resource.get("topic", "")
                    name = resource.get("resource", "")
                    url = resource.get("url", "")
                    if topic and name:
                        lines.append(f"     • {topic}: {name}")
                    elif name:
                        lines.append(f"     • {name}")
                    if url:
                        lines.append(f"       {url}")
                else:
                    lines.append(f"     • {resource}")
        
        # Summary
        lines.append("\n📝 РЕЗЮМЕ")
        lines.append("-" * 40)
        lines.append(f"  {feedback.overall_summary}")
        
        lines.append("\n" + "=" * 60)
        
        return "\n".join(lines)
