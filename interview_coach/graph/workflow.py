"""LangGraph workflow for the interview system."""

from typing import Literal, Optional

from langgraph.graph import StateGraph, END

from .state import (
    InterviewState,
    InterviewPhase,
    AnswerQuality,
    ObserverOutput,
    create_initial_state,
    update_candidate_analysis,
)
from ..agents.observer import ObserverAgent
from ..agents.interviewer import InterviewerAgent
from ..agents.feedback import FeedbackGenerator
from ..agents.fact_checker import FactCheckerAgent


class InterviewWorkflow:
    """LangGraph-based workflow for conducting interviews.
    
    The workflow follows this pattern:
    1. User input arrives
    2. Observer analyzes the response (quality, intent to end, off-topic)
    3. FactChecker verifies factual claims
    4. Interviewer generates response (using Observer + FactChecker data)
    5. Update state and return to step 1 OR generate feedback
    
    ВАЖНО: Завершение интервью определяется по INTENT пользователя,
    а не по конкретным словам. Observer определяет wants_to_end_interview.
    
    Agents:
    - Observer: Analyzes answer quality, detects intent to end, off-topic
    - FactChecker: Specialized fact verification (hallucination detection)
    - Interviewer: Conducts dialogue with candidate
    - FeedbackGenerator: Creates final report
    """
    
    def __init__(
        self,
        max_turns: int = 15,
    ):
        """Initialize the workflow.
        
        Args:
            max_turns: Maximum interview turns before auto-ending.
        """
        self.max_turns = max_turns
        
        # Initialize agents (4 agents now!) - they use Config for model/api_key
        self.observer = ObserverAgent()
        self.fact_checker = FactCheckerAgent()
        self.interviewer = InterviewerAgent()
        self.feedback_generator = FeedbackGenerator()
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _observer_node(self, state: InterviewState) -> InterviewState:
        """Observer agent node - analyzes user response quality and intent.
        
        ВАЖНО: Observer определяет wants_to_end_interview по смыслу сообщения,
        а не по конкретным словам!
        
        Args:
            state: Current state.
            
        Returns:
            State with observer analysis.
        """
        # Skip analysis on first turn (greeting)
        if state["current_turn"] == 0:
            return state
        
        # Если уже завершаемся, пропускаем анализ
        if state["should_end"]:
            return state
        
        # Check for max turns FIRST
        if state["current_turn"] >= self.max_turns:
            return {
                **state,
                "should_end": True,
                "end_reason": "max_turns_reached",
                "current_phase": InterviewPhase.ENDING.value,
                "current_internal_thoughts": "[Observer]: Достигнут лимит ходов интервью",
            }
        
        # Run observer analysis - Observer determines intent to end!
        observer_output = self.observer.analyze(state)
        
        # Format internal thoughts
        observer_thoughts = self.observer.format_internal_thoughts(observer_output)
        
        # Check if user wants to end interview (determined by Observer based on intent)
        if observer_output.wants_to_end_interview:
            return {
                **state,
                "observer_output": self.observer.to_dict(observer_output),
                "current_internal_thoughts": observer_thoughts,
                "should_end": True,
                "end_reason": "user_requested",
                "current_phase": InterviewPhase.ENDING.value,
            }
        
        # Update candidate analysis
        # Вопросы генерируются LLM, правильные ответы предоставляет FactChecker
        current_question = state.get("current_question", "")
        
        updated_analysis = update_candidate_analysis(
            state["candidate_analysis"],
            topic=state.get("current_topic") or "general",
            answer_quality=observer_output.answer_quality,
            question=current_question,
            correct_answer=None,  # FactChecker предоставит при галлюцинации
            is_off_topic=observer_output.is_off_topic,
            is_hallucination=False,  # Will be updated by FactChecker
        )
        
        # Track if candidate asked a question
        if observer_output.is_candidate_question:
            updated_analysis["asked_questions"] = True
        
        # Check for honesty (admitting lack of knowledge) or request to change topic
        user_input_lower = state["current_user_input"].lower()
        honesty_phrases = ["не знаю", "не уверен", "честно говоря, не помню", "затрудняюсь"]
        change_topic_phrases = ["сменим тему", "перейдём к другому", "не хочу об этом", "не знаю об этом", "давай другое"]
        
        if any(phrase in user_input_lower for phrase in honesty_phrases + change_topic_phrases):
            updated_analysis["showed_honesty"] = True
        
        # Если кандидат просит сменить тему - отмечаем пробел в знаниях по текущей теме
        if observer_output.suggested_action == "next_topic" and state.get("current_topic"):
            current_topic = state.get("current_topic", "general")
            # Добавляем пробел в знаниях по текущей теме
            if "knowledge_gaps" not in updated_analysis:
                updated_analysis["knowledge_gaps"] = []
            
            # Проверяем, нет ли уже этого пробела
            gap_exists = False
            for gap in updated_analysis["knowledge_gaps"]:
                if isinstance(gap, dict) and gap.get("topic") == current_topic:
                    gap_exists = True
                    break
                elif isinstance(gap, str) and gap == current_topic:
                    gap_exists = True
                    break
            
            if not gap_exists:
                gap_entry = {
                    "topic": current_topic,
                    "question": current_question or f"Вопрос по теме {current_topic}",
                    "correct_answer": f"Кандидат попросил сменить тему, что указывает на пробел в знаниях по теме {current_topic}."
                }
                updated_analysis["knowledge_gaps"].append(gap_entry)
        
        # Adjust difficulty
        new_difficulty = state["current_difficulty"] + observer_output.difficulty_adjustment
        new_difficulty = max(1, min(5, new_difficulty))  # Clamp to 1-5
        
        return {
            **state,
            "observer_output": self.observer.to_dict(observer_output),
            "candidate_analysis": updated_analysis,
            "current_internal_thoughts": observer_thoughts,
            "current_difficulty": new_difficulty,
        }
    
    def _fact_checker_node(self, state: InterviewState) -> InterviewState:
        """FactChecker agent node - verifies factual claims.
        
        Args:
            state: Current state.
            
        Returns:
            State with fact check results.
        """
        # Skip on first turn or if ending
        if state["current_turn"] == 0 or state["should_end"]:
            return state
        
        # Run fact checking
        fact_result = self.fact_checker.check_facts(
            user_input=state["current_user_input"],
            position=state["position"],
            topic=state.get("current_topic") or "general",
        )
        
        # Format internal thoughts
        fact_checker_thoughts = self.fact_checker.format_internal_thoughts(fact_result)
        
        # Combine with existing thoughts
        current_thoughts = state.get("current_internal_thoughts", "")
        if current_thoughts:
            current_thoughts += "\n"
        current_thoughts += fact_checker_thoughts
        
        # Update candidate analysis with hallucination info
        updated_analysis = dict(state["candidate_analysis"])
        if fact_result.contains_false_info:
            updated_analysis["hallucination_attempts"] = updated_analysis.get("hallucination_attempts", 0) + 1
        
        # Update observer output with fact check results
        observer_output = state.get("observer_output") or {}
        observer_output["is_hallucination"] = fact_result.contains_false_info
        observer_output["fact_check_result"] = self.fact_checker.to_dict(fact_result)
        
        # Check if should end due to too many issues
        if (updated_analysis.get("off_topic_attempts", 0) >= 3 or
            updated_analysis.get("hallucination_attempts", 0) >= 3):
            return {
                **state,
                "observer_output": observer_output,
                "candidate_analysis": updated_analysis,
                "current_internal_thoughts": current_thoughts,
                "should_end": True,
                "end_reason": "too_many_issues",
                "current_phase": InterviewPhase.ENDING.value,
            }
        
        return {
            **state,
            "observer_output": observer_output,
            "candidate_analysis": updated_analysis,
            "current_internal_thoughts": current_thoughts,
        }
    
    def _interviewer_node(self, state: InterviewState) -> InterviewState:
        """Interviewer agent node - generates response.
        
        Args:
            state: Current state with observer and fact checker analysis.
            
        Returns:
            State with agent response.
        """
        # Reconstruct observer output if present
        observer_output = None
        if state.get("observer_output"):
            obs_dict = state["observer_output"]
            try:
                observer_output = ObserverOutput(
                    wants_to_end_interview=obs_dict.get("wants_to_end_interview", False),
                    answer_quality=AnswerQuality(obs_dict.get("answer_quality", "partial")),
                    quality_explanation=obs_dict.get("quality_explanation", ""),
                    is_off_topic=obs_dict.get("is_off_topic", False),
                    is_hallucination=obs_dict.get("is_hallucination", False),
                    is_candidate_question=obs_dict.get("is_candidate_question", False),
                    suggested_action=obs_dict.get("suggested_action", "next_topic"),
                    difficulty_adjustment=obs_dict.get("difficulty_adjustment", 0),
                    suggested_response_hints=obs_dict.get("suggested_response_hints", ""),
                    internal_thoughts=obs_dict.get("internal_thoughts", ""),
                )
                
                # Add fact checker corrections to hints if hallucination detected
                fact_check = obs_dict.get("fact_check_result", {})
                if fact_check.get("contains_false_info") and fact_check.get("corrections"):
                    corrections = fact_check["corrections"]
                    observer_output.suggested_response_hints += f"\n\nИСПРАВЬ ЛОЖНУЮ ИНФОРМАЦИЮ. Правильно: {'; '.join(corrections)}"
                    observer_output.suggested_action = "correct_hallucination"
                    
            except (KeyError, ValueError):
                observer_output = None
        
        # Generate response
        response, next_question, interviewer_thoughts = self.interviewer.generate_response(
            state,
            observer_output,
        )
        
        # Combine internal thoughts
        full_thoughts = state.get("current_internal_thoughts", "")
        if full_thoughts:
            full_thoughts += "\n"
        full_thoughts += interviewer_thoughts
        
        # Update topics covered (next_question now contains the topic area)
        topics_covered = list(state["topics_covered"])
        if next_question and next_question not in topics_covered:
            topics_covered.append(next_question)
        
        # Update conversation history
        new_history = list(state["conversation_history"])
        if state["current_user_input"]:  # Don't add empty input
            new_history.append({"role": "user", "content": state["current_user_input"]})
        new_history.append({"role": "assistant", "content": response})
        
        # Determine phase
        current_phase = state["current_phase"]
        if state["current_turn"] == 0:
            current_phase = InterviewPhase.GREETING.value
        elif observer_output and observer_output.is_candidate_question:
            current_phase = InterviewPhase.CANDIDATE_QUESTION.value
        else:
            current_phase = InterviewPhase.TECHNICAL.value
        
        return {
            **state,
            "agent_response": response,
            "current_question": None,  # Вопросы генерируются LLM динамически
            "current_topic": next_question,  # next_question теперь содержит тему
            "current_internal_thoughts": full_thoughts,
            "conversation_history": new_history,
            "topics_covered": topics_covered,
            "current_phase": current_phase,
            "current_turn": state["current_turn"] + 1,
            # Clear observer output for next turn
            "observer_output": None,
        }
    
    def _feedback_node(self, state: InterviewState) -> InterviewState:
        """Generate final feedback.
        
        Args:
            state: Final interview state.
            
        Returns:
            State with feedback response.
        """
        # Защита от повторной генерации фидбека
        if state.get("current_phase") == InterviewPhase.FEEDBACK.value and state.get("final_feedback"):
            # Фидбек уже сгенерирован, возвращаем существующий
            return state
        
        # Generate feedback
        feedback = self.feedback_generator.generate(state)
        
        # Format for display
        feedback_text = self.feedback_generator.format_feedback_for_display(feedback)
        
        # Log the feedback generation
        feedback_thoughts = "[FeedbackGenerator]: Генерирую финальный отчёт по интервью..."
        
        full_thoughts = state.get("current_internal_thoughts", "")
        if full_thoughts:
            full_thoughts += "\n"
        full_thoughts += feedback_thoughts
        
        # Update conversation history with farewell
        new_history = list(state["conversation_history"])
        if state["current_user_input"]:
            new_history.append({"role": "user", "content": state["current_user_input"]})
        new_history.append({"role": "assistant", "content": feedback_text})
        
        return {
            **state,
            "agent_response": feedback_text,
            "final_feedback": feedback_text,  # Строка согласно формату задания
            "current_internal_thoughts": full_thoughts,
            "conversation_history": new_history,
            "current_phase": InterviewPhase.FEEDBACK.value,
            "should_end": True,  # ВАЖНО: Устанавливаем флаг завершения после генерации фидбека
        }
    
    def _route_after_observer(self, state: InterviewState) -> Literal["fact_checker", "feedback"]:
        """Route after observer analysis."""
        if state["should_end"]:
            return "feedback"
        return "fact_checker"
    
    def _route_after_fact_checker(self, state: InterviewState) -> Literal["interviewer", "feedback"]:
        """Route after fact checker."""
        if state["should_end"]:
            return "feedback"
        return "interviewer"
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine.
        
        Graph structure:
        observer -> fact_checker -> interviewer -> END
               |-> feedback -> END (if wants_to_end_interview)
        
        Returns:
            Compiled graph.
        """
        # Create the graph
        workflow = StateGraph(InterviewState)
        
        # Add nodes (4 agents)
        workflow.add_node("observer", self._observer_node)
        workflow.add_node("fact_checker", self._fact_checker_node)
        workflow.add_node("interviewer", self._interviewer_node)
        workflow.add_node("feedback", self._feedback_node)
        
        # Set entry point - Observer is first (determines intent to end)
        workflow.set_entry_point("observer")
        
        # Add edges
        workflow.add_conditional_edges(
            "observer",
            self._route_after_observer,
            {
                "fact_checker": "fact_checker",
                "feedback": "feedback",
            }
        )
        
        workflow.add_conditional_edges(
            "fact_checker",
            self._route_after_fact_checker,
            {
                "interviewer": "interviewer",
                "feedback": "feedback",
            }
        )
        
        # Interviewer always ends the turn (response ready)
        workflow.add_edge("interviewer", END)
        
        # Feedback always ends
        workflow.add_edge("feedback", END)
        
        return workflow.compile()
    
    def create_session(
        self,
        participant_name: str,
        position: str,
        target_grade: str,
        experience: str,
    ) -> InterviewState:
        """Create a new interview session.
        
        Args:
            participant_name: Name of the candidate.
            position: Position being interviewed for.
            target_grade: Expected grade level.
            experience: Candidate's experience description.
            
        Returns:
            Initial InterviewState.
        """
        # Reset the interviewer's question bank for new session
        self.interviewer.reset()
        
        # Устанавливаем начальную сложность на основе грейда
        grade_to_difficulty = {
            "Junior": 2,
            "Middle": 3,
            "Senior": 4,
        }
        initial_difficulty = grade_to_difficulty.get(target_grade, 2)
        
        return create_initial_state(
            participant_name=participant_name,
            position=position,
            grade=target_grade,
            experience=experience,
            initial_difficulty=initial_difficulty,
        )
    
    def process_input(self, state: InterviewState, user_input: str) -> InterviewState:
        """Process user input and generate response.
        
        Args:
            state: Current interview state.
            user_input: User's message.
            
        Returns:
            Updated state with agent response.
        """
        # Update state with new input
        state = dict(state)  # Make a copy
        state["current_user_input"] = user_input
        
        # Run the graph
        result = self.graph.invoke(state)
        
        return result
    
    def generate_greeting(self, state: InterviewState) -> tuple[InterviewState, str]:
        """Generate the initial greeting.
        
        Args:
            state: Initial state.
            
        Returns:
            Tuple of (updated state, greeting message).
        """
        greeting = self.interviewer.generate_greeting(state)
        
        # Update state
        state = dict(state)  # Make a copy
        state["agent_response"] = greeting
        state["conversation_history"] = [
            {"role": "assistant", "content": greeting}
        ]
        state["current_internal_thoughts"] = "[Interviewer]: Начинаю интервью с приветствия"
        
        return state, greeting


def create_interview_graph(
    max_turns: int = 15,
) -> InterviewWorkflow:
    """Factory function to create an interview workflow.
    
    Args:
        max_turns: Maximum interview turns.
        
    Returns:
        Configured InterviewWorkflow instance.
    """
    return InterviewWorkflow(
        max_turns=max_turns,
    )
