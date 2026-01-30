"""
🎓 AI Interview Coach - Web Interface
Мультиагентная система для проведения технических интервью

Для видеозащиты магистратуры
"""

import streamlit as st
import json
import time
from datetime import datetime
from pathlib import Path

# Page config
st.set_page_config(
    page_title="AI Interview Coach",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS для красивого интерфейса
st.markdown("""
<style>
    /* Main theme */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    /* Header */
    .main-header {
        background: linear-gradient(90deg, #e94560 0%, #ff6b6b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        color: #a0a0a0;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    /* Chat messages */
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 5px 20px;
        margin: 0.5rem 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #2d3436 0%, #636e72 100%);
        color: #f5f5f5;
        padding: 1rem 1.5rem;
        border-radius: 20px 20px 20px 5px;
        margin: 0.5rem 0;
        max-width: 80%;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    
    /* Agent badges */
    .agent-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 15px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    
    .observer-badge { background: #00b894; color: white; }
    .factchecker-badge { background: #fdcb6e; color: #2d3436; }
    .interviewer-badge { background: #0984e3; color: white; }
    .feedback-badge { background: #e17055; color: white; }
    
    /* Metrics cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #e94560, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Sidebar */
    .sidebar-section {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    
    /* Internal thoughts */
    .thoughts-box {
        background: rgba(0, 0, 0, 0.3);
        border-left: 4px solid #e94560;
        padding: 1rem;
        border-radius: 0 10px 10px 0;
        font-family: 'Monaco', monospace;
        font-size: 0.85rem;
        color: #b0b0b0;
        margin: 0.5rem 0;
        max-height: 200px;
        overflow-y: auto;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #e94560 0%, #ff6b6b 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(233, 69, 96, 0.4);
    }
    
    /* Input */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 15px;
        color: white;
    }
    
    /* Architecture diagram */
    .arch-box {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "interview_started" not in st.session_state:
        st.session_state.interview_started = False
    if "workflow" not in st.session_state:
        st.session_state.workflow = None
    if "state" not in st.session_state:
        st.session_state.state = None
    if "turn_count" not in st.session_state:
        st.session_state.turn_count = 0
    if "internal_thoughts" not in st.session_state:
        st.session_state.internal_thoughts = []
    if "interview_ended" not in st.session_state:
        st.session_state.interview_ended = False


def render_header():
    """Render the main header."""
    st.markdown('<h1 class="main-header">🎓 AI Interview Coach</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Мультиагентная система для технических интервью с RAG и Reranking</p>', unsafe_allow_html=True)


def render_architecture():
    """Render architecture diagram in sidebar."""
    st.sidebar.markdown("### 🏗️ Архитектура системы")
    
    st.sidebar.markdown("""
    ```
    ┌─────────────┐
    │   User      │
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │  Observer   │ ← Анализ ответов
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │ FactChecker │ ← RAG + Reranking
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │ Interviewer │ ← Генерация ответа
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │  Feedback   │ ← RAG для ресурсов
    └─────────────┘
    ```
    """)


def render_agent_status():
    """Render agent status in sidebar."""
    st.sidebar.markdown("### 🤖 Статус агентов")
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.markdown('<span class="agent-badge observer-badge">Observer</span>', unsafe_allow_html=True)
        st.markdown('<span class="agent-badge factchecker-badge">FactChecker</span>', unsafe_allow_html=True)
    with col2:
        st.markdown('<span class="agent-badge interviewer-badge">Interviewer</span>', unsafe_allow_html=True)
        st.markdown('<span class="agent-badge feedback-badge">Feedback</span>', unsafe_allow_html=True)


def render_metrics():
    """Render interview metrics."""
    col1, col2, col3, col4 = st.columns(4)
    
    # Safely get state as dict
    state = st.session_state.state
    is_valid_state = state and isinstance(state, dict)
    
    with col1:
        st.metric("🔄 Ходов", st.session_state.turn_count)
    with col2:
        difficulty = state.get("current_difficulty", 2) if is_valid_state else 2
        st.metric("📊 Сложность", f"{difficulty}/5")
    with col3:
        topics = len(state.get("topics_covered", [])) if is_valid_state else 0
        st.metric("📚 Тем", topics)
    with col4:
        if is_valid_state and state.get("candidate_analysis"):
            analysis = state["candidate_analysis"]
            if hasattr(analysis, "overall_performance"):
                perf = analysis.overall_performance
            elif isinstance(analysis, dict):
                perf = analysis.get("overall_performance", 50)
            else:
                perf = 50
            st.metric("⭐ Оценка", f"{perf}%")
        else:
            st.metric("⭐ Оценка", "—")


def render_chat():
    """Render chat messages."""
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-message">👤 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="assistant-message">🤖 {msg["content"]}</div>', unsafe_allow_html=True)


def render_thoughts():
    """Render internal thoughts panel."""
    if st.session_state.internal_thoughts:
        with st.expander("🧠 Внутренние мысли агентов (последний ход)", expanded=False):
            thoughts = st.session_state.internal_thoughts[-1] if st.session_state.internal_thoughts else ""
            st.markdown(f'<div class="thoughts-box">{thoughts}</div>', unsafe_allow_html=True)


def start_interview(name: str, position: str, grade: str, experience: str):
    """Start a new interview session."""
    try:
        # Progress bar for long initialization
        progress_bar = st.progress(0, text="🚀 Инициализация системы...")
        
        progress_bar.progress(10, text="📦 Загрузка модулей...")
        from interview_coach.graph.workflow import InterviewWorkflow
        from interview_coach.graph.state import create_initial_state
        
        progress_bar.progress(30, text="🤖 Инициализация агентов (без RAG для скорости)...")
        
        # Initialize workflow WITHOUT RAG for faster startup
        # RAG включен по умолчанию (lazy-loaded при первом использовании)
        import os
        # os.environ["DISABLE_RAG"] = "1"  # Раскомментируй для отключения RAG
        
        workflow = InterviewWorkflow(max_turns=15)
        st.session_state.workflow = workflow
        
        progress_bar.progress(60, text="👤 Создание сессии...")
        
        # Create initial state
        state = workflow.create_session(
            participant_name=name,
            position=position,
            target_grade=grade,
            experience=experience,
        )
        st.session_state.state = state
        
        progress_bar.progress(80, text="💬 Генерация приветствия...")
        
        # Generate greeting (returns state, greeting - not greeting, state!)
        state, greeting = workflow.generate_greeting(state)
        st.session_state.state = state
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": greeting
        })
        st.session_state.internal_thoughts.append("[Interviewer]: Начинаю интервью с приветствия")
        st.session_state.interview_started = True
        st.session_state.turn_count = 1
        
        progress_bar.progress(100, text="✅ Готово!")
        time.sleep(0.5)
        progress_bar.empty()
            
        return True
    except Exception as e:
        st.error(f"❌ Ошибка инициализации: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return False


def process_message(user_input: str):
    """Process user message and get response."""
    if not st.session_state.workflow or not st.session_state.state:
        st.error("Интервью не начато!")
        return
    
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })
    
    try:
        with st.spinner("🤔 Агенты анализируют ответ..."):
            # Process input
            state = st.session_state.workflow.process_input(
                st.session_state.state,
                user_input
            )
            st.session_state.state = state
            st.session_state.turn_count += 1
            
            # Get response safely
            response = "Произошла ошибка при генерации ответа."
            if isinstance(state, dict):
                interviewer_output = state.get("interviewer_output")
                if interviewer_output:
                    if hasattr(interviewer_output, "response"):
                        response = interviewer_output.response
                    elif isinstance(interviewer_output, dict):
                        response = interviewer_output.get("response", response)
                # Fallback to agent_response
                if response == "Произошла ошибка при генерации ответа.":
                    response = state.get("agent_response", response)
            
            # Get internal thoughts
            thoughts = state.get("current_internal_thoughts", "") if isinstance(state, dict) else ""
            st.session_state.internal_thoughts.append(thoughts)
            
            # Add assistant message
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })
            
            # Check if interview ended
            if isinstance(state, dict) and state.get("should_end"):
                st.session_state.interview_ended = True
                
    except Exception as e:
        st.error(f"❌ Ошибка: {str(e)}")
        import traceback
        st.code(traceback.format_exc())


def render_feedback():
    """Render final feedback."""
    state = st.session_state.state
    is_valid_state = state and isinstance(state, dict)
    
    if st.session_state.interview_ended and is_valid_state:
        st.markdown("---")
        st.markdown("## 📋 Финальный отчёт")
        
        # Generate feedback if not already done
        if state.get("interviewer_output"):
            output = state["interviewer_output"]
            response = output.response if hasattr(output, "response") else str(output)
            if "ФИНАЛЬНЫЙ ОТЧЁТ" in response:
                st.markdown(response)
            else:
                st.info("Фидбэк генерируется...")


def save_session():
    """Save session to JSON."""
    state = st.session_state.state
    if not state or not isinstance(state, dict):
        return None
    
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = state.get("participant_name", "unknown").replace(" ", "_")[:20]
    filename = logs_dir / f"interview_log_{name}_{timestamp}.json"
    
    session_data = {
        "participant_name": state.get("participant_name", ""),
        "turns": [],
        "final_feedback": None,
    }
    
    for i, (msg, thoughts) in enumerate(zip(
        [m for m in st.session_state.messages],
        st.session_state.internal_thoughts + [""] * 100  # Pad with empty
    )):
        if msg["role"] == "user":
            # Find corresponding assistant message
            if i + 1 < len(st.session_state.messages):
                assistant_msg = st.session_state.messages[i + 1]
                session_data["turns"].append({
                    "turn_id": len(session_data["turns"]) + 1,
                    "user_input": msg["content"],
                    "internal_thoughts": thoughts,
                    "agent_response": assistant_msg["content"] if assistant_msg["role"] == "assistant" else ""
                })
    
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(session_data, f, ensure_ascii=False, indent=2)
    
    return filename


def main():
    """Main application."""
    init_session_state()
    render_header()
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Настройки")
        render_architecture()
        render_agent_status()
        
        st.markdown("---")
        st.markdown("### 📊 Технологии")
        st.markdown("""
        - **LangGraph** — оркестрация
        - **Mistral AI** — LLM
        - **ChromaDB** — векторная БД
        - **RAG + Reranking** — поиск
        """)
        
        if st.button("🗑️ Сбросить интервью"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    
    # Main content
    if not st.session_state.interview_started:
        # Start form
        st.markdown("### 👤 Данные кандидата")
        
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Имя", placeholder="Иван Петров")
            position = st.text_input("Позиция", placeholder="Python Backend Developer")
        with col2:
            grade = st.selectbox("Грейд", ["Junior", "Middle", "Senior"])
            experience = st.text_area("Опыт", placeholder="Студент 3 курса, пет-проекты на Django...")
        
        if st.button("🚀 Начать интервью", type="primary"):
            if name and position:
                if start_interview(name, position, grade, experience):
                    st.rerun()
            else:
                st.warning("Заполните имя и позицию!")
    
    else:
        # Interview in progress
        render_metrics()
        st.markdown("---")
        
        # Chat
        render_chat()
        render_thoughts()
        
        # Input
        if not st.session_state.interview_ended:
            user_input = st.chat_input("Введите ответ...")
            if user_input:
                process_message(user_input)
                st.rerun()
        else:
            render_feedback()
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("💾 Сохранить лог"):
                    filepath = save_session()
                    if filepath:
                        st.success(f"✅ Сохранено: {filepath}")
            with col2:
                if st.button("🔄 Новое интервью"):
                    for key in list(st.session_state.keys()):
                        del st.session_state[key]
                    st.rerun()


if __name__ == "__main__":
    main()

