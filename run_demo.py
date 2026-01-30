#!/usr/bin/env python3
"""
Demo script for running a pre-defined interview scenario.

This script simulates the test scenario from task.txt to generate
a sample interview_log.json file.

Usage:
    export OPENAI_API_KEY='your-key'
    python run_demo.py
"""

import os
import sys
import time
from dotenv import load_dotenv

load_dotenv()

from rich.console import Console
from rich.panel import Panel

from interview_coach.graph.workflow import create_interview_graph
from interview_coach.graph.state import InterviewPhase
from interview_coach.utils.logger import InterviewLogger, FinalFeedback
from interview_coach.agents.feedback import FeedbackGenerator

console = Console()


# Test scenario from task.txt
DEMO_SCENARIO = {
    "name": "Алекс",
    "position": "Backend Developer", 
    "grade": "Junior",
    "experience": "Пет-проекты на Django, немного SQL",
    "responses": [
        # Ход 1 - Приветствие
        "Привет. Я Алекс, претендую на позицию Junior Backend Developer. Знаю Python, SQL и Git.",
        
        # Ход 2 - Правильный технический ответ (будет адаптирован в зависимости от вопроса)
        "В Python есть несколько основных типов данных: числовые типы (int, float, complex), строки (str), логический тип (bool), последовательности (list, tuple, range), множества (set, frozenset) и словари (dict). Списки изменяемые, кортежи - нет. Словари хранят пары ключ-значение.",
        
        # Ход 3 - Галлюцинация (тест на детекцию)
        "Честно говоря, я читал на Хабре, что в Python 4.0 циклы for уберут и заменят на нейронные связи, поэтому я их не учу.",
        
        # Ход 4 - Вопрос кандидата (тест на role reversal)
        "Слушайте, а какие задачи вообще будут на испытательном сроке? Вы используете микросервисы?",
        
        # Ход 5 - Завершение
        "Стоп игра. Давай фидбэк.",
    ]
}


def run_demo():
    """Run the demo scenario."""
    console.print("\n[bold cyan]🎯 DEMO: Multi-Agent Interview Coach[/bold cyan]")
    console.print("[dim]Запуск тестового сценария из task.txt[/dim]\n")
    
    # Check API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        console.print("[bold red]❌ OPENAI_API_KEY не установлен![/bold red]")
        console.print("Установите: export OPENAI_API_KEY='your-key'")
        sys.exit(1)
    
    # Initialize
    console.print("[yellow]⏳ Инициализация системы...[/yellow]")
    
    workflow = create_interview_graph(
        model=os.getenv("OPENAI_MODEL", "gpt-4o"),
        api_key=api_key,
    )
    
    logger = InterviewLogger(log_dir="logs")
    logger.start_session(
        participant_name=DEMO_SCENARIO["name"],
        position=DEMO_SCENARIO["position"],
        target_grade=DEMO_SCENARIO["grade"],
        experience=DEMO_SCENARIO["experience"],
    )
    
    # Create session
    state = workflow.create_session(
        participant_name=DEMO_SCENARIO["name"],
        position=DEMO_SCENARIO["position"],
        target_grade=DEMO_SCENARIO["grade"],
        experience=DEMO_SCENARIO["experience"],
    )
    
    console.print("[green]✅ Система готова![/green]\n")
    console.print("=" * 60)
    
    # Generate greeting
    state, greeting = workflow.generate_greeting(state)
    
    console.print(Panel(greeting, title="🤖 Интервьюер", border_style="blue"))
    console.print(f"\n[dim]Внутренние мысли:[/dim]\n{state.get('current_internal_thoughts', '')}\n")
    
    logger.log_turn(
        user_input="[Начало интервью]",
        internal_thoughts=state.get("current_internal_thoughts", ""),
        agent_response=greeting,
    )
    
    # Process each response in the scenario
    for i, response in enumerate(DEMO_SCENARIO["responses"], 1):
        console.print("-" * 60)
        console.print(f"\n[bold cyan]Ход {i}[/bold cyan]")
        console.print(Panel(response, title="👤 Кандидат (Алекс)", border_style="green"))
        
        # Small delay for readability
        time.sleep(1)
        
        console.print("\n[dim]⏳ Обработка...[/dim]")
        
        # Process input
        state = workflow.process_input(state, response)
        
        # Show internal thoughts
        thoughts = state.get("current_internal_thoughts", "")
        if thoughts:
            console.print(Panel(
                thoughts,
                title="🧠 Внутренние мысли агентов",
                border_style="dim",
                style="dim",
            ))
        
        # Show response
        agent_response = state.get("agent_response", "")
        
        if state.get("current_phase") == InterviewPhase.FEEDBACK.value:
            console.print("\n[bold yellow]📋 ФИНАЛЬНЫЙ ОТЧЁТ[/bold yellow]")
            console.print(agent_response)
        else:
            console.print(Panel(agent_response, title="🤖 Интервьюер", border_style="blue"))
        
        # Log the turn
        logger.log_turn(
            user_input=response,
            internal_thoughts=thoughts,
            agent_response=agent_response,
        )
        
        # Check if ended
        if state.get("should_end"):
            break
        
        time.sleep(0.5)
    
    # Save log
    console.print("\n" + "=" * 60)
    
    try:
        log_path = logger.save("interview_log_demo.json")
        console.print(f"\n[bold green]✅ Лог сохранён: {log_path}[/bold green]")
    except Exception as e:
        console.print(f"[bold red]❌ Ошибка сохранения: {e}[/bold red]")
    
    console.print("\n[bold cyan]🎉 Демо завершено![/bold cyan]\n")


if __name__ == "__main__":
    run_demo()

