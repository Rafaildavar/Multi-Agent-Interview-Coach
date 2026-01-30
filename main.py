#!/usr/bin/env python3
"""Multi-Agent Interview Coach - Main entry point."""

import os
import sys
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from interview_coach.config import Config
from interview_coach.graph.workflow import create_interview_graph
from interview_coach.utils.logger import InterviewLogger


console = Console()


def print_banner():
    """Print the application banner."""
    provider = Config.LLM_PROVIDER.upper()
    model = Config.get_model()
    
    banner = f"""
╔══════════════════════════════════════════════════════════════╗
║           🎯 MULTI-AGENT INTERVIEW COACH 🎯                  ║
║                                                              ║
║   Мультиагентная система для проведения технических         ║
║   интервью с использованием LangGraph                       ║
║                                                              ║
║   Provider: {provider:<10}  Model: {model:<20}     ║
╚══════════════════════════════════════════════════════════════╝
    """
    console.print(banner, style="bold cyan")


def get_candidate_info() -> tuple[str, str, str, str]:
    """Get candidate information from user input.
    
    Returns:
        Tuple of (name, position, grade, experience).
    """
    console.print("\n[bold yellow]📋 Введите информацию о кандидате:[/bold yellow]\n")
    
    name = Prompt.ask("  Имя кандидата", default="Кандидат")
    position = Prompt.ask("  Позиция", default="Backend Developer")
    grade = Prompt.ask("  Грейд (Junior/Middle/Senior)", default="Junior")
    experience = Prompt.ask(
        "  Опыт (краткое описание)",
        default="Пет-проекты на Python, базовые знания SQL"
    )
    
    return name, position, grade, experience


def print_internal_thoughts(thoughts: str, show_thoughts: bool):
    """Print internal agent thoughts if enabled.
    
    Args:
        thoughts: The internal thoughts string.
        show_thoughts: Whether to display thoughts.
    """
    if show_thoughts and thoughts:
        console.print(Panel(
            thoughts,
            title="🧠 Внутренние мысли агентов (скрыто от кандидата)",
            border_style="dim",
            style="dim italic",
        ))


def run_interview():
    """Run the interview session."""
    print_banner()
    
    # Check for API key based on provider
    provider = Config.LLM_PROVIDER
    api_key = Config.get_api_key()
    
    if not api_key:
        key_name = "MISTRAL_API_KEY" if provider == "mistral" else "OPENAI_API_KEY"
        console.print(f"[bold red]❌ Ошибка: {key_name} не установлен![/bold red]")
        console.print("Установите переменную окружения:")
        console.print(f"  export {key_name}='your-key-here'")
        console.print("\nИли создайте файл .env с содержимым:")
        console.print(f"  {key_name}=your-key-here")
        sys.exit(1)
    
    # Get candidate info
    name, position, grade, experience = get_candidate_info()
    
    # Ask about showing internal thoughts
    show_thoughts = Prompt.ask(
        "\n  Показывать внутренние мысли агентов?",
        choices=["да", "нет"],
        default="да"
    ) == "да"
    
    # Initialize workflow and logger
    console.print("\n[bold green]🚀 Инициализация системы...[/bold green]")
    
    try:
        workflow = create_interview_graph()
    except Exception as e:
        console.print(f"[bold red]❌ Ошибка инициализации: {e}[/bold red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    logger = InterviewLogger(log_dir="logs")
    logger.start_session(
        participant_name=name,
        position=position,
        target_grade=grade,
        experience=experience,
    )
    
    # Create initial state
    state = workflow.create_session(
        participant_name=name,
        position=position,
        target_grade=grade,
        experience=experience,
    )
    
    # Generate and display greeting
    console.print("\n[bold green]✅ Система готова! Начинаем интервью...[/bold green]\n")
    console.print("-" * 60)
    
    state, greeting = workflow.generate_greeting(state)
    
    console.print(Panel(
        greeting,
        title="🤖 Интервьюер",
        border_style="blue",
    ))
    
    # Log the greeting
    logger.log_turn(
        user_input="[Начало интервью]",
        internal_thoughts=state.get("current_internal_thoughts", ""),
        agent_response=greeting,
    )
    
    # Show stop hint
    console.print(
        "\n[dim]💡 Для завершения просто скажи: 'хватит', 'давай фидбэк', 'заканчиваем' и т.п.[/dim]\n"
    )
    
    # Main interview loop
    max_iterations = 50  # Защита от бесконечного цикла
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        
        # Get user input
        try:
            user_input = Prompt.ask("[bold cyan]Вы[/bold cyan]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Интервью прервано.[/yellow]")
            break
        
        if not user_input.strip():
            continue
        
        # Проверяем явные команды завершения ДО обработки
        user_input_lower = user_input.lower().strip()
        explicit_stop_commands = ["стоп", "хватит", "заканчиваем", "достаточно", "давай фидбэк", "фидбэк", "итоги"]
        if any(cmd in user_input_lower for cmd in explicit_stop_commands):
            # Принудительно завершаем интервью
            console.print("\n[dim]⏳ Генерирую финальный фидбэк...[/dim]")
            try:
                # Принудительно устанавливаем флаги завершения
                state["should_end"] = True
                state["current_phase"] = "feedback"
                # Генерируем фидбэк принудительно
                state = workflow.process_input(state, user_input)
            except Exception as e:
                console.print(f"[bold red]❌ Ошибка генерации фидбэка: {e}[/bold red]")
                import traceback
                traceback.print_exc()
                # Продолжаем, чтобы сохранить хотя бы частичный лог
        
        # Process input through the workflow
        console.print("\n[dim]⏳ Обрабатываю ответ...[/dim]")
        
        try:
            state = workflow.process_input(state, user_input)
        except Exception as e:
            console.print(f"[bold red]❌ Ошибка обработки: {e}[/bold red]")
            import traceback
            traceback.print_exc()
            # Если ошибка при генерации фидбэка, всё равно завершаем
            if "feedback" in str(e).lower() or state.get("should_end"):
                break
            continue
        
        # Show internal thoughts if enabled
        print_internal_thoughts(
            state.get("current_internal_thoughts", ""),
            show_thoughts
        )
        
        # Display agent response
        response = state.get("agent_response", "")
        
        if state.get("current_phase") == "feedback":
            # Final feedback - display as is (already formatted)
            console.print("\n")
            console.print(response)
        else:
            console.print(Panel(
                response,
                title="🤖 Интервьюер",
                border_style="blue",
            ))
        
        # Log the turn
        logger.log_turn(
            user_input=user_input,
            internal_thoughts=state.get("current_internal_thoughts", ""),
            agent_response=response,
        )
        
        # Check if interview ended
        if state.get("should_end") or state.get("current_phase") == "feedback":
            # Set final feedback - проверяем все возможные варианты
            final_feedback = state.get("final_feedback")
            current_phase = state.get("current_phase", "")
            
            if final_feedback:
                # Фидбэк уже есть в state (строка)
                logger.set_final_feedback(final_feedback)
            elif current_phase == "feedback":
                # Фидбэк должен быть, но его нет - используем agent_response
                feedback_text = state.get("agent_response", "")
                if feedback_text and len(feedback_text) > 100:  # Проверяем, что это действительно фидбэк
                    logger.set_final_feedback(feedback_text)
                else:
                    # Если фидбэк не найден, выводим предупреждение
                    console.print("[yellow]⚠️ Фидбэк не найден в state, но интервью завершено[/yellow]")
            # Завершаем интервью после фидбека
            break
        
        console.print("")  # Empty line for readability
    
    # КРИТИЧНО: Принудительно генерируем фидбэк, если его нет
    if not logger.session_data.get("final_feedback"):
        console.print("\n[yellow]⚠️ Фидбэк не был сгенерирован, генерирую принудительно...[/yellow]")
        try:
            # Принудительно устанавливаем флаги и генерируем фидбэк
            state = dict(state)  # Копируем state
            state["should_end"] = True
            state["current_phase"] = "ending"
            state["current_user_input"] = "[Завершение интервью]"
            
            print("[DEBUG] Принудительно вызываю workflow для генерации фидбэка...")
            state = workflow.process_input(state, "[Завершение интервью]")
            print(f"[DEBUG] После process_input: phase={state.get('current_phase')}, final_feedback={'есть' if state.get('final_feedback') else 'нет'}")
            
            # Пытаемся получить фидбэк из состояния
            final_feedback = state.get("final_feedback") or state.get("agent_response", "")
            if final_feedback and len(final_feedback) > 100:
                logger.set_final_feedback(final_feedback)
                console.print("[green]✅ Фидбэк успешно сгенерирован принудительно[/green]")
            else:
                # Если фидбэк всё ещё не сгенерирован, создаём минимальный
                console.print("[yellow]⚠️ Фидбэк не получен, создаю минимальный[/yellow]")
                logger.set_final_feedback("Фидбэк не был сгенерирован автоматически. Интервью завершено по запросу пользователя.")
        except Exception as e:
            console.print(f"[bold red]❌ Ошибка принудительной генерации фидбэка: {e}[/bold red]")
            import traceback
            traceback.print_exc()
            # Всё равно сохраняем лог с минимальным фидбэком
            logger.set_final_feedback("Ошибка генерации фидбэка. Интервью завершено.")
    
    # Save the log - ВСЕГДА сохраняем, даже если есть ошибки
    try:
        log_path = logger.save()
        console.print(f"\n[bold green]✅ Лог сохранён: {log_path}[/bold green]")
    except Exception as e:
        console.print(f"[bold red]❌ КРИТИЧЕСКАЯ ОШИБКА сохранения лога: {e}[/bold red]")
        import traceback
        traceback.print_exc()
        # Пытаемся сохранить хотя бы частичные данные
        try:
            import json
            from datetime import datetime
            emergency_path = f"logs/emergency_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(emergency_path, "w", encoding="utf-8") as f:
                json.dump(logger.get_session_data(), f, ensure_ascii=False, indent=2)
            console.print(f"[yellow]⚠️ Экстренный лог сохранён: {emergency_path}[/yellow]")
        except:
            console.print("[bold red]❌ НЕ УДАЛОСЬ СОХРАНИТЬ ЛОГ![/bold red]")
    
    console.print("\n[bold cyan]Спасибо за использование Interview Coach! 👋[/bold cyan]\n")


def main():
    """Main entry point."""
    run_interview()


if __name__ == "__main__":
    main()
