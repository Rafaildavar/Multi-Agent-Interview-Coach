# Асинхронное программирование в Python

## asyncio

**asyncio** — встроенная библиотека для написания конкурентного кода с использованием синтаксиса async/await.

### Ключевые концепции:

- **Coroutine** (корутина) — функция, объявленная с `async def`
- **Event Loop** — цикл событий, управляющий выполнением корутин
- **Task** — обёртка для запуска корутины в event loop
- **Future** — объект, представляющий результат асинхронной операции

### Важные факты:

1. `await` можно использовать **только внутри** async функций
2. `asyncio.run()` — точка входа для запуска async кода (Python 3.7+)
3. `asyncio.gather()` — параллельный запуск нескольких корутин
4. `asyncio.create_task()` — создание Task из корутины

```python
import asyncio

async def fetch_data(url):
    await asyncio.sleep(1)  # симуляция I/O
    return f"Data from {url}"

async def main():
    # Параллельное выполнение
    results = await asyncio.gather(
        fetch_data("url1"),
        fetch_data("url2"),
    )
    return results

asyncio.run(main())
```

## async vs threading vs multiprocessing

| Подход | Когда использовать | GIL |
|--------|-------------------|-----|
| **asyncio** | I/O-bound, много соединений | Не проблема (один поток) |
| **threading** | I/O-bound, простые случаи | Ограничивает CPU-bound |
| **multiprocessing** | CPU-bound задачи | Обходит (отдельные процессы) |

## aiohttp

**aiohttp** — асинхронный HTTP клиент/сервер.

```python
import aiohttp

async def fetch(url):
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            return await response.text()
```

## Частые ошибки:

1. **Забыть await** — корутина не выполнится
2. **Блокирующий код в async** — блокирует весь event loop
3. **Смешивание sync/async** — используйте `asyncio.to_thread()` для sync кода

## Event Loop

- В Python 3.10+ `asyncio.get_event_loop()` deprecated в main thread
- Используйте `asyncio.run()` или `asyncio.get_running_loop()`
- Нельзя вызывать `asyncio.run()` внутри уже работающего event loop

