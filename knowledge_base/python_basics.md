# Python: Базовые концепции

## Типы данных в Python

### Встроенные типы данных:
- **int** - целые числа (неограниченной точности)
- **float** - числа с плавающей точкой (64-bit IEEE 754)
- **str** - строки (неизменяемые последовательности Unicode)
- **bool** - логический тип (True/False, подкласс int)
- **NoneType** - тип None

### Коллекции:
- **list** - изменяемый упорядоченный список
- **tuple** - неизменяемый упорядоченный кортеж
- **dict** - изменяемый словарь (хеш-таблица)
- **set** - изменяемое множество уникальных элементов
- **frozenset** - неизменяемое множество

## GIL (Global Interpreter Lock)

**Факт**: GIL — это мьютекс, который защищает доступ к объектам Python, предотвращая одновременное выполнение байткода несколькими потоками.

**Важно**:
- GIL блокирует **все** потоки при выполнении Python байткода, не только CPU-bound
- I/O операции **освобождают** GIL (поэтому многопоточность эффективна для I/O-bound задач)
- Для CPU-bound задач используйте **multiprocessing** вместо threading
- GIL существует только в CPython, в Jython и IronPython его нет

## Менеджеры контекста

**with statement** автоматически вызывает:
1. `__enter__()` при входе в блок
2. `__exit__()` при выходе (даже при исключении)

```python
with open('file.txt', 'r') as f:
    data = f.read()
# f.close() вызывается автоматически
```

## Декораторы

Декоратор — это функция, принимающая функцию и возвращающая новую функцию.

```python
def my_decorator(func):
    def wrapper(*args, **kwargs):
        print("Before")
        result = func(*args, **kwargs)
        print("After")
        return result
    return wrapper

@my_decorator
def say_hello():
    print("Hello!")
```

## Генераторы

- Используют `yield` вместо `return`
- Ленивое вычисление (lazy evaluation)
- Экономят память при работе с большими данными
- `yield from` для делегирования генератору

```python
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b
```

## Изменяемость (Mutability)

**Изменяемые** (mutable): list, dict, set, bytearray
**Неизменяемые** (immutable): int, float, str, tuple, frozenset, bytes

**Важно**: При передаче изменяемого объекта в функцию, изменения влияют на оригинал!

