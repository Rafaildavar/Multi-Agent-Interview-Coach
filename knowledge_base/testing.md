# Тестирование в Python

## Типы тестов

### Unit тесты
- Тестируют **отдельные функции/методы**
- Изолированы от внешних зависимостей
- Быстрые (миллисекунды)

### Integration тесты
- Тестируют **взаимодействие компонентов**
- Могут использовать реальную БД
- Медленнее unit тестов

### E2E (End-to-End) тесты
- Тестируют **всю систему**
- Симулируют реального пользователя
- Самые медленные

## pytest

**pytest** — стандарт де-факто для тестирования в Python.

### Основы:
```python
# test_example.py
def test_addition():
    assert 1 + 1 == 2

def test_string():
    assert "hello".upper() == "HELLO"
```

### Fixtures:
```python
import pytest

@pytest.fixture
def database():
    db = Database()
    db.connect()
    yield db  # Тест выполняется здесь
    db.disconnect()

def test_user_creation(database):
    user = database.create_user("John")
    assert user.name == "John"
```

### Parametrize:
```python
@pytest.mark.parametrize("input,expected", [
    (1, 2),
    (2, 4),
    (3, 6),
])
def test_double(input, expected):
    assert input * 2 == expected
```

### Важные флаги:
- `pytest -v` — подробный вывод
- `pytest -x` — остановиться на первой ошибке
- `pytest -k "test_user"` — запуск по имени
- `pytest --cov=myapp` — coverage отчёт

## Mocking

### unittest.mock:
```python
from unittest.mock import Mock, patch, MagicMock

# Mock объект
mock = Mock()
mock.method.return_value = 42
assert mock.method() == 42

# Patch
@patch('mymodule.external_api')
def test_with_mock(mock_api):
    mock_api.return_value = {"data": "test"}
    result = my_function()
    assert result == {"data": "test"}
    mock_api.assert_called_once()
```

### pytest-mock:
```python
def test_with_mocker(mocker):
    mock_api = mocker.patch('mymodule.external_api')
    mock_api.return_value = {"data": "test"}
    result = my_function()
    assert result == {"data": "test"}
```

## Test Coverage

**Coverage** — процент кода, выполненного во время тестов.

```bash
pytest --cov=myapp --cov-report=html
```

### Важно:
- 100% coverage **не гарантирует** отсутствие багов
- Фокусируйтесь на **критических путях**
- Coverage < 60% — тесты недостаточны

## TDD (Test-Driven Development)

1. **Red** — напишите падающий тест
2. **Green** — напишите минимум кода для прохождения
3. **Refactor** — улучшите код, сохраняя тесты зелёными

## Тестирование FastAPI

```python
from fastapi.testclient import TestClient
from myapp import app

client = TestClient(app)

def test_read_main():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Hello World"}

def test_create_user():
    response = client.post("/users/", json={"name": "John"})
    assert response.status_code == 201
```

## Тестирование Django

```python
from django.test import TestCase, Client

class UserTestCase(TestCase):
    def setUp(self):
        self.client = Client()
        User.objects.create(username="testuser")

    def test_user_list(self):
        response = self.client.get('/api/users/')
        self.assertEqual(response.status_code, 200)
```

