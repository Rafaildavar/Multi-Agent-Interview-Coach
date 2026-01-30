# Web-фреймворки Python

## FastAPI

### Особенности:
- **Асинхронный** (на базе Starlette)
- **Автоматическая документация** (Swagger UI, ReDoc)
- **Валидация через Pydantic**
- **Dependency Injection** встроен
- Один из самых **быстрых** Python фреймворков

### Пример:
```python
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel

app = FastAPI()

class User(BaseModel):
    name: str
    email: str

@app.post("/users/")
async def create_user(user: User):
    return {"user": user}

@app.get("/users/{user_id}")
async def get_user(user_id: int):
    if user_id < 0:
        raise HTTPException(status_code=404, detail="User not found")
    return {"user_id": user_id}
```

### Dependency Injection:
```python
async def get_db():
    db = Database()
    try:
        yield db
    finally:
        db.close()

@app.get("/items/")
async def read_items(db: Database = Depends(get_db)):
    return db.get_items()
```

## Django

### Особенности:
- **"Batteries included"** — всё из коробки
- **MTV** (Model-Template-View) архитектура
- Встроенная **админка**
- **ORM**, миграции, аутентификация
- **Синхронный** по умолчанию (async с Django 3.1+)

### Структура проекта:
```
myproject/
├── manage.py
├── myproject/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
└── myapp/
    ├── models.py
    ├── views.py
    ├── urls.py
    └── templates/
```

### Django REST Framework (DRF):
- Сериализаторы (Serializers)
- ViewSets и Routers
- Permissions и Throttling
- Pagination

## Flask

### Особенности:
- **Микрофреймворк** — минимум из коробки
- **Расширяемый** через Flask extensions
- **Синхронный** (async через flask[async])
- Простой для изучения

```python
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/api/users', methods=['GET', 'POST'])
def users():
    if request.method == 'POST':
        data = request.json
        return jsonify(data), 201
    return jsonify([])
```

## Сравнение

| Критерий | FastAPI | Django | Flask |
|----------|---------|--------|-------|
| Скорость | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| Простота | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Функционал | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| Async | Нативный | Частично | Extension |
| Документация | Авто | Ручная | Ручная |

## REST API Best Practices

### HTTP методы:
- **GET** — получение (идемпотентный)
- **POST** — создание
- **PUT** — полное обновление (идемпотентный)
- **PATCH** — частичное обновление
- **DELETE** — удаление (идемпотентный)

### Статус коды:
- **200** OK
- **201** Created
- **204** No Content
- **400** Bad Request
- **401** Unauthorized
- **403** Forbidden
- **404** Not Found
- **422** Unprocessable Entity
- **500** Internal Server Error

### Версионирование API:
- URL: `/api/v1/users`
- Header: `Accept: application/vnd.api+json; version=1`
- Query: `/api/users?version=1`

