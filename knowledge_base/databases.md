# Базы данных для Python Backend

## SQL vs NoSQL

### SQL (реляционные):
- **PostgreSQL** — продвинутая, ACID, расширяемая
- **MySQL** — популярная, быстрая для чтения
- **SQLite** — встроенная, файловая

### NoSQL:
- **MongoDB** — документо-ориентированная (JSON/BSON)
- **Redis** — in-memory key-value хранилище
- **Cassandra** — распределённая, высокая доступность

## ACID

**A**tomicity — транзакция выполняется полностью или не выполняется вовсе
**C**onsistency — БД переходит из одного валидного состояния в другое
**I**solation — параллельные транзакции не влияют друг на друга
**D**urability — завершённые транзакции сохраняются даже при сбое

## Индексы

### Типы индексов в PostgreSQL:
- **B-tree** — по умолчанию, для сравнений (<, >, =, BETWEEN)
- **Hash** — только для равенства (=)
- **GiST** — для геометрии, полнотекстового поиска
- **GIN** — для массивов, JSONB, полнотекстового поиска

### Важно:
- Индексы **ускоряют чтение**, но **замедляют запись**
- Составной индекс (a, b) эффективен для поиска по (a) или (a, b), но **не** по (b)
- EXPLAIN ANALYZE — для анализа плана запроса

## ORM в Python

### SQLAlchemy
- Два режима: Core (SQL-выражения) и ORM (объектная модель)
- Session — единица работы (Unit of Work pattern)
- Поддержка миграций через Alembic

```python
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

engine = create_engine("postgresql://user:pass@localhost/db")
with Session(engine) as session:
    user = session.query(User).filter_by(name="John").first()
```

### Django ORM
- Встроен в Django
- QuerySet — ленивый, цепочечный API
- Миграции встроены

## N+1 проблема

**Проблема**: Запрос списка + отдельный запрос для каждого связанного объекта.

**Решение**:
- SQLAlchemy: `joinedload()`, `selectinload()`
- Django: `select_related()`, `prefetch_related()`

```python
# Плохо: N+1 запросов
users = session.query(User).all()
for user in users:
    print(user.posts)  # Отдельный запрос!

# Хорошо: 1-2 запроса
from sqlalchemy.orm import joinedload
users = session.query(User).options(joinedload(User.posts)).all()
```

## Транзакции

```python
# SQLAlchemy
with session.begin():
    session.add(user)
    session.add(order)
# Автоматический commit или rollback

# Ручное управление
try:
    session.add(user)
    session.commit()
except:
    session.rollback()
    raise
```

## Redis

- **Структуры данных**: strings, lists, sets, sorted sets, hashes
- **Использование**: кэш, очереди, pub/sub, сессии
- **Персистентность**: RDB (снимки), AOF (лог операций)
- **TTL**: можно устанавливать время жизни ключей

```python
import redis

r = redis.Redis(host='localhost', port=6379, db=0)
r.set('key', 'value', ex=3600)  # TTL 1 час
r.get('key')
```

