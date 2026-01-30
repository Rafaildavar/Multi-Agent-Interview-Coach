"""База вопросов по темам и уровням сложности."""

from dataclasses import dataclass
from typing import Optional
import random


@dataclass
class Question:
    """Структура вопроса."""
    topic: str
    difficulty: int  # 1-5
    question: str
    correct_answer: str
    expected_points: list[str]


# =============================================================================
# ML ENGINEER QUESTIONS
# =============================================================================
ML_QUESTIONS: dict[str, list[dict]] = {
    "ml_fundamentals": [
        {
            "topic": "ml_fundamentals",
            "difficulty": 2,
            "question": "Что такое bias-variance tradeoff? Как он влияет на качество модели?",
            "correct_answer": "Bias (смещение) — ошибка из-за упрощений в модели, ведёт к underfitting. Variance (разброс) — чувствительность к данным, ведёт к overfitting. Tradeoff: уменьшая bias, увеличиваем variance и наоборот. Оптимальная модель балансирует между ними.",
            "expected_points": [
                "bias - ошибка упрощений модели",
                "variance - чувствительность к данным",
                "high bias = underfitting",
                "high variance = overfitting",
                "нужен баланс",
            ],
        },
        {
            "topic": "ml_fundamentals",
            "difficulty": 3,
            "question": "Когда лучше использовать PR-AUC вместо ROC-AUC?",
            "correct_answer": "PR-AUC лучше при несбалансированных классах. ROC-AUC может быть обманчиво высоким при большом дисбалансе (например, 1:1000). PR-AUC фокусируется на положительном классе и лучше отражает качество при редких событиях (fraud, болезни).",
            "expected_points": [
                "PR-AUC лучше при несбалансированных классах",
                "ROC-AUC завышает при дисбалансе",
                "PR-AUC фокусируется на положительном классе",
                "для редких событий (fraud, болезни)",
            ],
        },
        {
            "topic": "ml_fundamentals",
            "difficulty": 3,
            "question": "Как бороться с несбалансированными классами в задаче классификации?",
            "correct_answer": "Методы: 1) Oversampling (SMOTE, ADASYN), 2) Undersampling мажоритарного класса, 3) Class weights в функции потерь, 4) Focal loss, 5) Стратифицированная кросс-валидация, 6) Изменение порога классификации. Выбор метрики: PR-AUC, F1, precision@k.",
            "expected_points": [
                "SMOTE, oversampling",
                "undersampling",
                "class weights в loss",
                "focal loss",
                "правильная метрика (PR-AUC, F1)",
            ],
        },
        {
            "topic": "ml_fundamentals",
            "difficulty": 4,
            "question": "Расскажите про кросс-валидацию. Какие виды существуют и когда какой использовать?",
            "correct_answer": "K-Fold: разбиение на K частей, стандартный выбор. Stratified K-Fold: сохраняет пропорции классов — для несбалансированных данных. Time Series Split: для временных рядов, нельзя 'подглядывать в будущее'. Leave-One-Out: для малых данных. Group K-Fold: когда есть группы (пользователи).",
            "expected_points": [
                "K-Fold - базовый метод",
                "Stratified - для несбалансированных классов",
                "Time Series Split - для временных рядов",
                "Leave-One-Out - для малых данных",
            ],
        },
    ],
    "deep_learning": [
        {
            "topic": "deep_learning",
            "difficulty": 2,
            "question": "Объясните, как работает backpropagation в нейронных сетях.",
            "correct_answer": "Backpropagation вычисляет градиенты функции потерь по весам сети. Сначала forward pass вычисляет выход сети. Затем backward pass применяет chain rule для вычисления градиентов от выхода к входу. Градиенты используются для обновления весов (SGD, Adam).",
            "expected_points": [
                "вычисление градиентов по весам",
                "forward pass -> backward pass",
                "chain rule для градиентов",
                "обновление весов через градиенты",
            ],
        },
        {
            "topic": "deep_learning",
            "difficulty": 3,
            "question": "В чем разница между Batch Normalization и Layer Normalization? Когда что использовать?",
            "correct_answer": "BatchNorm нормализует по batch dimension — работает плохо с маленькими батчами и в inference. LayerNorm нормализует по feature dimension — стабильнее, используется в Transformers. BatchNorm для CNN, LayerNorm для RNN/Transformers.",
            "expected_points": [
                "BatchNorm - по batch dimension",
                "LayerNorm - по feature dimension",
                "BatchNorm плохо с маленькими батчами",
                "LayerNorm в Transformers",
            ],
        },
        {
            "topic": "deep_learning",
            "difficulty": 3,
            "question": "Расскажите про механизм внимания (attention) в Transformers.",
            "correct_answer": "Self-attention позволяет каждому токену 'смотреть' на все другие токены. Query, Key, Value матрицы. Attention weights = softmax(QK^T / sqrt(d_k)). Multi-head attention — несколько attention параллельно для разных 'аспектов'. Positional encoding добавляет информацию о позиции.",
            "expected_points": [
                "Query, Key, Value",
                "softmax(QK^T / sqrt(d_k))",
                "multi-head для разных аспектов",
                "positional encoding для позиции",
            ],
        },
        {
            "topic": "deep_learning",
            "difficulty": 4,
            "question": "Какие техники регуляризации используются в deep learning? Объясните каждую.",
            "correct_answer": "Dropout — случайное зануление нейронов, уменьшает co-adaptation. L1/L2 regularization — штраф на веса. Data augmentation — увеличение данных. Early stopping — остановка при росте val loss. Batch/Layer Norm — неявная регуляризация. Label smoothing — смягчение меток.",
            "expected_points": [
                "Dropout",
                "L1/L2 regularization",
                "Data augmentation",
                "Early stopping",
                "Batch/Layer Normalization",
            ],
        },
        {
            "topic": "deep_learning",
            "difficulty": 5,
            "question": "Как бы вы отладили нейросеть, которая не обучается? Какие шаги предпримете?",
            "correct_answer": "1) Проверить данные (NaN, нормализация). 2) Overfit на 1 батче — проверка forward/backward. 3) Проверить learning rate (слишком большой/маленький). 4) Gradient clipping для exploding gradients. 5) Проверить инициализацию весов. 6) Упростить модель. 7) Визуализировать loss, градиенты, активации.",
            "expected_points": [
                "проверка данных",
                "overfit на 1 батче",
                "learning rate tuning",
                "gradient clipping",
                "визуализация loss и градиентов",
            ],
        },
    ],
    "mlops": [
        {
            "topic": "mlops",
            "difficulty": 3,
            "question": "Что такое data drift и concept drift? Как их детектировать?",
            "correct_answer": "Data drift — изменение распределения входных данных. Concept drift — изменение связи между features и target. Детекция: PSI (Population Stability Index), KS-test, мониторинг статистик features, сравнение с baseline. При drift — ретренировка модели.",
            "expected_points": [
                "data drift - изменение входных данных",
                "concept drift - изменение связи features-target",
                "PSI, KS-test для детекции",
                "мониторинг и ретренировка",
            ],
        },
        {
            "topic": "mlops",
            "difficulty": 3,
            "question": "Как устроен ML pipeline в продакшене? Какие компоненты нужны?",
            "correct_answer": "Компоненты: 1) Data ingestion и валидация. 2) Feature engineering / Feature Store. 3) Training pipeline (версионирование данных, модели). 4) Model Registry. 5) Serving (batch/real-time). 6) Monitoring (метрики модели, drift). 7) CI/CD для моделей.",
            "expected_points": [
                "data ingestion и валидация",
                "feature store",
                "model registry",
                "serving (batch/real-time)",
                "мониторинг и CI/CD",
            ],
        },
        {
            "topic": "mlops",
            "difficulty": 4,
            "question": "Как проводить A/B тесты для ML моделей? Какие метрики смотреть?",
            "correct_answer": "Разделить трафик между старой и новой моделью. Метрики: онлайн-метрики (CTR, конверсия, revenue) важнее офлайн (AUC). Статистическая значимость (p-value). Достаточный размер выборки. Сегментация по группам пользователей. Следить за guardrail metrics.",
            "expected_points": [
                "разделение трафика",
                "онлайн vs офлайн метрики",
                "статистическая значимость",
                "guardrail metrics",
            ],
        },
        {
            "topic": "mlops",
            "difficulty": 4,
            "question": "Расскажите про Feature Store. Зачем он нужен и какие проблемы решает?",
            "correct_answer": "Feature Store — централизованное хранилище features. Решает: 1) Повторное использование features между моделями. 2) Consistency между training и serving (train-serve skew). 3) Версионирование features. 4) Point-in-time correct joins для time series. Примеры: Feast, Tecton, Hopsworks.",
            "expected_points": [
                "централизованное хранилище features",
                "повторное использование",
                "train-serve skew",
                "point-in-time correctness",
            ],
        },
    ],
    "classical_ml": [
        {
            "topic": "classical_ml",
            "difficulty": 2,
            "question": "Объясните, как работает градиентный бустинг. Чем XGBoost отличается от LightGBM?",
            "correct_answer": "Градиентный бустинг строит ансамбль деревьев последовательно, каждое следующее дерево исправляет ошибки предыдущих (фитит градиенты). XGBoost: level-wise рост дерева. LightGBM: leaf-wise рост, быстрее на больших данных, histogram-based splitting. CatBoost: лучше с категориальными features.",
            "expected_points": [
                "последовательное построение деревьев",
                "каждое дерево исправляет ошибки предыдущих",
                "LightGBM быстрее (leaf-wise, histogram)",
                "CatBoost для категориальных данных",
            ],
        },
        {
            "topic": "classical_ml",
            "difficulty": 3,
            "question": "Какие гиперпараметры градиентного бустинга наиболее важны для тюнинга?",
            "correct_answer": "Ключевые: 1) learning_rate — чем меньше, тем больше деревьев нужно. 2) max_depth/num_leaves — контроль сложности. 3) n_estimators с early stopping. 4) min_samples_leaf / min_child_samples. 5) subsample, colsample — регуляризация. Подход: сначала грубый поиск, потом fine-tuning.",
            "expected_points": [
                "learning_rate",
                "max_depth / num_leaves",
                "n_estimators с early stopping",
                "subsample, colsample",
            ],
        },
        {
            "topic": "classical_ml",
            "difficulty": 4,
            "question": "Как бы вы построили рекомендательную систему? Какие подходы существуют?",
            "correct_answer": "Подходы: 1) Collaborative filtering (user-based, item-based). 2) Matrix factorization (ALS, SVD). 3) Content-based — по features товаров. 4) Deep learning (Two-tower, DLRM). 5) Hybrid подходы. Метрики: NDCG, MAP, precision@k, recall@k. Важно: cold start problem, diversity.",
            "expected_points": [
                "collaborative filtering",
                "matrix factorization",
                "content-based",
                "deep learning подходы",
                "cold start problem",
            ],
        },
    ],
}


# =============================================================================
# BACKEND DEVELOPER QUESTIONS
# =============================================================================
BACKEND_QUESTIONS: dict[str, list[dict]] = {
    "python_basics": [
        {
            "topic": "python_basics",
            "difficulty": 1,
            "question": "Какие основные типы данных есть в Python?",
            "correct_answer": "В Python есть следующие основные типы данных: int (целые числа), float (числа с плавающей точкой), str (строки), bool (логический тип), list (списки), dict (словари), tuple (кортежи), set (множества).",
            "expected_points": ["int", "float", "str", "bool", "list", "dict", "tuple", "set"],
        },
        {
            "topic": "python_basics",
            "difficulty": 2,
            "question": "В чем разница между списком (list) и кортежем (tuple) в Python?",
            "correct_answer": "Главное отличие: list изменяемый (mutable), а tuple неизменяемый (immutable). Tuple работает быстрее и занимает меньше памяти. Tuple может использоваться как ключ словаря, а list — нет.",
            "expected_points": [
                "list изменяемый, tuple неизменяемый",
                "tuple быстрее и занимает меньше памяти",
                "tuple может быть ключом словаря",
            ],
        },
        {
            "topic": "python_basics",
            "difficulty": 3,
            "question": "Объясните, что такое декораторы в Python и приведите пример использования.",
            "correct_answer": "Декоратор — это функция, которая принимает другую функцию и возвращает новую функцию с расширенным поведением. Используются для логирования, кэширования, проверки прав доступа. Примеры встроенных: @property, @staticmethod, @classmethod.",
            "expected_points": [
                "функция, которая принимает функцию и возвращает функцию",
                "используются для расширения поведения",
                "примеры: @property, @staticmethod, логирование, кэширование",
            ],
        },
        {
            "topic": "python_basics",
            "difficulty": 4,
            "question": "Как работает GIL в Python и какие у него последствия для многопоточности?",
            "correct_answer": "GIL (Global Interpreter Lock) — это мьютекс, который позволяет только одному потоку выполнять Python байткод в любой момент времени. Это влияет на CPU-bound задачи, делая многопоточность неэффективной. Для IO-bound задач GIL не проблема. Альтернатива — multiprocessing.",
            "expected_points": [
                "Global Interpreter Lock",
                "только один поток выполняет Python байткод",
                "влияет на CPU-bound задачи",
                "IO-bound задачи работают нормально",
                "multiprocessing как альтернатива",
            ],
        },
        {
            "topic": "python_basics",
            "difficulty": 5,
            "question": "Расскажите про метаклассы в Python. Когда их стоит использовать?",
            "correct_answer": "Метакласс — это 'класс класса', определяющий поведение при создании классов. type — базовый метакласс. Метаклассы используют методы __new__ и __init__ для настройки создания классов. Применяются в ORM (Django models), валидации атрибутов, создании API фреймворков.",
            "expected_points": [
                "класс классов",
                "type - базовый метакласс",
                "__new__ и __init__ метакласса",
                "используются для ORM, валидации, API frameworks",
            ],
        },
    ],
    "sql_databases": [
        {
            "topic": "sql_databases",
            "difficulty": 1,
            "question": "Что такое PRIMARY KEY и FOREIGN KEY в базах данных?",
            "correct_answer": "PRIMARY KEY — уникальный идентификатор записи в таблице, не может быть NULL. FOREIGN KEY — ссылка на PRIMARY KEY другой таблицы, обеспечивает связь между таблицами и целостность данных.",
            "expected_points": [
                "PRIMARY KEY уникально идентифицирует запись",
                "FOREIGN KEY ссылается на PRIMARY KEY другой таблицы",
                "обеспечивают целостность данных",
            ],
        },
        {
            "topic": "sql_databases",
            "difficulty": 2,
            "question": "Объясните разницу между INNER JOIN, LEFT JOIN и RIGHT JOIN.",
            "correct_answer": "INNER JOIN возвращает только записи с совпадениями в обеих таблицах. LEFT JOIN возвращает все записи из левой таблицы + совпадения из правой. RIGHT JOIN — все из правой + совпадения из левой.",
            "expected_points": [
                "INNER JOIN - только совпадающие записи",
                "LEFT JOIN - все из левой + совпадения",
                "RIGHT JOIN - все из правой + совпадения",
            ],
        },
        {
            "topic": "sql_databases",
            "difficulty": 3,
            "question": "Что такое индексы в базах данных? Когда их стоит использовать?",
            "correct_answer": "Индексы — структуры данных для ускорения поиска в таблице. Ускоряют SELECT и WHERE, но замедляют INSERT/UPDATE. Создавать на колонках, часто используемых в WHERE, JOIN, ORDER BY. Типы: B-tree, Hash, GIN, GiST.",
            "expected_points": [
                "ускоряют поиск данных",
                "замедляют вставку/обновление",
                "для часто используемых в WHERE/JOIN колонок",
                "B-tree, Hash индексы",
            ],
        },
        {
            "topic": "sql_databases",
            "difficulty": 4,
            "question": "Объясните уровни изоляции транзакций в SQL. Какие проблемы они решают?",
            "correct_answer": "Уровни: READ UNCOMMITTED, READ COMMITTED, REPEATABLE READ, SERIALIZABLE. Решают проблемы: dirty reads (чтение незакоммиченных данных), non-repeatable reads (разные результаты при повторном чтении), phantom reads (появление новых строк). Чем выше уровень — тем больше изоляция, но меньше производительность.",
            "expected_points": [
                "READ UNCOMMITTED, READ COMMITTED, REPEATABLE READ, SERIALIZABLE",
                "dirty reads, non-repeatable reads, phantom reads",
                "trade-off между изоляцией и производительностью",
            ],
        },
        {
            "topic": "sql_databases", 
            "difficulty": 5,
            "question": "Как бы вы оптимизировали медленный SQL запрос? Расскажите про EXPLAIN.",
            "correct_answer": "EXPLAIN показывает план выполнения запроса. EXPLAIN ANALYZE выполняет запрос и показывает реальное время. Оптимизация: добавить индексы, избегать SELECT *, оптимизировать JOIN порядок, использовать партиционирование для больших таблиц, денормализация при необходимости.",
            "expected_points": [
                "EXPLAIN / EXPLAIN ANALYZE",
                "проверка индексов",
                "избегание SELECT *",
                "оптимизация JOIN порядка",
                "партиционирование таблиц",
            ],
        },
    ],
    "web_frameworks": [
        {
            "topic": "web_frameworks",
            "difficulty": 1,
            "question": "Что такое HTTP методы GET и POST? В чем их различие?",
            "correct_answer": "GET — для получения данных, параметры в URL, кэшируется браузером. POST — для отправки данных, параметры в теле запроса, не кэшируется. GET идемпотентный (повторный вызов даёт тот же результат), POST — нет.",
            "expected_points": [
                "GET для получения данных",
                "POST для отправки данных",
                "GET параметры в URL, POST в теле запроса",
                "GET кэшируется, POST нет",
            ],
        },
        {
            "topic": "web_frameworks",
            "difficulty": 2,
            "question": "Объясните паттерн MVC/MVT в веб-фреймворках.",
            "correct_answer": "MVC: Model (данные, бизнес-логика), View (отображение), Controller (обработка запросов, связь Model и View). MVT (Django): Model, View (контроллер), Template (шаблоны для отображения).",
            "expected_points": [
                "Model - данные и бизнес-логика",
                "View - представление/шаблоны",
                "Controller/Template - связь между ними",
            ],
        },
        {
            "topic": "web_frameworks",
            "difficulty": 3,
            "question": "Как работает middleware в Django/FastAPI? Приведите примеры использования.",
            "correct_answer": "Middleware — промежуточный слой, обрабатывающий запросы до view и ответы после. Работает как цепочка. Примеры: аутентификация, логирование запросов, CORS, сжатие ответов, обработка исключений.",
            "expected_points": [
                "обработка запроса/ответа до/после view",
                "аутентификация, логирование, CORS",
                "цепочка обработчиков",
            ],
        },
        {
            "topic": "web_frameworks",
            "difficulty": 4,
            "question": "Расскажите про асинхронность в Python веб-фреймворках. async/await.",
            "correct_answer": "async/await позволяет писать асинхронный код. Работает через event loop и корутины. Не блокирует поток на IO операциях (запросы к БД, HTTP вызовы). FastAPI и aiohttp нативно асинхронны. Django с 3.1 поддерживает async views.",
            "expected_points": [
                "event loop, корутины",
                "не блокирует поток на IO операциях",
                "FastAPI, aiohttp нативно асинхронны",
                "Django 3.1+ поддержка async views",
            ],
        },
        {
            "topic": "web_frameworks",
            "difficulty": 5,
            "question": "Как бы вы спроектировали REST API для высоконагруженного сервиса?",
            "correct_answer": "Версионирование API (v1, v2). Пагинация для списков. Rate limiting для защиты. Кэширование (Redis, Memcached). Горизонтальное масштабирование (load balancer). Мониторинг и алертинг. CDN для статики. Асинхронная обработка тяжёлых задач (Celery).",
            "expected_points": [
                "версионирование API",
                "пагинация, rate limiting",
                "кэширование (Redis)",
                "горизонтальное масштабирование",
                "мониторинг и логирование",
            ],
        },
    ],
    "git_version_control": [
        {
            "topic": "git_version_control",
            "difficulty": 1,
            "question": "Какие основные команды Git вы используете в повседневной работе?",
            "correct_answer": "Основные команды: git add (добавить файлы), git commit (зафиксировать изменения), git push (отправить на сервер), git pull (получить изменения), git branch (работа с ветками), git checkout/switch (переключение), git status (статус), git log (история).",
            "expected_points": [
                "git add, commit, push, pull",
                "git branch, checkout/switch",
                "git status, log",
            ],
        },
        {
            "topic": "git_version_control",
            "difficulty": 2,
            "question": "В чем разница между git merge и git rebase?",
            "correct_answer": "git merge создаёт merge commit, сохраняя историю веток. git rebase переносит коммиты на верх другой ветки, делая историю линейной. Rebase чище, но нельзя делать для публичных веток (переписывает историю).",
            "expected_points": [
                "merge создает merge commit",
                "rebase переносит коммиты",
                "rebase делает историю линейной",
                "не rebase публичные ветки",
            ],
        },
        {
            "topic": "git_version_control",
            "difficulty": 3,
            "question": "Как разрешить конфликт при слиянии веток в Git?",
            "correct_answer": "Git отмечает конфликтующие участки маркерами (<<<<<<<, =======, >>>>>>>). Нужно: 1) Открыть файлы с конфликтами, 2) Выбрать нужные изменения или объединить, 3) Удалить маркеры, 4) git add для файлов, 5) git commit или git merge --continue.",
            "expected_points": [
                "git показывает конфликтующие участки",
                "редактирование файлов вручную",
                "git add после разрешения",
                "git merge --continue или commit",
            ],
        },
    ],
    "architecture": [
        {
            "topic": "architecture",
            "difficulty": 3,
            "question": "Что такое микросервисная архитектура? Какие у неё плюсы и минусы?",
            "correct_answer": "Микросервисы — архитектура, где приложение разбито на независимые сервисы. Плюсы: независимый деплой, масштабируемость, разные технологии. Минусы: сложность, сетевые задержки, распределённые транзакции. Требует DevOps культуры и инфраструктуры.",
            "expected_points": [
                "разделение на независимые сервисы",
                "плюсы: масштабируемость, независимый деплой",
                "минусы: сложность, сетевые задержки",
                "требует DevOps культуры",
            ],
        },
        {
            "topic": "architecture",
            "difficulty": 4,
            "question": "Расскажите про паттерн CQRS. Когда его стоит применять?",
            "correct_answer": "CQRS (Command Query Responsibility Segregation) — разделение операций чтения и записи. Разные модели для read и write. Применять при: высокой нагрузке на чтение, сложной бизнес-логике, необходимости разных оптимизаций для чтения/записи. Часто используется с Event Sourcing.",
            "expected_points": [
                "Command Query Responsibility Segregation",
                "разделение чтения и записи",
                "разные модели для read/write",
                "подходит для сложных доменов",
            ],
        },
        {
            "topic": "architecture",
            "difficulty": 5,
            "question": "Как бы вы обеспечили отказоустойчивость распределённой системы?",
            "correct_answer": "Стратегии: репликация данных, load balancing, circuit breaker pattern, retry с exponential backoff, graceful degradation, health checks, redundancy (несколько инстансов), chaos engineering для тестирования. Использовать Kubernetes для оркестрации.",
            "expected_points": [
                "репликация данных",
                "circuit breaker pattern",
                "graceful degradation",
                "health checks и мониторинг",
            ],
        },
    ],
}


def get_questions_for_position(position: str) -> dict[str, list[dict]]:
    """Возвращает вопросы, подходящие для позиции.
    
    Args:
        position: Название позиции (ML Engineer, Backend Developer и т.д.)
        
    Returns:
        Словарь с вопросами по темам.
    """
    position_lower = position.lower()
    
    # ML-related positions
    if any(term in position_lower for term in ["ml", "machine learning", "data scientist", "ds", "ai"]):
        # ML позиции: ML вопросы + базовый Python + SQL
        questions = dict(ML_QUESTIONS)
        # Добавляем базовые Python и SQL вопросы
        questions["python_basics"] = BACKEND_QUESTIONS.get("python_basics", [])
        questions["sql_databases"] = BACKEND_QUESTIONS.get("sql_databases", [])
        return questions
    
    # Data Engineer
    elif any(term in position_lower for term in ["data engineer", "de", "etl"]):
        questions = dict(BACKEND_QUESTIONS)
        questions["mlops"] = ML_QUESTIONS.get("mlops", [])
        return questions
    
    # Default: Backend Developer
    else:
        return BACKEND_QUESTIONS


class QuestionBank:
    """Банк вопросов для интервью."""
    
    def __init__(self, position: str = "Backend Developer"):
        """Initialize the question bank.
        
        Args:
            position: Позиция кандидата для выбора релевантных вопросов.
        """
        self._position = position
        self._questions = get_questions_for_position(position)
        self._asked_questions: set[str] = set()
        print(f"[QuestionBank] Загружены темы для '{position}': {list(self._questions.keys())}")
    
    def get_topics(self) -> list[str]:
        """Get all available topics.
        
        Returns:
            List of topic names.
        """
        return list(self._questions.keys())
    
    def get_question(
        self,
        topic: Optional[str] = None,
        difficulty: int = 2,
    ) -> Optional[Question]:
        """Get a question from the bank.
        
        Args:
            topic: Specific topic or None for any.
            difficulty: Difficulty level 1-5.
            
        Returns:
            Question object or None if no matching question.
        """
        candidates = []
        
        for topic_name, questions in self._questions.items():
            if topic and topic != topic_name:
                continue
            
            for q in questions:
                # Skip already asked questions
                if q["question"] in self._asked_questions:
                    continue
                
                # Prefer exact difficulty match, but allow ±1
                diff = abs(q["difficulty"] - difficulty)
                if diff <= 1:
                    candidates.append((q, diff))
        
        if not candidates:
            # If no candidates, try any unused question
            for topic_name, questions in self._questions.items():
                for q in questions:
                    if q["question"] not in self._asked_questions:
                        candidates.append((q, 5))
        
        if not candidates:
            return None
        
        # Sort by difficulty difference (prefer exact match)
        candidates.sort(key=lambda x: x[1])
        
        # Pick from top candidates with some randomness
        top_candidates = [c for c in candidates if c[1] == candidates[0][1]]
        selected = random.choice(top_candidates)[0]
        
        # Mark as asked
        self._asked_questions.add(selected["question"])
        
        return Question(
            topic=selected["topic"],
            difficulty=selected["difficulty"],
            question=selected["question"],
            correct_answer=selected["correct_answer"],
            expected_points=selected["expected_points"],
        )
    
    def reset(self) -> None:
        """Reset asked questions for a new session."""
        self._asked_questions.clear()
    
    def get_correct_answer(self, question_text: str) -> Optional[str]:
        """Get the correct answer for a question.
        
        Args:
            question_text: The question text.
            
        Returns:
            Correct answer or None.
        """
        for questions in self._questions.values():
            for q in questions:
                if q["question"] == question_text:
                    return q["correct_answer"]
        return None
