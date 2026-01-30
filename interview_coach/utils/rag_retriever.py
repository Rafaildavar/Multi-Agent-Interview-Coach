"""RAG Retriever - Retrieval-Augmented Generation с Reranking.

Архитектура:
1. Initial Retrieval: Vector similarity search (bi-encoder) — быстрый, но грубый
2. Reranking: Cross-encoder — медленнее, но точнее
3. Final Results: Top-K после переранжирования
"""

import os
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class Reranker:
    """Cross-Encoder Reranker для улучшения качества поиска.
    
    Cross-Encoder принимает пару (query, document) и выдаёт score релевантности.
    Это точнее чем bi-encoder (embeddings), но медленнее.
    """
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        """Инициализация Reranker.
        
        Args:
            model_name: Модель cross-encoder для reranking.
        """
        self.model = None
        self.model_name = model_name
        self._load_model()
    
    def _load_model(self) -> None:
        """Загружает модель cross-encoder."""
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
            print(f"[Reranker] Cross-Encoder загружен: {self.model_name}")
        except Exception as e:
            print(f"[Reranker] Не удалось загрузить модель: {e}")
            self.model = None
    
    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Переранжирует документы по релевантности к запросу.
        
        Args:
            query: Поисковый запрос.
            documents: Список документов для ранжирования.
            top_k: Количество лучших результатов.
            
        Returns:
            Список кортежей (document, score) отсортированный по убыванию score.
        """
        if not self.model or not documents:
            # Fallback: return as-is with dummy scores
            return [(doc, 1.0 - i * 0.1) for i, doc in enumerate(documents[:top_k])]
        
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Get scores from cross-encoder
        scores = self.model.predict(pairs)
        
        # Sort by score descending
        doc_scores = list(zip(documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:top_k]
    
    def is_available(self) -> bool:
        """Проверяет доступность reranker."""
        return self.model is not None


class RAGRetriever:
    """RAG система для извлечения релевантной информации из базы знаний.
    
    Используется для:
    1. Проверки фактов в ответах кандидата (FactChecker)
    2. Подбора вопросов по теме (Interviewer)
    3. Рекомендации ресурсов (FeedbackGenerator)
    """
    
    def __init__(
        self,
        knowledge_base_path: str = "knowledge_base",
        persist_directory: str = ".chroma_db_small",  # Отдельная БД для маленькой модели
        # Самая маленькая модель (~80MB) - быстрая загрузка
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_reranking: bool = False,  # Отключаем reranker для скорости
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        """Инициализация RAG с опциональным Reranking.
        
        Args:
            knowledge_base_path: Путь к директории с документами.
            persist_directory: Путь для сохранения векторной БД.
            embedding_model: Модель для эмбеддингов (мультиязычная для русского).
            use_reranking: Использовать ли reranking (по умолчанию True).
            reranker_model: Модель cross-encoder для reranking.
        """
        self.knowledge_base_path = Path(knowledge_base_path)
        self.persist_directory = persist_directory
        self.use_reranking = use_reranking
        
        # Используем мультиязычную модель для поддержки русского языка
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Инициализируем Reranker
        self.reranker: Optional[Reranker] = None
        if use_reranking:
            self.reranker = Reranker(model_name=reranker_model)
            if not self.reranker.is_available():
                print("[RAG] Reranker недоступен, работаем без него")
                self.use_reranking = False
        
        self.vectorstore: Optional[Chroma] = None
        self._initialize_vectorstore()
    
    def _initialize_vectorstore(self) -> None:
        """Инициализирует или загружает векторное хранилище."""
        # Проверяем, существует ли уже база
        if os.path.exists(self.persist_directory):
            print("[RAG] Загрузка существующей векторной базы...")
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
            )
        else:
            print("[RAG] Создание новой векторной базы из knowledge_base/...")
            self._build_vectorstore()
    
    def _build_vectorstore(self) -> None:
        """Создаёт векторное хранилище из документов."""
        if not self.knowledge_base_path.exists():
            print(f"[RAG] Директория {self.knowledge_base_path} не найдена. RAG отключен.")
            return
        
        # Загружаем markdown файлы
        loader = DirectoryLoader(
            str(self.knowledge_base_path),
            glob="**/*.md",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        
        documents = loader.load()
        
        if not documents:
            print("[RAG] Документы не найдены в knowledge_base/")
            return
        
        print(f"[RAG] Загружено {len(documents)} документов")
        
        # Разбиваем на чанки
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
        )
        
        splits = text_splitter.split_documents(documents)
        print(f"[RAG] Создано {len(splits)} чанков")
        
        # Создаём векторное хранилище
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
        )
        
        print("[RAG] Векторная база создана и сохранена")
    
    def retrieve(self, query: str, k: int = 3, use_reranking: Optional[bool] = None) -> list[str]:
        """Извлекает релевантные документы по запросу с опциональным reranking.
        
        Процесс:
        1. Vector search: получаем k*3 кандидатов (быстро)
        2. Reranking: cross-encoder переранжирует кандидатов (точно)
        3. Return: топ-k после reranking
        
        Args:
            query: Поисковый запрос.
            k: Количество документов для извлечения.
            use_reranking: Использовать ли reranking (None = использовать настройку по умолчанию).
            
        Returns:
            Список релевантных текстовых фрагментов.
        """
        if self.vectorstore is None:
            return []
        
        should_rerank = use_reranking if use_reranking is not None else self.use_reranking
        
        if should_rerank and self.reranker and self.reranker.is_available():
            # Retrieve more candidates for reranking
            candidates_k = min(k * 3, 15)  # Get 3x candidates, max 15
            docs = self.vectorstore.similarity_search(query, k=candidates_k)
            candidates = [doc.page_content for doc in docs]
            
            # Rerank
            reranked = self.reranker.rerank(query, candidates, top_k=k)
            return [doc for doc, score in reranked]
        else:
            # Simple retrieval without reranking
            docs = self.vectorstore.similarity_search(query, k=k)
            return [doc.page_content for doc in docs]
    
    def retrieve_with_scores(self, query: str, k: int = 3, use_reranking: Optional[bool] = None) -> list[tuple[str, float]]:
        """Извлекает документы с оценками релевантности (с reranking).
        
        Args:
            query: Поисковый запрос.
            k: Количество документов.
            use_reranking: Использовать ли reranking.
            
        Returns:
            Список кортежей (текст, score).
        """
        if self.vectorstore is None:
            return []
        
        should_rerank = use_reranking if use_reranking is not None else self.use_reranking
        
        if should_rerank and self.reranker and self.reranker.is_available():
            # Retrieve more candidates for reranking
            candidates_k = min(k * 3, 15)
            docs = self.vectorstore.similarity_search(query, k=candidates_k)
            candidates = [doc.page_content for doc in docs]
            
            # Rerank and return with scores
            return self.reranker.rerank(query, candidates, top_k=k)
        else:
            # Simple retrieval
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            return [(doc.page_content, score) for doc, score in results]
    
    def get_context_for_fact_check(self, claim: str, topic: str = "") -> str:
        """Получает контекст для проверки факта.
        
        Args:
            claim: Утверждение для проверки.
            topic: Тема (опционально).
            
        Returns:
            Форматированный контекст из базы знаний.
        """
        query = f"{topic} {claim}" if topic else claim
        
        relevant_docs = self.retrieve(query, k=4)
        
        if not relevant_docs:
            return "Информация в базе знаний не найдена."
        
        context = "\n\n---\n\n".join(relevant_docs)
        return f"## Релевантная информация из базы знаний:\n\n{context}"
    
    def get_learning_resources(self, topics: list[str], k_per_topic: int = 3) -> list[dict]:
        """Получает рекомендации по обучению для указанных тем.
        
        Ищет в knowledge_base/resources/ курсы, статьи, документацию.
        
        Args:
            topics: Список тем для изучения (knowledge gaps).
            k_per_topic: Количество ресурсов на тему.
            
        Returns:
            Список рекомендаций в формате:
            [{"topic": "...", "resource": "...", "url": "...", "type": "..."}]
        """
        if self.vectorstore is None:
            return []
        
        resources = []
        seen_resources = set()  # Avoid duplicates
        
        # Оптимизация: ограничиваем количество тем и уменьшаем k_per_topic для скорости
        limited_topics = topics[:3]  # Максимум 3 темы
        reduced_k = min(k_per_topic, 2)  # Максимум 2 ресурса на тему
        
        for topic in limited_topics:
            # Search for learning resources
            query = f"курс обучение ресурс документация {topic}"
            docs = self.vectorstore.similarity_search(query, k=reduced_k + 1)  # Меньше документов для поиска
            
            for doc in docs:
                content = doc.page_content
                
                # Parse resource from content
                parsed = self._parse_resource_from_content(content, topic)
                
                if parsed and parsed.get("resource") not in seen_resources:
                    seen_resources.add(parsed.get("resource"))
                    resources.append(parsed)
                    
                    if len([r for r in resources if r["topic"] == topic]) >= k_per_topic:
                        break
        
        return resources
    
    def _parse_resource_from_content(self, content: str, topic: str) -> dict | None:
        """Парсит информацию о ресурсе из контента.
        
        Args:
            content: Текст чанка из knowledge base.
            topic: Тема для которой ищем ресурс.
            
        Returns:
            Словарь с информацией о ресурсе или None.
        """
        lines = content.strip().split('\n')
        
        resource_name = None
        url = None
        resource_type = "article"  # default
        
        for line in lines:
            line = line.strip()
            
            # Find resource name (usually after - **...)
            if line.startswith('- **') and '**' in line[4:]:
                # Extract name between ** **
                start = line.find('**') + 2
                end = line.find('**', start)
                if end > start:
                    resource_name = line[start:end]
                    
                    # Determine type
                    lower_name = resource_name.lower()
                    if 'курс' in lower_name or 'course' in lower_name:
                        resource_type = "course"
                    elif 'книга' in lower_name or 'book' in lower_name:
                        resource_type = "book"
                    elif 'документация' in lower_name or 'docs' in lower_name:
                        resource_type = "documentation"
                    elif 'видео' in lower_name or 'video' in lower_name:
                        resource_type = "video"
                    else:
                        resource_type = "article"
            
            # Find URL
            if 'URL:' in line or 'url:' in line:
                url_start = line.find('http')
                if url_start != -1:
                    url = line[url_start:].strip()
            elif line.startswith('http'):
                url = line.strip()
        
        if resource_name:
            return {
                "topic": topic,
                "resource": resource_name,
                "url": url or "",
                "type": resource_type,
            }
        
        return None
    
    def get_resources_context_for_feedback(self, knowledge_gaps: list[str]) -> str:
        """Получает контекст с ресурсами для FeedbackGenerator.
        
        Args:
            knowledge_gaps: Список тем, где у кандидата пробелы.
            
        Returns:
            Форматированный контекст с рекомендациями.
        """
        resources = self.get_learning_resources(knowledge_gaps, k_per_topic=2)
        
        if not resources:
            return "Рекомендации из базы ресурсов не найдены."
        
        lines = ["## 📚 Рекомендуемые ресурсы из базы знаний:\n"]
        
        current_topic = None
        for res in resources:
            if res["topic"] != current_topic:
                current_topic = res["topic"]
                lines.append(f"\n### {current_topic}:")
            
            type_emoji = {
                "course": "🎓",
                "book": "📖",
                "documentation": "📄",
                "video": "🎬",
                "article": "📝",
            }.get(res.get("type", "article"), "📝")
            
            if res.get("url"):
                lines.append(f"- {type_emoji} **{res['resource']}**")
                lines.append(f"  URL: {res['url']}")
            else:
                lines.append(f"- {type_emoji} **{res['resource']}**")
        
        return "\n".join(lines)
    
    def rebuild_index(self) -> None:
        """Перестраивает индекс (при обновлении knowledge_base)."""
        import shutil
        
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)
        
        self._build_vectorstore()
        print("[RAG] Индекс перестроен")


# Singleton для переиспользования
_rag_instance: Optional[RAGRetriever] = None


def get_rag_retriever() -> RAGRetriever:
    """Получает singleton экземпляр RAG."""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGRetriever()
    return _rag_instance

