# AI Dev Assistant

Многоагентный ассистент для разработчика, построенный на LangGraph. Портфолио-проект, демонстрирующий RAG, оркестрацию агентов, работу с инструментами и dependency injection для тестируемости.

## Архитектура

Супервайзор на основе LLM маршрутизирует сообщения пользователя к одному из трёх специализированных агентов:

- **Code Agent** — объясняет, ревьюит и генерирует документацию для кода
- **RAG Agent** — отвечает на вопросы по загруженной документации с указанием источников
- **Notes Agent** — сохраняет и читает заметки через вызов инструментов (`ToolNode`)

Все агенты разделяют единый `AgentState` TypedDict. LLM передаётся через фабричные функции — это позволяет мокировать его в тестах без реальных API-вызовов.

```
User → Supervisor → {Code | RAG | Notes} → [ToolNode] → User
```

### Стек

| Компонент | Технология |
|---|---|
| Оркестрация агентов | LangGraph |
| Цепочки и промпты | LangChain |
| Векторное хранилище | Chroma (локально) |
| LLM | OpenAI GPT-4o |
| Эмбеддинги | OpenAI text-embedding-3-small |
| UI | Streamlit |
| Тесты | pytest |

## Установка

```bash
python -m venv .venv

# Windows CMD
.venv\Scripts\activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
cp .env.example .env
# Заполни OPENAI_API_KEY в файле .env
```

## Загрузка документации для RAG

```bash
python scripts/ingest_docs.py путь/к/документам
```

Поддерживаются `.md` файлы. Можно загружать документацию фреймворков, README проектов, спецификации.

## Запуск

```bash
streamlit run app.py
```

## Тесты

```bash
python -m pytest -v
```

Все тесты работают с мокированными LLM — API-ключ не нужен.

## Примеры использования

**Объяснение кода:**
```
explain:
def merge_sort(arr):
    if len(arr) <= 1: return arr
    mid = len(arr) // 2
    return merge(merge_sort(arr[:mid]), merge_sort(arr[mid:]))
```

**Ревью:**
```
review this function for security issues: <код>
```

**Поиск по документации:**
```
как настроить middleware в этом фреймворке?
```

**Заметки:**
```
запомни: порт redis в этом проекте — 6380
```

## Структура проекта

```
src/
├── state.py           # AgentState TypedDict + RouterDecision
├── graph.py           # Сборка LangGraph-графа
├── agents/
│   ├── supervisor.py  # Маршрутизатор на основе LLM
│   ├── code_agent.py
│   ├── rag_agent.py
│   └── notes_agent.py
├── tools/
│   ├── file_reader.py
│   ├── notes_manager.py
│   └── vector_search.py
└── rag/
    ├── ingest.py      # Загрузка документов в Chroma
    └── retriever.py
tests/
├── unit/              # Изолированные тесты каждого компонента
├── integration/       # RAG pipeline
└── e2e/               # Полный прогон через граф
```
