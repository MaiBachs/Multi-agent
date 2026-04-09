# Agentverse Local Multi-Agent System

A **production-grade, locally-run multi-agent system** built on Google's Agentverse architecture. Runs fully offline — no cloud required.

## Architecture

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                     SUMMONER (Orchestrator)                      │
│  • Delegates via A2A-style Messages                             │
│  • Never executes business logic                                │
│  • Discovers agents via AgentCard capability matching           │
└────────────┬─────────────────────────────────────────────┬──────┘
             │ Plan (Sequential / Parallel / Loop)         │
             ▼                                             ▼
    ┌────────────────────────────────────────────────────────────┐
    │                   FAMILIARS (Specialist Agents)             │
    │  PlannerAgent  │ SummarizerAgent  │ ExtractorAgent         │
    │  MemoryAgent   │ MergerAgent                               │
    └────────────────────┬───────────────────────────────────────┘
                         │
             ┌───────────┼───────────┐
             ▼           ▼           ▼
     ┌──────────┐ ┌──────────┐ ┌──────────┐
     │ FileTool │ │ HTTP API │ │ DB Tool  │   ← MCP Tool Servers
     │ :8001    │ │ :8002    │ │ :8003    │
     └──────────┘ └──────────┘ └──────────┘
```

## Four Roles Implemented

| Role | Agentverse Class | What's Built |
|------|-----------------|--------------|
| **Architect** | Summoner | Orchestrator, A2A contracts, workflows, plugin system |
| **Developer** | Shadowblade | All 5 agents, hooks, structured output, RAG integration |
| **Data Engineer** | Scholar | Chunking, embedding, vector search, long/short-term memory |
| **DevOps/SRE** | Guardian | Prometheus metrics, distributed tracing, health checks, Docker |

## Quick Start

### 1. Setup

```bash
cd "E:\Multi Agent"
python -m venv .venv
.venv\Scripts\activate                 # Windows
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 2. Run the Demo

```bash
python main.py
```

### 3. Custom Task

```bash
python main.py --task "Analyze this document and extract key risks: ..."
python main.py --task "Your task" --skip-planning --log-format json
```

### 4. Switch LLM (Zero Code Changes)

Edit `config/config.yaml`:
```yaml
llm:
  provider: claude    # gemini | claude | ollama
```

### 5. Run with Docker Compose

```bash
docker compose up --build
```

## Project Structure

```
Multi Agent/
├── agents/
│   ├── base.py          # BaseAgent (hooks, RAG, trace IDs)
│   ├── familiars.py     # PlannerAgent, SummarizerAgent, ExtractorAgent, MemoryAgent, MergerAgent
│   └── summoner.py      # Orchestrator (never executes business logic)
├── core/
│   ├── message.py       # A2A contracts: AgentCard, Message, AgentResult, Plan
│   ├── registry.py      # Service discovery (capability-based)
│   ├── plugin.py        # CooldownPlugin, LoggingPlugin, RetryPlugin
│   ├── runtime.py       # Plugin pipeline execution engine
│   └── observability.py # Prometheus metrics, distributed tracing, structured logging
├── llm/
│   ├── base.py          # LLMProvider abstract interface
│   ├── gemini_provider.py
│   ├── claude_provider.py
│   ├── ollama_provider.py
│   └── factory.py       # create_provider() from config
├── memory/
│   ├── short_term.py    # Sliding-window session memory
│   ├── long_term.py     # JSON-backed persistent store + RAG pipeline (chunking, embedding, cosine search)
│   └── embeddings.py    # EmbeddingProvider (Gemini text-embedding-004 + hash fallback)
├── workflows/
│   └── engines.py       # SequentialWorkflow, ParallelWorkflow, LoopWorkflow
├── tools/
│   ├── file_tool.py     # MCP: sandboxed file operations (port 8001)
│   ├── http_api_tool.py # MCP: HTTP API proxy with allowlisting (port 8002)
│   └── db_tool.py       # MCP: SQLite database server (port 8003)
├── config/
│   ├── config.yaml      # Central configuration
│   └── loader.py        # YAML + .env loader
├── main.py              # Entry point
├── Dockerfile           # Production container image
├── docker-compose.yaml  # Full stack local orchestration
└── requirements.txt
```

## Workflow Patterns

| Pattern | When to Use | Example |
|---------|-------------|---------|
| **Sequential** | Tasks with data dependencies | Plan → Validate → Execute → Log |
| **Parallel** | Independent tasks | Summarize + Extract (simultaneously) |
| **Loop** | Iterative refinement | Improve quality until threshold met |

## Plugin System (Interceptor Pattern)

Plugins intercept **every** agent invocation without modifying agent code:

```python
# CooldownPlugin — blocks agents invoked too frequently
# LoggingPlugin  — structured JSON audit log for every call
# RetryPlugin    — exponential backoff on failures
summoner = Summoner(agents=agents, plugins=[LoggingPlugin(), CooldownPlugin(), RetryPlugin()])
```

## RAG Pipeline (Scholar Pattern)

```python
# Ingest a document into the knowledge base
await kb.add_document("doc-1", article_text, embedder.embed, strategy="sentence")

# Agents automatically retrieve relevant context before generating
results = await kb.search("What are the key risks?", embedder.embed, top_k=3)
context = kb.build_rag_context(results, min_score=0.3)
```

## Observability (SRE Pattern)

```python
from core.observability import metrics, tracer, setup_logging

# Prometheus metrics
metrics.counter("agent_requests_total").inc()
metrics.histogram("agent_duration_seconds").observe(0.42)

# Distributed tracing (mirrors Cloud Trace)
with tracer.span("summarize_task", trace_id=trace_id) as span:
    span.add_event("started", input_length=len(text))
    result = await agent.run(message)

# Structured JSON logging
setup_logging(level="INFO", format_type="json")
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `GEMINI_API_KEY` | Google AI Studio API key |
| `ANTHROPIC_API_KEY` | Anthropic Claude API key |
| `OLLAMA_BASE_URL` | Ollama server URL (default: http://localhost:11434) |

## License

MIT
