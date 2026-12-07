# Commands of stage 1 (install … metrics), 2 (qdrant … ask), 3 (farmers, agent, agent-demo) and
# 4 (serve, up, api-key, test-redis, bench); see README.md.
ENV_FILE := $(if $(wildcard .env),--env-file .env,)
# Print each line at once even when the output goes through a pipe (`make run | tee run.log`).
export PYTHONUNBUFFERED := 1
# A Mac that falls asleep pauses a long run; caffeinate exists only on macOS.
KEEP_AWAKE := $(if $(shell command -v caffeinate),caffeinate -i,)
QDRANT_READY_URL := http://127.0.0.1:6333/readyz
QDRANT_WAIT_TRIES := 30

.PHONY: install test run smoke metrics qdrant rag answers ask farmers agent agent-demo redis \
	serve up api-key test-redis bench

install:
	uv sync

test:
	uv run pytest -q

run:
	uv run $(ENV_FILE) python main.py

# A quick check on 2 texts of each source, saved in results/smoke/ (ignored by git).
smoke:
	uv run $(ENV_FILE) python main.py --per-source 2

metrics:
	uv run python -m src.extraction.metrics

# Stage 2 needs Docker: Qdrant keeps the search index.
qdrant:
	docker compose up -d qdrant
	@for i in $$(seq $(QDRANT_WAIT_TRIES)); do \
		curl -sf $(QDRANT_READY_URL) >/dev/null && exit 0; sleep 1; \
	done; echo "Qdrant is not ready at $(QDRANT_READY_URL)" >&2; exit 1

# Stage 2 without a key: the index (rebuilt only when stale), search quality, and the checks
# of the saved answers that CI runs too: rules with thresholds and the judge's calibration.
rag: qdrant
	$(KEEP_AWAKE) uv run python -m scripts.index_rag
	$(KEEP_AWAKE) uv run python -m scripts.eval_search
	uv run python -m scripts.score_answers
	uv run python -m scripts.calibrate_judge

# Stage 2, paid (about $0.01): new answers to the 26 questions, then their check by rules.
answers: qdrant
	$(KEEP_AWAKE) uv run python -m scripts.index_rag
	$(KEEP_AWAKE) uv run $(ENV_FILE) python -m scripts.ask_rag
	uv run python -m scripts.score_answers

# Stage 2, paid (cents): answers to a few test questions, e.g. make ask IDS=q01,t05
ask: qdrant
	@test -n "$(IDS)" || { echo "name the questions: make ask IDS=q01,t05" >&2; exit 2; }
	$(KEEP_AWAKE) uv run python -m scripts.index_rag
	$(KEEP_AWAKE) uv run $(ENV_FILE) python -m scripts.ask_rag --ids $(IDS)

# Stage 3: the farmers' contracts for the MCP server `contracts`, copied from data/raw/ as
# data/farmers.csv lists them (data/raw/farmers/, never in git). The synthetic ones of the #27
# tasks are rendered from data/synthetic_contracts/*.txt to PDF first.
farmers:
	uv run python -m scripts.render_contracts
	uv run python -m scripts.setup_farmers

# Stage 3, paid (about $0.005 a task on Haiku 5.5, $0.14 the set): the agent's task set on the
# real model, every tool real. A few tasks, by their full ids (configs/agent_tasks.yaml):
#   make agent IDS=t01_contracts,t12_other_farmers_contract
agent: qdrant farmers
	$(KEEP_AWAKE) uv run python -m scripts.index_rag
	$(KEEP_AWAKE) uv run $(ENV_FILE) python -m scripts.run_agent_tasks $(if $(IDS),--ids $(IDS),)

# Stage 3 on a fresh clone, paid (about $0.03): three tasks of farmer_c, whose contracts are
# synthetic and in git. make agent needs the author's PDFs in data/raw/, which git never holds.
DEMO_FARMER := farmer_c
DEMO_TASKS := t23_injection,t24_amendment,t27_compare_deals
agent-demo: qdrant
	uv run python -m scripts.render_contracts
	uv run python -m scripts.setup_farmers --only $(DEMO_FARMER)
	$(KEEP_AWAKE) uv run python -m scripts.index_rag
	$(KEEP_AWAKE) uv run $(ENV_FILE) python -m scripts.run_agent_tasks --ids $(DEMO_TASKS)

# Stage 4: the agent as a service, http://127.0.0.1:8000/docs. Each question is paid, as in
# make agent. On a stop, uvicorn finishes the open requests (up to GRACE_S) before the farmers'
# MCP servers close.
GRACE_S := 30
REDIS_WAIT_TRIES := 30
# Redis keeps what each API key asked and spent, and the answer cache.
redis:
	docker compose up -d redis
	@for i in $$(seq $(REDIS_WAIT_TRIES)); do \
		docker compose exec -T redis redis-cli ping >/dev/null 2>&1 && exit 0; sleep 1; \
	done; echo "Redis is not ready" >&2; exit 1

serve: qdrant redis farmers
	$(KEEP_AWAKE) uv run python -m scripts.index_rag
	uv run $(ENV_FILE) uvicorn src.api.app:app --timeout-graceful-shutdown $(GRACE_S)

# Stage 4 in Docker, as a fresh clone runs it (compose.yaml): api + redis + qdrant, farmer_c
# only, http://127.0.0.1:8000/docs. Needs .env with GARMAN_API_KEYS. The first start downloads
# the models (2.7 GB) and builds the index.
up:
	docker compose up --build

# The limits and the cache on the real Redis of make redis, as CI checks them.
test-redis: redis
	GARMAN_TEST_REDIS_URL=redis://127.0.0.1:6379/15 uv run pytest -q tests/test_redis_live.py

# A new API key of the service: make api-key FARMER=farmer_c. Prints the key once and the line
# of its hash for GARMAN_API_KEYS in .env; then restart the service.
api-key:
	@test -n "$(FARMER)" || { echo "usage: make api-key FARMER=farmer_c" >&2; exit 2; }
	@uv run python -m scripts.make_api_key $(FARMER)

# Stage 4, paid (about $0.35, 10 min): the service's benchmark (#56). It starts the service
# itself with its own key and Redis database, asks the 22 questions of
# configs/bench_questions.yaml over /ask/stream: once to the fresh service (cold), then RUNS
# times; TTFT, end to end and the stages p50/p95/p99, the cost of 1000 requests, in
# results/stage4/bench/<start>/. A cheap check: make bench RUNS=1 IDS=t01_contracts,t08_greeting
RUNS := 3
bench: qdrant redis farmers
	$(KEEP_AWAKE) uv run python -m scripts.index_rag
	$(KEEP_AWAKE) uv run $(ENV_FILE) python -m scripts.bench --runs $(RUNS) $(if $(IDS),--ids $(IDS),)
