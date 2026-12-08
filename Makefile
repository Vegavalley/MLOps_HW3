CONFIG ?= baseline
CONCURRENCY ?= 4
REPEATS ?= 2
CASES ?= data/cases_eval.jsonl,evals/cases_own.jsonl
COMPOSE = docker compose
JUDGE_ATTEMPTS ?= 2
GIT_COMMIT := $(shell git rev-parse --verify HEAD 2>/dev/null || echo unknown)
RUN = $(COMPOSE) run --build --rm -T -e GIT_COMMIT="$(GIT_COMMIT)" -e JUDGE_ATTEMPTS=$(JUDGE_ATTEMPTS) runner

.PHONY: env up health seed test eval rejudge load down clean switch release-check release-demo

.env:
	python3 tools/make_env.py

env: .env

up: .env
	$(COMPOSE) up -d --build --wait postgres nimbus phoenix app

health:
	@$(COMPOSE) exec app python -c "import json,urllib.request; \
	r=urllib.request.urlopen('http://localhost:8080/health?check_llm=true'); print(json.dumps(json.loads(r.read()), indent=2, ensure_ascii=False))"

seed:
	$(COMPOSE) exec app python -m app.seed

test: .env
	$(RUN) sh -c "python tools/validate_data.py && python -m pytest -q tests"


switch: .env
	python3 tools/set_env.py AGENT_CONFIG $(CONFIG)
	$(COMPOSE) up -d --build --wait app

eval: switch
	$(RUN) python -m evals.run_eval --config $(CONFIG) --cases $(CASES) --repeats $(REPEATS) $(EVAL_ARGS)

rejudge:
	@test -n "$(RUN_ID)" || { echo "Укажите RUN_ID"; exit 2; }
	$(RUN) python -m evals.rejudge "results/eval/$(RUN_ID)" $(REJUDGE_ARGS)

load: switch
	$(RUN) python -m evals.load --config $(CONFIG) --concurrency $(CONCURRENCY) $(if $(LEVELS),--levels $(LEVELS),) $(LOAD_ARGS)

release-check: test

down:
	$(COMPOSE) down


clean:
	$(COMPOSE) down -v --remove-orphans


release-demo:
	$(MAKE) switch CONFIG=baseline
	$(RUN) python -m evals.version_demo start
	$(MAKE) switch CONFIG=candidate
	$(RUN) python -m evals.version_demo check
	$(MAKE) switch CONFIG=baseline
	$(RUN) python -m evals.version_demo check
