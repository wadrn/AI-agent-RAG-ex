.DEFAULT_GOAL := help
SHELL := /bin/sh

PYTHON ?= $(shell command -v python3.12 2>/dev/null || command -v python3)
VENV   := backend/.venv
RAG    := $(VENV)/bin/rag

.PHONY: help setup ingest dev stop backend frontend test eval status ask samples diagrams

help: ## 列出所有命令
	@printf '%-16s %s\n' \
		'make setup' '创建虚拟环境并安装前后端依赖' \
		'make ingest' '解析并索引 data/docs 下的文档（PDF / Markdown / TXT）' \
		'make dev' '同时启动后端 (8000) 和前端 (5173)' \
		'make stop' '停止后台运行的 make dev' \
		'make test' '运行后端 pytest 和前端类型检查、vitest' \
		'make eval' '用 eval/questions.jsonl 评测检索：hit-rate@5 与拒答正确率' \
		'make status' '查看当前配置与索引状态' \
		'make ask q=问题' '在命令行问一个问题' \
		'make samples' '重新生成示例 PDF（data/docs/product-specs.pdf）' \
		'make diagrams' '重新渲染 docs/diagrams 下的流程图'

setup: ## 安装依赖
	test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install -q --upgrade pip
	$(VENV)/bin/pip install -e "backend[dev]"
	cd frontend && npm install

ingest: ## 建立或更新索引
	$(RAG) ingest

dev: ## 同时启动前后端
	@$(MAKE) --no-print-directory backend & \
	$(MAKE) --no-print-directory frontend & \
	wait

backend:
	cd backend && .venv/bin/uvicorn app.main:app --port 8000 --reload

frontend:
	cd frontend && npm run dev -- --port 5173

stop: ## 停止后台运行的 make dev
	lsof -ti:8000 -ti:5173 -sTCP:LISTEN | xargs kill 2>/dev/null || true
	pkill -f "[u]vicorn app.main:app" 2>/dev/null || true
	pkill -f "[v]ite --port 5173" 2>/dev/null || true

test: ## 运行测试
	cd backend && .venv/bin/python -m pytest -q
	cd frontend && npm run test

eval: ## 评测检索质量
	$(RAG) eval

status: ## 查看配置与索引
	$(RAG) status

ask: ## 在命令行提问
	$(RAG) ask "$(q)"

samples: ## 重新生成示例 PDF
	$(VENV)/bin/python scripts/make_sample_pdf.py

diagrams: ## 重新渲染流程图
	@for f in docs/diagrams/*.mmd; do \
		PUPPETEER_SKIP_DOWNLOAD=1 npx -y @mermaid-js/mermaid-cli -i "$$f" -o "$${f%.mmd}.png" -s 2 -b white -p docs/diagrams/puppeteer.json; \
	done
