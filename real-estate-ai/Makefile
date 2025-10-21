.PHONY: help install dev test clean docs

help:
	@echo "Real Estate AI Framework - Available Commands"
	@echo ""
	@echo "  make install      - Install all dependencies"
	@echo "  make dev          - Start development environment"
	@echo "  make test         - Run tests"
	@echo "  make clean        - Clean up generated files"
	@echo "  make docs         - Generate documentation"
	@echo "  make demo         - Run demo examples"
	@echo ""

install:
	@echo "Installing Python dependencies..."
	pip install -r backend/requirements.txt
	@echo "Setting up environment..."
	cp .env.example .env
	@echo "Creating data directories..."
	mkdir -p data/documents data/exports
	@echo "Installation complete!"
	@echo ""
	@echo "Next steps:"
	@echo "1. Edit .env file with your API keys"
	@echo "2. Run 'make dev' to start services"

dev:
	@echo "Starting development environment..."
	docker-compose up -d postgres redis
	@echo "Waiting for services to be ready..."
	sleep 5
	@echo "Services started!"
	@echo ""
	@echo "Available services:"
	@echo "  - PostgreSQL: localhost:5432"
	@echo "  - Redis: localhost:6379"
	@echo ""
	@echo "To run individual services:"
	@echo "  python -m backend.document-automation.api"
	@echo "  python -m backend.agent-analysis.api"
	@echo "  python -m backend.property-search.api"

dev-all:
	@echo "Starting all services with Docker Compose..."
	docker-compose up

stop:
	@echo "Stopping all services..."
	docker-compose down

test:
	@echo "Running tests..."
	PYTHONPATH=. pytest backend/ -v

clean:
	@echo "Cleaning up..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
	@echo "Clean complete!"

demo:
	@echo "Running demo examples..."
	python examples/document_automation_demo.py
	python examples/agent_analysis_demo.py
	python examples/property_search_demo.py

format:
	@echo "Formatting code..."
	black backend/
	isort backend/

lint:
	@echo "Linting code..."
	flake8 backend/
	mypy backend/

shell:
	@echo "Starting Python shell with imports..."
	PYTHONPATH=. python

db-init:
	@echo "Initializing database..."
	docker-compose up -d postgres
	sleep 3
	PYTHONPATH=. python scripts/init_db.py

db-reset:
	@echo "Resetting database..."
	docker-compose down -v
	docker-compose up -d postgres
	sleep 3
	PYTHONPATH=. python scripts/init_db.py
