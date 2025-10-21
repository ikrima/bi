# Quick Start Guide

Get up and running with the Real Estate AI Framework in 10 minutes.

## Prerequisites

- Python 3.9+
- Docker and Docker Compose
- OpenAI API key (for embeddings and GPT-4)
- Anthropic API key (for Claude document analysis)

## Installation

1. **Clone and navigate to the project**
```bash
cd real-estate-ai
```

2. **Install dependencies**
```bash
make install
```

3. **Configure environment**
```bash
# Edit .env file with your API keys
vi .env

# Add your keys:
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

4. **Start services**
```bash
make dev
```

## Running Your First Examples

### 1. Document Automation (CPA Use Case)

Test the document classification and extraction:

```bash
python examples/document_automation_demo.py
```

This will:
- Upload a sample W2 document
- Automatically classify it
- Extract structured data (wages, taxes, etc.)
- Validate completeness

**Expected Output:**
```
Document classified as: W2
Confidence: 0.95
Extracted data:
  - Employer: Acme Corporation
  - Wages: $95,000.00
  - Federal tax withheld: $15,200.00
```

### 2. Agent Performance Analysis

Analyze real estate agent performance:

```bash
python examples/agent_analysis_demo.py
```

This will:
- Calculate agent performance metrics
- Compare against market averages
- Generate competitive insights
- Identify strengths and opportunities

**Expected Output:**
```
Agent Performance Report:
  Total Sales: 24 properties
  Total Volume: $18.5M
  Average Days on Market: 12 days (Top 10%)
  Closing Rate: 78% (Top 20%)

Strengths:
  - Sells 85% faster than market average
  - Excellent 78% closing rate

Opportunities:
  - Increase market share through expanded marketing
```

### 3. Natural Language Property Search

Search properties using natural language:

```bash
python examples/property_search_demo.py
```

This will:
- Index sample properties with embeddings
- Search using natural language
- Rank results by relevance
- Generate match explanations

**Expected Output:**
```
Search: "Family home near good schools under 600k"

Results:
1. 123 Main St, San Francisco
   Match Score: 0.92
   Explanation: This 3BR/2BA home is located near Lincoln High
   School (9/10 rating) and priced at $585k, meeting your budget.

2. 456 Oak Ave, San Francisco
   Match Score: 0.87
   ...
```

## API Usage

Each system exposes a REST API:

### Document Automation API (Port 8001)

```bash
# Upload and process document
curl -X POST "http://localhost:8001/api/documents/upload" \
  -F "file=@/path/to/document.pdf" \
  -F "client_id=client_001"

# Create workflow
curl -X POST "http://localhost:8001/api/workflows" \
  -H "Content-Type: application/json" \
  -d '{"client_id": "client_001", "tax_year": 2024}'

# Check workflow status
curl "http://localhost:8001/api/workflows/{workflow_id}"
```

### Agent Analysis API (Port 8002)

```bash
# Get agent metrics
curl "http://localhost:8002/api/agents/{agent_id}/metrics"

# Get competitive analysis
curl "http://localhost:8002/api/agents/{agent_id}/competitive-analysis"

# Compare multiple agents
curl "http://localhost:8002/api/agents/compare?agent_ids=agent1,agent2,agent3"
```

### Property Search API (Port 8003)

```bash
# Search properties
curl -X POST "http://localhost:8003/api/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "3 bedroom house near schools under 500k",
    "max_results": 10
  }'

# Get recommendations
curl "http://localhost:8003/api/properties/{property_id}/recommendations"
```

## Understanding the Architecture

### Document Automation Flow
```
Upload → OCR → Classify → Extract → Validate → Workflow
```

1. **Upload**: User uploads document
2. **OCR**: Extract text from PDF/image
3. **Classify**: LLM identifies document type
4. **Extract**: LLM extracts structured data
5. **Validate**: Check for completeness/errors
6. **Workflow**: Track collection progress

### Agent Analysis Flow
```
Scrape → Store → Calculate → Compare → Insights
```

1. **Scrape**: Collect public listing data
2. **Store**: Save to database
3. **Calculate**: Compute performance metrics
4. **Compare**: Benchmark against market
5. **Insights**: Generate recommendations

### Property Search Flow
```
Index → Embed → Query → Rank → Explain
```

1. **Index**: Add properties to search index
2. **Embed**: Generate vector embeddings
3. **Query**: Convert NL query to embedding
4. **Rank**: Find similar properties (cosine similarity)
5. **Explain**: LLM explains why properties match

## Next Steps

1. **Customize document types**: Edit `document-automation/models.py` to add custom document types
2. **Add data sources**: Implement scrapers in `agent-analysis/scrapers/`
3. **Enhance search**: Add custom filters and ranking signals
4. **Build UI**: Create frontend dashboard using the APIs
5. **Deploy**: Use Docker Compose for production deployment

## Troubleshooting

### LLM API Errors
- Check that API keys are set correctly in `.env`
- Verify you have credits/quota available
- Test with `curl` to isolate API vs code issues

### Database Connection Issues
- Ensure PostgreSQL is running: `docker-compose ps`
- Check connection string in `.env`
- Reset database: `make db-reset`

### Import Errors
- Make sure you're running from project root
- Set PYTHONPATH: `export PYTHONPATH=.`
- Reinstall dependencies: `make install`

## Resources

- [Full Documentation](../README.md)
- [API Reference](API_REFERENCE.md)
- [Architecture Guide](ARCHITECTURE.md)
- [Development Guide](DEVELOPMENT.md)

## Getting Help

- Check existing examples in `examples/`
- Review test files for usage patterns
- Open an issue on GitHub
- Contact: [your-email]
