# Knowledge Graph Extraction: Prompt Effectiveness Analysis

A Python framework for evaluating prompt effectiveness in knowledge graph extraction using ground truth validation and factual accuracy metrics.

## Overview

This project systematically evaluates different prompt designs for extracting structured knowledge graphs from unstructured business text. Rather than just checking format compliance, it validates factual accuracy by comparing AI outputs against manually verified ground truth data.

## Features

- **Ground Truth Evaluation**: Compares AI outputs against manually verified facts
- **Precision/Recall/F1-Score Metrics**: Measures factual accuracy, not just format compliance
- **Multi-Prompt Analysis**: Tests 4 different extraction approaches
- **Statistical Analysis**: Identifies which prompt patterns work best
- **Comprehensive Reporting**: Generates detailed effectiveness reports

## Getting Started

### Prerequisites
- Python 3.8+
- OpenRouter API key ([Get one here](https://openrouter.ai/))

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd <repo-name>

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add: OPENROUTER_API_KEY=your_key_here
```

### Quick Start

```bash
# Run complete evaluation pipeline
python main.py

# Or run individual steps
python main.py --experiment    # Run experiments only
python main.py --analyze       # Run analysis only
```

## How It Works

The system tests 4 different prompt types for knowledge graph extraction:

### 1. Entity Extraction
Identifies and extracts business entities:
- **Types**: Person, Company, Financial Instrument, Location, Industry, Event
- **Validation**: Matches against known entities in sample texts

### 2. Relationship Extraction  
Maps connections between entities:
- **Types**: Founder_of, Works_at, Invested_in, Located_in, Acquired
- **Validation**: Verifies correct relationship types and connections

### 3. Dimension Extraction
Quantifies business metrics:
- **Types**: Burn rate, revenue, headcount, valuation, runway
- **Validation**: Checks numerical accuracy with 5% tolerance

### 4. Intent Extraction
Parses query structure:
- **Components**: Entity mentions, relationship paths, metric filters
- **Validation**: Ensures proper component extraction

## Evaluation Methodology

### Ground Truth Approach
- **Manual Verification**: Each sample has verified expected facts
- **Semantic Matching**: Text similarity with configurable threshold
- **Numerical Tolerance**: Handles minor variations in financial values
- **F1-Score Calculation**: Combines precision and recall metrics

### Sample Data
The system includes three diverse business intelligence texts:
- **AI Startup Funding** - Series B funding round analysis
- **Quantum Computing Acquisition** - M&A transaction details
- **European Fintech** - Series A funding in regulated market

Each sample contains rich entity relationships, financial metrics, and temporal information for comprehensive evaluation.

## Results and Analysis

### Typical Output
```
Prompt Effectiveness Rankings:
1. Entity Extraction: 80.7% F1-Score (Excellent)
2. Relationship Extraction: 74.8% F1-Score (Good)
3. Dimension Extraction: 42.0% F1-Score (Fair)
4. Intent Extraction: 0.0% F1-Score (Poor)
```

### Key Insights
- Identifies which prompt patterns extract facts most accurately
- Highlights areas where prompt engineering improvements are needed
- Provides statistical evidence for prompt design decisions
- Offers actionable recommendations for optimization

## Project Structure

```
├── src/
│   ├── experiment_runner.py       # Orchestrates API experiments
│   ├── ground_truth_evaluator.py  # Factual accuracy validation
│   ├── prompt_effectiveness_analyzer.py  # Statistical analysis
│   ├── prompt_report_generator.py # Report generation
│   ├── openrouter_client.py       # Multi-provider API client
│   ├── prompt_loader.py           # Prompt management
│   └── data_manager.py            # Data handling utilities
├── prompts/
│   ├── entity_extraction.prompt
│   ├── relationship_extraction.prompt  
│   ├── dimension_extraction.prompt
│   └── intent_extraction.prompt
├── data/
│   ├── ground_truth.json          # Expected facts for validation
│   ├── sample-1.txt               # Business text samples
│   ├── sample-2.txt
│   └── sample-3.txt
├── results/                       # Generated during execution
│   ├── experiment-*.json          # Raw API responses
│   ├── *-prompt-analysis.json     # Detailed analysis data
│   └── *-prompt-report.md         # Main effectiveness report
├── main.py                        # Pipeline orchestration
├── requirements.txt               # Python dependencies
└── .env                          # API configuration
```

## Customization

### Adding New Prompts
1. Create a new `.prompt` file in the `prompts/` directory
2. Update ground truth data in `data/ground_truth.json`
3. Run experiments to test effectiveness

### Modifying Evaluation Criteria
- Edit `src/ground_truth_evaluator.py` to adjust matching thresholds
- Customize scoring weights for different criteria
- Add new validation rules for specific domains

### Using Different Data
- Replace sample texts in the `data/` directory
- Update `ground_truth.json` with expected facts
- Ensure consistent entity types and relationships

## Technical Details

### API Integration
- Uses OpenRouter for unified access to multiple AI providers
- Supports rate limiting and error handling
- Configurable model selection and parameters

### Statistical Analysis
- Calculates precision, recall, and F1-scores
- Provides confidence intervals and significance testing
- Generates comparative effectiveness rankings

### Output Formats
- **JSON**: Detailed analysis data for programmatic access
- **Markdown**: Human-readable reports with visualizations
- **Statistical summaries**: Key metrics and insights

## Dependencies

```
requests>=2.31.0
python-dotenv>=1.0.0
tqdm>=4.66.0
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{kg_prompt_analysis,
  title={Knowledge Graph Extraction: Prompt Effectiveness Analysis},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/your-repo-name}
}
```

---

**Note**: This framework demonstrates systematic prompt engineering methodology with quantitative evaluation using ground truth validation, providing evidence-based insights for knowledge graph extraction tasks.