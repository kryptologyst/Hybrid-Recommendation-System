# Hybrid Recommendation System

A production-ready hybrid recommendation system that combines collaborative filtering and content-based filtering approaches. This system demonstrates best practices in recommendation system development with clean code, comprehensive evaluation, and interactive demos.

## Features

- **Multiple Recommendation Approaches**: Collaborative filtering (user-based, item-based), content-based filtering (TF-IDF, categorical), and hybrid methods
- **Comprehensive Evaluation**: Precision@K, Recall@K, NDCG@K, MAP@K, Hit Rate@K, Coverage, Diversity, and Novelty metrics
- **Interactive Demo**: Streamlit-based web interface for exploring recommendations
- **Production-Ready Code**: Type hints, docstrings, logging, configuration management, and unit tests
- **Reproducible Results**: Deterministic seeding and proper train/test splits

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Hybrid-Recommendation-System.git
cd Hybrid-Recommendation-System
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Basic Usage

Run the complete recommendation pipeline:

```bash
python main.py
```

Launch the interactive demo:

```bash
streamlit run demo.py
```

## Project Structure

```
hybrid-recommendation-system/
├── src/
│   ├── data/
│   │   ├── loader.py          # Data loading and generation
│   │   └── preprocessing.py  # Feature processing and negative sampling
│   ├── models/
│   │   ├── base.py           # Base classes and interfaces
│   │   ├── collaborative.py  # Collaborative filtering models
│   │   ├── content_based.py  # Content-based filtering models
│   │   └── hybrid.py        # Hybrid recommendation models
│   └── evaluation/
│       └── metrics.py        # Evaluation metrics and utilities
├── configs/
│   └── default.yaml          # Configuration file
├── tests/
│   └── test_models.py        # Unit tests
├── data/                     # Data directory (auto-generated)
├── main.py                   # Main application
├── demo.py                   # Streamlit demo
├── requirements.txt          # Python dependencies
├── pyproject.toml           # Project configuration
└── README.md                # This file
```

## Models

### Collaborative Filtering
- **Popularity Recommender**: Recommends most popular items
- **User-Based CF**: Uses user similarity for recommendations
- **Item-Based CF**: Uses item similarity for recommendations

### Content-Based Filtering
- **TF-IDF Recommender**: Uses text descriptions for recommendations
- **Category-Based Recommender**: Uses categorical features for recommendations

### Hybrid Models
- **Weighted Hybrid**: Combines collaborative and content-based scores
- **Switching Hybrid**: Chooses model based on user/item characteristics
- **Cascade Hybrid**: Filters then ranks using different models

## Data Format

The system expects the following data files:

### interactions.csv
```csv
user_id,item_id,rating,timestamp,weight
user_001,item_001,4,2023-01-01 10:00:00,1.0
user_001,item_002,5,2023-01-02 11:00:00,1.0
```

### items.csv
```csv
item_id,title,category,genre,description,year,rating
item_001,Movie Title,Action,Adventure,Action movie description,2023,4.2
item_002,Another Movie,Comedy,Romance,Comedy movie description,2023,3.8
```

### users.csv (optional)
```csv
user_id,age,gender,preferred_category
user_001,25,M,Action
user_002,30,F,Comedy
```

## Configuration

The system can be configured using YAML files. See `configs/default.yaml` for available options:

```yaml
# Data settings
data_dir: "data"
n_users: 1000
n_items: 500
n_interactions: 10000

# Model configurations
models:
  user_cf:
    enabled: true
    n_neighbors: 50
  
  weighted_hybrid:
    enabled: true
    alpha: 0.5
```

## Evaluation Metrics

The system provides comprehensive evaluation metrics:

- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **NDCG@K**: Normalized Discounted Cumulative Gain
- **MAP@K**: Mean Average Precision
- **Hit Rate@K**: Fraction of users with at least one relevant recommendation
- **Coverage**: Fraction of items that can be recommended
- **Diversity**: Average pairwise distance between recommended items
- **Novelty**: Average negative log popularity of recommended items

## Interactive Demo

The Streamlit demo provides:

1. **System Overview**: Model information and dataset statistics
2. **User Recommendations**: Get personalized recommendations for any user
3. **Item Similarity**: Find items similar to a given item
4. **Model Comparison**: Compare performance across different models
5. **Data Analysis**: Explore dataset characteristics and distributions

## Development

### Running Tests

```bash
pytest tests/
```

### Code Quality

The project uses:
- **Black** for code formatting
- **Ruff** for linting
- **MyPy** for type checking

```bash
black src/ tests/
ruff check src/ tests/
mypy src/
```

### Adding New Models

1. Create a new model class inheriting from `BaseRecommender`
2. Implement the required methods: `fit`, `predict`, `recommend`
3. Add the model to the configuration file
4. Update the model initialization in `main.py`

## API Reference

### HybridRecommendationSystem

Main class for the recommendation system.

```python
from main import HybridRecommendationSystem

# Initialize system
system = HybridRecommendationSystem()

# Run full pipeline
results = system.run_full_pipeline()

# Get recommendations
recommendations = system.get_recommendations('user_001', 'weighted_hybrid', 10)

# Get similar items
similar_items = system.get_similar_items('item_001', 'tfidf', 5)
```

### DataLoader

Handles data loading and generation.

```python
from src.data.loader import DataLoader

loader = DataLoader('data')
loader.generate_synthetic_data(n_users=1000, n_items=500)
interactions_df, items_df, users_df = loader.load_data()
```

### RecommendationMetrics

Computes evaluation metrics.

```python
from src.evaluation.metrics import RecommendationMetrics

metrics = RecommendationMetrics()
precision = metrics.precision_at_k(recommendations, relevant_items, k=10)
```

## Performance

The system is designed for efficiency and scalability:

- **Vectorized Operations**: Uses NumPy and Pandas for fast computations
- **Caching**: Streamlit demo caches model loading
- **Memory Efficient**: Processes data in chunks when possible
- **Configurable**: Adjust model parameters for different use cases

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Acknowledgments

- Built with modern Python libraries: scikit-learn, pandas, numpy, streamlit
- Inspired by best practices in recommendation system development
- Designed for educational and research purposes
# Hybrid-Recommendation-System
