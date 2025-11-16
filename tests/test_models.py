"""Unit tests for the hybrid recommendation system."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch

from src.data.loader import DataLoader
from src.data.preprocessing import FeatureProcessor, NegativeSampler
from src.models.collaborative import UserBasedCF, ItemBasedCF, PopularityRecommender
from src.models.content_based import TFIDFRecommender, CategoryBasedRecommender
from src.models.hybrid import WeightedHybridRecommender
from src.evaluation.metrics import RecommendationMetrics, ModelEvaluator


class TestDataLoader:
    """Test cases for DataLoader class."""
    
    def test_init(self):
        """Test DataLoader initialization."""
        loader = DataLoader()
        assert loader.data_dir == Path("data")
        assert loader.interactions_df is None
        assert loader.items_df is None
        assert loader.users_df is None
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        loader = DataLoader()
        loader.generate_synthetic_data(n_users=10, n_items=5, n_interactions=50)
        
        assert loader.interactions_df is not None
        assert loader.items_df is not None
        assert loader.users_df is not None
        
        assert len(loader.interactions_df) == 50
        assert len(loader.items_df) == 5
        assert len(loader.users_df) == 10
        
        # Check required columns
        assert 'user_id' in loader.interactions_df.columns
        assert 'item_id' in loader.interactions_df.columns
        assert 'rating' in loader.interactions_df.columns
        assert 'timestamp' in loader.interactions_df.columns
    
    def test_create_train_test_split(self):
        """Test train/test split creation."""
        loader = DataLoader()
        loader.generate_synthetic_data(n_users=10, n_items=5, n_interactions=100)
        
        train_df, test_df = loader.create_train_test_split(test_size=0.2)
        
        assert len(train_df) + len(test_df) == len(loader.interactions_df)
        assert len(test_df) / len(loader.interactions_df) == pytest.approx(0.2, rel=0.1)
    
    def test_get_user_item_matrix(self):
        """Test user-item matrix creation."""
        loader = DataLoader()
        loader.generate_synthetic_data(n_users=5, n_items=3, n_interactions=20)
        
        matrix, user_ids, item_ids = loader.get_user_item_matrix()
        
        assert matrix.shape == (5, 3)
        assert len(user_ids) == 5
        assert len(item_ids) == 3


class TestFeatureProcessor:
    """Test cases for FeatureProcessor class."""
    
    def test_init(self):
        """Test FeatureProcessor initialization."""
        processor = FeatureProcessor()
        assert processor.tfidf_vectorizer is None
        assert processor.scaler is None
        assert processor.category_encoder is None
    
    def test_extract_text_features(self):
        """Test text feature extraction."""
        processor = FeatureProcessor()
        texts = ["Action movie", "Romantic comedy", "Drama film"]
        
        features = processor.extract_text_features(texts)
        
        assert features.shape[0] == 3
        assert features.shape[1] > 0
        assert isinstance(features, np.ndarray)
    
    def test_extract_categorical_features(self):
        """Test categorical feature extraction."""
        processor = FeatureProcessor()
        categories = ["Action", "Comedy", "Drama", "Action"]
        
        features = processor.extract_categorical_features(categories)
        
        assert features.shape == (4, 3)  # 4 items, 3 unique categories
        assert np.all(np.sum(features, axis=1) == 1)  # One-hot encoding
    
    def test_extract_numerical_features(self):
        """Test numerical feature extraction."""
        processor = FeatureProcessor()
        df = pd.DataFrame({
            'rating': [4.5, 3.2, 4.8],
            'year': [2020, 2019, 2021]
        })
        
        features = processor.extract_numerical_features(df, ['rating', 'year'])
        
        assert features.shape == (3, 2)
        assert np.allclose(np.mean(features, axis=0), 0)  # Standardized


class TestNegativeSampler:
    """Test cases for NegativeSampler class."""
    
    def test_init(self):
        """Test NegativeSampler initialization."""
        sampler = NegativeSampler(random_state=42)
        assert sampler.random_state == 42
    
    def test_sample_negatives(self):
        """Test negative sampling."""
        sampler = NegativeSampler(random_state=42)
        
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2'],
            'item_id': ['item1', 'item2', 'item1'],
            'rating': [4, 5, 3],
            'timestamp': pd.date_range('2023-01-01', periods=3),
            'weight': [1.0, 1.0, 1.0]
        })
        
        negative_df = sampler.sample_negatives(interactions_df, n_negatives=1)
        
        assert len(negative_df) > 0
        assert all(negative_df['rating'] == 0)
        assert all(negative_df['weight'] == 0.0)


class TestCollaborativeModels:
    """Test cases for collaborative filtering models."""
    
    def test_popularity_recommender(self):
        """Test PopularityRecommender."""
        model = PopularityRecommender()
        
        # Create test data
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2', 'user2'],
            'item_id': ['item1', 'item2', 'item1', 'item3'],
            'rating': [4, 5, 3, 4],
            'timestamp': pd.date_range('2023-01-01', periods=4),
            'weight': [1.0, 1.0, 1.0, 1.0]
        })
        
        model.fit(interactions_df)
        assert model.is_fitted
        
        recommendations = model.recommend('user1', n_recommendations=2)
        assert len(recommendations) <= 2
        assert all(isinstance(rec, tuple) and len(rec) == 2 for rec in recommendations)
    
    def test_user_based_cf(self):
        """Test UserBasedCF."""
        model = UserBasedCF(n_neighbors=2)
        
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2', 'user2', 'user3'],
            'item_id': ['item1', 'item2', 'item1', 'item3', 'item2'],
            'rating': [4, 5, 3, 4, 5],
            'timestamp': pd.date_range('2023-01-01', periods=5),
            'weight': [1.0] * 5
        })
        
        model.fit(interactions_df)
        assert model.is_fitted
        
        predictions = model.predict(['user1'], ['item3'])
        assert len(predictions) == 1
        assert isinstance(predictions[0], (int, float))


class TestContentBasedModels:
    """Test cases for content-based models."""
    
    def test_tfidf_recommender(self):
        """Test TFIDFRecommender."""
        model = TFIDFRecommender(max_features=10)
        
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user2'],
            'item_id': ['item1', 'item2'],
            'rating': [4, 5],
            'timestamp': pd.date_range('2023-01-01', periods=2),
            'weight': [1.0, 1.0]
        })
        
        items_df = pd.DataFrame({
            'item_id': ['item1', 'item2'],
            'description': ['Action movie', 'Romantic comedy']
        })
        
        model.fit(interactions_df, items_df)
        assert model.is_fitted
        
        recommendations = model.recommend('user1', n_recommendations=1)
        assert len(recommendations) <= 1
    
    def test_category_recommender(self):
        """Test CategoryBasedRecommender."""
        model = CategoryBasedRecommender()
        
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user2'],
            'item_id': ['item1', 'item2'],
            'rating': [4, 5],
            'timestamp': pd.date_range('2023-01-01', periods=2),
            'weight': [1.0, 1.0]
        })
        
        items_df = pd.DataFrame({
            'item_id': ['item1', 'item2'],
            'category': ['Action', 'Comedy']
        })
        
        model.fit(interactions_df, items_df)
        assert model.is_fitted


class TestHybridModels:
    """Test cases for hybrid models."""
    
    def test_weighted_hybrid_recommender(self):
        """Test WeightedHybridRecommender."""
        model = WeightedHybridRecommender(alpha=0.5)
        
        interactions_df = pd.DataFrame({
            'user_id': ['user1', 'user1', 'user2', 'user2'],
            'item_id': ['item1', 'item2', 'item1', 'item3'],
            'rating': [4, 5, 3, 4],
            'timestamp': pd.date_range('2023-01-01', periods=4),
            'weight': [1.0] * 4
        })
        
        items_df = pd.DataFrame({
            'item_id': ['item1', 'item2', 'item3'],
            'description': ['Action movie', 'Romantic comedy', 'Drama film']
        })
        
        model.fit(interactions_df, items_df)
        assert model.is_fitted
        
        recommendations = model.recommend('user1', n_recommendations=2)
        assert len(recommendations) <= 2


class TestRecommendationMetrics:
    """Test cases for RecommendationMetrics class."""
    
    def test_init(self):
        """Test RecommendationMetrics initialization."""
        metrics = RecommendationMetrics()
        assert metrics is not None
    
    def test_precision_at_k(self):
        """Test precision@k calculation."""
        metrics = RecommendationMetrics()
        
        recommendations = ['item1', 'item2', 'item3', 'item4', 'item5']
        relevant_items = ['item1', 'item3', 'item5']
        
        precision = metrics.precision_at_k(recommendations, relevant_items, k=5)
        assert precision == 0.6  # 3 relevant out of 5 recommendations
    
    def test_recall_at_k(self):
        """Test recall@k calculation."""
        metrics = RecommendationMetrics()
        
        recommendations = ['item1', 'item2', 'item3', 'item4', 'item5']
        relevant_items = ['item1', 'item3', 'item5', 'item6']
        
        recall = metrics.recall_at_k(recommendations, relevant_items, k=5)
        assert recall == 0.75  # 3 relevant out of 4 total relevant items
    
    def test_ndcg_at_k(self):
        """Test NDCG@k calculation."""
        metrics = RecommendationMetrics()
        
        recommendations = ['item1', 'item2', 'item3', 'item4', 'item5']
        relevant_items = ['item1', 'item3', 'item5']
        
        ndcg = metrics.ndcg_at_k(recommendations, relevant_items, k=5)
        assert 0 <= ndcg <= 1
    
    def test_hit_rate_at_k(self):
        """Test hit rate@k calculation."""
        metrics = RecommendationMetrics()
        
        recommendations = ['item1', 'item2', 'item3', 'item4', 'item5']
        relevant_items = ['item1', 'item3', 'item5']
        
        hit_rate = metrics.hit_rate_at_k(recommendations, relevant_items, k=5)
        assert hit_rate == 1.0  # At least one hit
        
        hit_rate_no_hit = metrics.hit_rate_at_k(['item6'], relevant_items, k=1)
        assert hit_rate_no_hit == 0.0  # No hits


class TestModelEvaluator:
    """Test cases for ModelEvaluator class."""
    
    def test_init(self):
        """Test ModelEvaluator initialization."""
        evaluator = ModelEvaluator()
        assert evaluator.metrics_calculator is not None
    
    def test_calculate_rating_metrics(self):
        """Test rating metrics calculation."""
        evaluator = ModelEvaluator()
        
        y_true = np.array([4, 3, 5, 2])
        y_pred = np.array([4.1, 2.9, 4.8, 2.2])
        
        metrics = evaluator.calculate_rating_metrics(y_true, y_pred)
        
        assert 'mse' in metrics
        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert metrics['mse'] >= 0
        assert metrics['rmse'] >= 0
        assert metrics['mae'] >= 0


if __name__ == "__main__":
    pytest.main([__file__])
