"""Main application for the hybrid recommendation system."""

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.data.loader import DataLoader
from src.data.preprocessing import FeatureProcessor, NegativeSampler
from src.models.collaborative import UserBasedCF, ItemBasedCF, PopularityRecommender
from src.models.content_based import TFIDFRecommender, CategoryBasedRecommender
from src.models.hybrid import WeightedHybridRecommender, SwitchingHybridRecommender, CascadeHybridRecommender
from src.evaluation.metrics import ModelEvaluator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRecommendationSystem:
    """Main class for the hybrid recommendation system."""
    
    def __init__(self, config_path: Optional[str] = None) -> None:
        """Initialize the recommendation system.
        
        Args:
            config_path: Path to configuration file.
        """
        self.config = self._load_config(config_path)
        self.data_loader = DataLoader(self.config.get('data_dir', 'data'))
        self.feature_processor = FeatureProcessor()
        self.evaluator = ModelEvaluator()
        
        # Models
        self.models: Dict[str, any] = {}
        self.results: Dict[str, Dict[str, float]] = {}
        
        # Set random seeds
        self._set_seeds()
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load configuration from file or use defaults.
        
        Args:
            config_path: Path to configuration file.
            
        Returns:
            Configuration dictionary.
        """
        default_config = {
            'data_dir': 'data',
            'n_users': 1000,
            'n_items': 500,
            'n_interactions': 10000,
            'test_size': 0.2,
            'random_seed': 42,
            'k_values': [5, 10, 20],
            'n_recommendations': 20,
            'models': {
                'popularity': {'enabled': True},
                'user_cf': {'enabled': True, 'n_neighbors': 50},
                'item_cf': {'enabled': True, 'n_neighbors': 50},
                'tfidf': {'enabled': True, 'max_features': 1000},
                'category': {'enabled': True},
                'weighted_hybrid': {'enabled': True, 'alpha': 0.5},
                'switching_hybrid': {'enabled': True},
                'cascade_hybrid': {'enabled': True}
            }
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            # Merge with defaults
            default_config.update(config)
        
        return default_config
    
    def _set_seeds(self) -> None:
        """Set random seeds for reproducibility."""
        seed = self.config.get('random_seed', 42)
        random.seed(seed)
        np.random.seed(seed)
        logger.info(f"Random seeds set to {seed}")
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
        """Load or generate data.
        
        Returns:
            Tuple of (interactions_df, items_df, users_df).
        """
        logger.info("Loading data...")
        
        try:
            interactions_df, items_df, users_df = self.data_loader.load_data()
        except Exception as e:
            logger.warning(f"Error loading data: {e}. Generating synthetic data...")
            self.data_loader.generate_synthetic_data(
                n_users=self.config.get('n_users', 1000),
                n_items=self.config.get('n_items', 500),
                n_interactions=self.config.get('n_interactions', 10000),
                seed=self.config.get('random_seed', 42)
            )
            interactions_df, items_df, users_df = self.data_loader.load_data()
        
        logger.info(f"Data loaded: {len(interactions_df)} interactions, {len(items_df)} items")
        return interactions_df, items_df, users_df
    
    def create_train_test_split(self, interactions_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Create train/test split.
        
        Args:
            interactions_df: DataFrame containing interactions.
            
        Returns:
            Tuple of (train_df, test_df).
        """
        logger.info("Creating train/test split...")
        
        train_df, test_df = self.data_loader.create_train_test_split(
            test_size=self.config.get('test_size', 0.2),
            random_state=self.config.get('random_seed', 42),
            time_based=True
        )
        
        logger.info(f"Train/test split: {len(train_df)} train, {len(test_df)} test")
        return train_df, test_df
    
    def initialize_models(self, items_df: pd.DataFrame) -> None:
        """Initialize recommendation models.
        
        Args:
            items_df: DataFrame containing item features.
        """
        logger.info("Initializing models...")
        
        models_config = self.config.get('models', {})
        
        # Collaborative filtering models
        if models_config.get('popularity', {}).get('enabled', True):
            self.models['popularity'] = PopularityRecommender()
        
        if models_config.get('user_cf', {}).get('enabled', True):
            n_neighbors = models_config.get('user_cf', {}).get('n_neighbors', 50)
            self.models['user_cf'] = UserBasedCF(n_neighbors=n_neighbors)
        
        if models_config.get('item_cf', {}).get('enabled', True):
            n_neighbors = models_config.get('item_cf', {}).get('n_neighbors', 50)
            self.models['item_cf'] = ItemBasedCF(n_neighbors=n_neighbors)
        
        # Content-based models
        if models_config.get('tfidf', {}).get('enabled', True):
            max_features = models_config.get('tfidf', {}).get('max_features', 1000)
            self.models['tfidf'] = TFIDFRecommender(max_features=max_features)
        
        if models_config.get('category', {}).get('enabled', True):
            self.models['category'] = CategoryBasedRecommender()
        
        # Hybrid models
        if models_config.get('weighted_hybrid', {}).get('enabled', True):
            alpha = models_config.get('weighted_hybrid', {}).get('alpha', 0.5)
            self.models['weighted_hybrid'] = WeightedHybridRecommender(alpha=alpha)
        
        if models_config.get('switching_hybrid', {}).get('enabled', True):
            self.models['switching_hybrid'] = SwitchingHybridRecommender()
        
        if models_config.get('cascade_hybrid', {}).get('enabled', True):
            self.models['cascade_hybrid'] = CascadeHybridRecommender()
        
        logger.info(f"Initialized {len(self.models)} models: {list(self.models.keys())}")
    
    def train_models(self, train_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
        """Train all models.
        
        Args:
            train_df: Training data.
            items_df: Item features data.
        """
        logger.info("Training models...")
        
        for name, model in self.models.items():
            try:
                logger.info(f"Training {name}...")
                
                if hasattr(model, 'fit'):
                    if name in ['tfidf', 'category']:
                        model.fit(train_df, items_df)
                    else:
                        model.fit(train_df)
                    
                    logger.info(f"{name} training completed")
                else:
                    logger.warning(f"{name} does not have fit method")
                    
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue
        
        logger.info("Model training completed")
    
    def evaluate_models(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """Evaluate all trained models.
        
        Args:
            test_df: Test data.
            
        Returns:
            DataFrame with evaluation results.
        """
        logger.info("Evaluating models...")
        
        k_values = self.config.get('k_values', [5, 10, 20])
        n_recommendations = self.config.get('n_recommendations', 20)
        
        # Filter to only trained models
        trained_models = []
        for name, model in self.models.items():
            if hasattr(model, 'is_fitted') and model.is_fitted:
                trained_models.append(model)
            else:
                logger.warning(f"Skipping {name} - not fitted")
        
        if not trained_models:
            logger.error("No trained models found")
            return pd.DataFrame()
        
        # Evaluate models
        results_df = self.evaluator.compare_models(
            trained_models,
            test_df,
            k_values=k_values,
            n_recommendations=n_recommendations
        )
        
        # Store results
        self.results = results_df.to_dict('index')
        
        logger.info("Model evaluation completed")
        return results_df
    
    def get_recommendations(
        self,
        user_id: str,
        model_name: str = 'weighted_hybrid',
        n_recommendations: int = 10
    ) -> List[Tuple[str, float]]:
        """Get recommendations for a user.
        
        Args:
            user_id: User ID.
            model_name: Name of the model to use.
            n_recommendations: Number of recommendations.
            
        Returns:
            List of (item_id, score) tuples.
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        
        if not hasattr(model, 'is_fitted') or not model.is_fitted:
            raise ValueError(f"Model {model_name} not fitted")
        
        return model.recommend(user_id, n_recommendations, exclude_seen=True)
    
    def get_similar_items(
        self,
        item_id: str,
        model_name: str = 'tfidf',
        n_similar: int = 10
    ) -> List[Tuple[str, float]]:
        """Get items similar to a given item.
        
        Args:
            item_id: Item ID.
            model_name: Name of the model to use.
            n_similar: Number of similar items.
            
        Returns:
            List of (item_id, similarity_score) tuples.
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        
        if not hasattr(model, 'is_fitted') or not model.is_fitted:
            raise ValueError(f"Model {model_name} not fitted")
        
        if hasattr(model, 'get_similar_items'):
            return model.get_similar_items(item_id, n_similar)
        else:
            raise ValueError(f"Model {model_name} does not support similar items")
    
    def run_full_pipeline(self) -> pd.DataFrame:
        """Run the complete recommendation pipeline.
        
        Returns:
            DataFrame with evaluation results.
        """
        logger.info("Starting full recommendation pipeline...")
        
        # Load data
        interactions_df, items_df, users_df = self.load_data()
        
        # Create train/test split
        train_df, test_df = self.create_train_test_split(interactions_df)
        
        # Initialize models
        self.initialize_models(items_df)
        
        # Train models
        self.train_models(train_df, items_df)
        
        # Evaluate models
        results_df = self.evaluate_models(test_df)
        
        logger.info("Full pipeline completed")
        return results_df
    
    def save_results(self, output_path: str = "results.csv") -> None:
        """Save evaluation results to file.
        
        Args:
            output_path: Path to save results.
        """
        if not self.results:
            logger.warning("No results to save")
            return
        
        results_df = pd.DataFrame(self.results).T
        results_df.to_csv(output_path)
        logger.info(f"Results saved to {output_path}")
    
    def get_model_info(self) -> Dict[str, Dict[str, any]]:
        """Get information about all models.
        
        Returns:
            Dictionary with model information.
        """
        model_info = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'get_model_info'):
                model_info[name] = model.get_model_info()
            else:
                model_info[name] = {
                    'name': name,
                    'type': model.__class__.__name__,
                    'is_fitted': getattr(model, 'is_fitted', False)
                }
        
        return model_info


def main():
    """Main function to run the recommendation system."""
    # Initialize the system
    system = HybridRecommendationSystem()
    
    # Run the full pipeline
    results_df = system.run_full_pipeline()
    
    # Print results
    print("\n" + "="*50)
    print("RECOMMENDATION SYSTEM EVALUATION RESULTS")
    print("="*50)
    print(results_df.round(4))
    
    # Save results
    system.save_results()
    
    # Print model info
    print("\n" + "="*50)
    print("MODEL INFORMATION")
    print("="*50)
    model_info = system.get_model_info()
    for name, info in model_info.items():
        print(f"{name}: {info}")
    
    return system, results_df


if __name__ == "__main__":
    system, results = main()
