"""Evaluation metrics and utilities for recommendation systems."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

logger = logging.getLogger(__name__)


class RecommendationMetrics:
    """Class for computing recommendation system metrics."""
    
    def __init__(self) -> None:
        """Initialize the metrics calculator."""
        pass
    
    def precision_at_k(
        self,
        recommendations: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """Calculate Precision@K.
        
        Args:
            recommendations: List of recommended item IDs.
            relevant_items: List of relevant item IDs.
            k: Number of top recommendations to consider.
            
        Returns:
            Precision@K score.
        """
        if k == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_in_top_k = len(set(top_k_recs) & set(relevant_items))
        
        return relevant_in_top_k / k
    
    def recall_at_k(
        self,
        recommendations: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """Calculate Recall@K.
        
        Args:
            recommendations: List of recommended item IDs.
            relevant_items: List of relevant item IDs.
            k: Number of top recommendations to consider.
            
        Returns:
            Recall@K score.
        """
        if len(relevant_items) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        relevant_in_top_k = len(set(top_k_recs) & set(relevant_items))
        
        return relevant_in_top_k / len(relevant_items)
    
    def ndcg_at_k(
        self,
        recommendations: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """Calculate NDCG@K.
        
        Args:
            recommendations: List of recommended item IDs.
            relevant_items: List of relevant item IDs.
            k: Number of top recommendations to consider.
            
        Returns:
            NDCG@K score.
        """
        if k == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        
        # Calculate DCG
        dcg = 0.0
        for i, item in enumerate(top_k_recs):
            if item in relevant_items:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0
        
        # Calculate IDCG (ideal DCG)
        idcg = 0.0
        for i in range(min(k, len(relevant_items))):
            idcg += 1.0 / np.log2(i + 2)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def map_at_k(
        self,
        recommendations: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """Calculate MAP@K.
        
        Args:
            recommendations: List of recommended item IDs.
            relevant_items: List of relevant item IDs.
            k: Number of top recommendations to consider.
            
        Returns:
            MAP@K score.
        """
        if k == 0 or len(relevant_items) == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        precision_sum = 0.0
        relevant_count = 0
        
        for i, item in enumerate(top_k_recs):
            if item in relevant_items:
                relevant_count += 1
                precision_sum += relevant_count / (i + 1)
        
        return precision_sum / len(relevant_items)
    
    def hit_rate_at_k(
        self,
        recommendations: List[str],
        relevant_items: List[str],
        k: int
    ) -> float:
        """Calculate Hit Rate@K.
        
        Args:
            recommendations: List of recommended item IDs.
            relevant_items: List of relevant item IDs.
            k: Number of top recommendations to consider.
            
        Returns:
            Hit Rate@K score.
        """
        if k == 0:
            return 0.0
        
        top_k_recs = recommendations[:k]
        hits = len(set(top_k_recs) & set(relevant_items))
        
        return 1.0 if hits > 0 else 0.0
    
    def coverage(
        self,
        recommendations: List[str],
        total_items: int
    ) -> float:
        """Calculate coverage of recommendations.
        
        Args:
            recommendations: List of recommended item IDs.
            total_items: Total number of items in the catalog.
            
        Returns:
            Coverage score.
        """
        if total_items == 0:
            return 0.0
        
        unique_recommended = len(set(recommendations))
        return unique_recommended / total_items
    
    def diversity(
        self,
        recommendations: List[str],
        item_features: Optional[np.ndarray] = None,
        item_ids: Optional[List[str]] = None
    ) -> float:
        """Calculate diversity of recommendations.
        
        Args:
            recommendations: List of recommended item IDs.
            item_features: Feature matrix for items.
            item_ids: List of item IDs corresponding to features.
            
        Returns:
            Diversity score (average pairwise distance).
        """
        if len(recommendations) < 2:
            return 0.0
        
        if item_features is None or item_ids is None:
            # Simple diversity based on unique items
            return len(set(recommendations)) / len(recommendations)
        
        # Get features for recommended items
        rec_indices = []
        for item_id in recommendations:
            if item_id in item_ids:
                rec_indices.append(item_ids.index(item_id))
        
        if len(rec_indices) < 2:
            return 0.0
        
        rec_features = item_features[rec_indices]
        
        # Calculate average pairwise cosine distance
        from sklearn.metrics.pairwise import cosine_distances
        distances = cosine_distances(rec_features)
        
        # Exclude diagonal (self-similarity)
        mask = np.ones(distances.shape, dtype=bool)
        np.fill_diagonal(mask, False)
        
        return np.mean(distances[mask])
    
    def novelty(
        self,
        recommendations: List[str],
        item_popularity: Dict[str, float]
    ) -> float:
        """Calculate novelty of recommendations.
        
        Args:
            recommendations: List of recommended item IDs.
            item_popularity: Dictionary mapping item IDs to popularity scores.
            
        Returns:
            Novelty score (average negative log popularity).
        """
        if not recommendations:
            return 0.0
        
        novelty_scores = []
        for item_id in recommendations:
            popularity = item_popularity.get(item_id, 0.0)
            if popularity > 0:
                novelty_scores.append(-np.log2(popularity))
            else:
                novelty_scores.append(0.0)
        
        return np.mean(novelty_scores)
    
    def calculate_all_metrics(
        self,
        recommendations: List[str],
        relevant_items: List[str],
        k_values: List[int] = [5, 10, 20],
        total_items: Optional[int] = None,
        item_features: Optional[np.ndarray] = None,
        item_ids: Optional[List[str]] = None,
        item_popularity: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """Calculate all available metrics.
        
        Args:
            recommendations: List of recommended item IDs.
            relevant_items: List of relevant item IDs.
            k_values: List of K values for @K metrics.
            total_items: Total number of items for coverage.
            item_features: Feature matrix for diversity calculation.
            item_ids: List of item IDs for diversity calculation.
            item_popularity: Item popularity for novelty calculation.
            
        Returns:
            Dictionary of metric names and values.
        """
        metrics = {}
        
        # Calculate @K metrics
        for k in k_values:
            metrics[f"precision@{k}"] = self.precision_at_k(recommendations, relevant_items, k)
            metrics[f"recall@{k}"] = self.recall_at_k(recommendations, relevant_items, k)
            metrics[f"ndcg@{k}"] = self.ndcg_at_k(recommendations, relevant_items, k)
            metrics[f"map@{k}"] = self.map_at_k(recommendations, relevant_items, k)
            metrics[f"hit_rate@{k}"] = self.hit_rate_at_k(recommendations, relevant_items, k)
        
        # Calculate other metrics
        if total_items is not None:
            metrics["coverage"] = self.coverage(recommendations, total_items)
        
        if item_features is not None and item_ids is not None:
            metrics["diversity"] = self.diversity(recommendations, item_features, item_ids)
        
        if item_popularity is not None:
            metrics["novelty"] = self.novelty(recommendations, item_popularity)
        
        return metrics


class ModelEvaluator:
    """Class for evaluating recommendation models."""
    
    def __init__(self, metrics_calculator: Optional[RecommendationMetrics] = None) -> None:
        """Initialize the model evaluator.
        
        Args:
            metrics_calculator: Metrics calculator instance.
        """
        self.metrics_calculator = metrics_calculator or RecommendationMetrics()
    
    def evaluate_model(
        self,
        model,
        test_df: pd.DataFrame,
        k_values: List[int] = [5, 10, 20],
        n_recommendations: int = 20
    ) -> Dict[str, float]:
        """Evaluate a recommendation model.
        
        Args:
            model: Recommendation model to evaluate.
            test_df: Test dataset.
            k_values: List of K values for @K metrics.
            n_recommendations: Number of recommendations to generate per user.
            
        Returns:
            Dictionary of average metric values.
        """
        logger.info(f"Evaluating model: {model.name}")
        
        all_metrics = []
        unique_users = test_df['user_id'].unique()
        
        for user_id in unique_users:
            # Get user's test items
            user_test_items = test_df[test_df['user_id'] == user_id]['item_id'].tolist()
            
            if not user_test_items:
                continue
            
            # Generate recommendations
            try:
                recommendations = model.recommend(user_id, n_recommendations, exclude_seen=True)
                rec_items = [item_id for item_id, _ in recommendations]
                
                if not rec_items:
                    continue
                
                # Calculate metrics for this user
                user_metrics = self.metrics_calculator.calculate_all_metrics(
                    rec_items,
                    user_test_items,
                    k_values
                )
                
                all_metrics.append(user_metrics)
                
            except Exception as e:
                logger.warning(f"Error evaluating user {user_id}: {e}")
                continue
        
        if not all_metrics:
            logger.warning("No valid evaluations found")
            return {}
        
        # Calculate average metrics
        avg_metrics = {}
        for metric_name in all_metrics[0].keys():
            values = [metrics[metric_name] for metrics in all_metrics]
            avg_metrics[metric_name] = np.mean(values)
        
        logger.info(f"Evaluation completed for {len(all_metrics)} users")
        return avg_metrics
    
    def compare_models(
        self,
        models: List,
        test_df: pd.DataFrame,
        k_values: List[int] = [5, 10, 20],
        n_recommendations: int = 20
    ) -> pd.DataFrame:
        """Compare multiple models.
        
        Args:
            models: List of models to compare.
            test_df: Test dataset.
            k_values: List of K values for @K metrics.
            n_recommendations: Number of recommendations to generate per user.
            
        Returns:
            DataFrame with comparison results.
        """
        logger.info(f"Comparing {len(models)} models")
        
        results = []
        
        for model in models:
            try:
                metrics = self.evaluate_model(model, test_df, k_values, n_recommendations)
                metrics['model'] = model.name
                results.append(metrics)
            except Exception as e:
                logger.error(f"Error evaluating model {model.name}: {e}")
                continue
        
        if not results:
            logger.warning("No models could be evaluated")
            return pd.DataFrame()
        
        results_df = pd.DataFrame(results)
        results_df = results_df.set_index('model')
        
        logger.info("Model comparison completed")
        return results_df
    
    def calculate_rating_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate rating prediction metrics.
        
        Args:
            y_true: True ratings.
            y_pred: Predicted ratings.
            
        Returns:
            Dictionary of rating metrics.
        """
        metrics = {}
        
        # Remove zero predictions (no prediction)
        mask = y_pred > 0
        if np.any(mask):
            metrics['mse'] = mean_squared_error(y_true[mask], y_pred[mask])
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mae'] = mean_absolute_error(y_true[mask], y_pred[mask])
        
        return metrics
