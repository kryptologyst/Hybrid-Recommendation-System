"""Data preprocessing utilities for recommendation systems."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger(__name__)


class FeatureProcessor:
    """Handles feature extraction and preprocessing for recommendation models."""
    
    def __init__(self) -> None:
        """Initialize the feature processor."""
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.scaler: Optional[StandardScaler] = None
        self.category_encoder: Optional[LabelEncoder] = None
        
    def extract_text_features(
        self,
        texts: List[str],
        max_features: int = 1000,
        ngram_range: Tuple[int, int] = (1, 2)
    ) -> np.ndarray:
        """Extract TF-IDF features from text descriptions.
        
        Args:
            texts: List of text descriptions.
            max_features: Maximum number of features to extract.
            ngram_range: Range of n-grams to consider.
            
        Returns:
            TF-IDF feature matrix.
        """
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                stop_words='english'
            )
        
        features = self.tfidf_vectorizer.fit_transform(texts)
        return features.toarray()
    
    def extract_categorical_features(
        self,
        categories: List[str],
        feature_name: str = "category"
    ) -> np.ndarray:
        """Extract one-hot encoded categorical features.
        
        Args:
            categories: List of categorical values.
            feature_name: Name of the feature for encoding.
            
        Returns:
            One-hot encoded feature matrix.
        """
        if self.category_encoder is None:
            self.category_encoder = LabelEncoder()
        
        encoded = self.category_encoder.fit_transform(categories)
        
        # Convert to one-hot encoding
        n_classes = len(self.category_encoder.classes_)
        one_hot = np.zeros((len(categories), n_classes))
        one_hot[np.arange(len(categories)), encoded] = 1
        
        return one_hot
    
    def extract_numerical_features(
        self,
        features_df: pd.DataFrame,
        numerical_columns: List[str]
    ) -> np.ndarray:
        """Extract and normalize numerical features.
        
        Args:
            features_df: DataFrame containing numerical features.
            numerical_columns: List of column names to extract.
            
        Returns:
            Normalized numerical feature matrix.
        """
        if self.scaler is None:
            self.scaler = StandardScaler()
        
        numerical_data = features_df[numerical_columns].values
        normalized_features = self.scaler.fit_transform(numerical_data)
        
        return normalized_features
    
    def create_item_features(
        self,
        items_df: pd.DataFrame,
        text_column: str = "description",
        categorical_columns: Optional[List[str]] = None,
        numerical_columns: Optional[List[str]] = None
    ) -> np.ndarray:
        """Create comprehensive item feature matrix.
        
        Args:
            items_df: DataFrame containing item information.
            text_column: Column name containing text descriptions.
            categorical_columns: List of categorical columns to encode.
            numerical_columns: List of numerical columns to normalize.
            
        Returns:
            Combined feature matrix for items.
        """
        feature_matrices = []
        
        # Extract text features
        if text_column in items_df.columns:
            text_features = self.extract_text_features(items_df[text_column].tolist())
            feature_matrices.append(text_features)
            logger.info(f"Extracted text features: {text_features.shape}")
        
        # Extract categorical features
        if categorical_columns:
            for col in categorical_columns:
                if col in items_df.columns:
                    cat_features = self.extract_categorical_features(items_df[col].tolist(), col)
                    feature_matrices.append(cat_features)
                    logger.info(f"Extracted categorical features for {col}: {cat_features.shape}")
        
        # Extract numerical features
        if numerical_columns:
            numerical_features = self.extract_numerical_features(items_df, numerical_columns)
            feature_matrices.append(numerical_features)
            logger.info(f"Extracted numerical features: {numerical_features.shape}")
        
        if not feature_matrices:
            raise ValueError("No features could be extracted from the items data")
        
        # Combine all features
        combined_features = np.hstack(feature_matrices)
        logger.info(f"Combined item features shape: {combined_features.shape}")
        
        return combined_features
    
    def create_user_features(
        self,
        users_df: pd.DataFrame,
        categorical_columns: Optional[List[str]] = None,
        numerical_columns: Optional[List[str]] = None
    ) -> np.ndarray:
        """Create comprehensive user feature matrix.
        
        Args:
            users_df: DataFrame containing user information.
            categorical_columns: List of categorical columns to encode.
            numerical_columns: List of numerical columns to normalize.
            
        Returns:
            Combined feature matrix for users.
        """
        feature_matrices = []
        
        # Extract categorical features
        if categorical_columns:
            for col in categorical_columns:
                if col in users_df.columns:
                    cat_features = self.extract_categorical_features(users_df[col].tolist(), col)
                    feature_matrices.append(cat_features)
                    logger.info(f"Extracted categorical features for {col}: {cat_features.shape}")
        
        # Extract numerical features
        if numerical_columns:
            numerical_features = self.extract_numerical_features(users_df, numerical_columns)
            feature_matrices.append(numerical_features)
            logger.info(f"Extracted numerical features: {numerical_features.shape}")
        
        if not feature_matrices:
            raise ValueError("No features could be extracted from the users data")
        
        # Combine all features
        combined_features = np.hstack(feature_matrices)
        logger.info(f"Combined user features shape: {combined_features.shape}")
        
        return combined_features


class NegativeSampler:
    """Handles negative sampling for implicit feedback scenarios."""
    
    def __init__(self, random_state: int = 42) -> None:
        """Initialize the negative sampler.
        
        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        np.random.seed(random_state)
    
    def sample_negatives(
        self,
        interactions_df: pd.DataFrame,
        n_negatives: int = 1,
        exclude_positive: bool = True
    ) -> pd.DataFrame:
        """Sample negative interactions for training.
        
        Args:
            interactions_df: DataFrame containing positive interactions.
            n_negatives: Number of negative samples per positive interaction.
            exclude_positive: Whether to exclude items already interacted with.
            
        Returns:
            DataFrame containing negative interactions.
        """
        unique_users = interactions_df["user_id"].unique()
        unique_items = interactions_df["item_id"].unique()
        
        negative_interactions = []
        
        for user_id in unique_users:
            # Get items this user has interacted with
            user_items = set(interactions_df[interactions_df["user_id"] == user_id]["item_id"])
            
            # Sample negative items
            if exclude_positive:
                available_items = set(unique_items) - user_items
            else:
                available_items = set(unique_items)
            
            if len(available_items) == 0:
                continue
            
            # Sample n_negatives items
            n_samples = min(n_negatives, len(available_items))
            negative_items = np.random.choice(
                list(available_items),
                size=n_samples,
                replace=False
            )
            
            for item_id in negative_items:
                negative_interactions.append({
                    "user_id": user_id,
                    "item_id": item_id,
                    "rating": 0,  # Negative interaction
                    "timestamp": pd.Timestamp.now(),
                    "weight": 0.0
                })
        
        negative_df = pd.DataFrame(negative_interactions)
        logger.info(f"Generated {len(negative_df)} negative interactions")
        
        return negative_df
    
    def create_implicit_dataset(
        self,
        interactions_df: pd.DataFrame,
        threshold: float = 3.0,
        n_negatives: int = 1
    ) -> pd.DataFrame:
        """Create implicit feedback dataset with negative sampling.
        
        Args:
            interactions_df: DataFrame containing explicit ratings.
            threshold: Rating threshold for positive interactions.
            n_negatives: Number of negative samples per positive.
            
        Returns:
            DataFrame with implicit feedback (0s and 1s) and negatives.
        """
        # Convert explicit ratings to implicit feedback
        implicit_df = interactions_df.copy()
        implicit_df["rating"] = (implicit_df["rating"] >= threshold).astype(int)
        
        # Sample negatives
        negative_df = self.sample_negatives(implicit_df, n_negatives)
        
        # Combine positive and negative interactions
        combined_df = pd.concat([implicit_df, negative_df], ignore_index=True)
        
        logger.info(f"Created implicit dataset: {len(implicit_df)} positive, {len(negative_df)} negative")
        
        return combined_df
