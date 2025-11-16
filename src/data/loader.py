"""Data loading and preprocessing utilities for the hybrid recommendation system."""

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Handles loading and preprocessing of recommendation system data."""
    
    def __init__(self, data_dir: Union[str, Path] = "data") -> None:
        """Initialize the data loader.
        
        Args:
            data_dir: Directory containing the data files.
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Initialize encoders
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        
        # Data storage
        self.interactions_df: Optional[pd.DataFrame] = None
        self.items_df: Optional[pd.DataFrame] = None
        self.users_df: Optional[pd.DataFrame] = None
        
    def generate_synthetic_data(
        self,
        n_users: int = 1000,
        n_items: int = 500,
        n_interactions: int = 10000,
        seed: int = 42
    ) -> None:
        """Generate synthetic recommendation data for demonstration.
        
        Args:
            n_users: Number of users to generate.
            n_items: Number of items to generate.
            n_interactions: Number of interactions to generate.
            seed: Random seed for reproducibility.
        """
        logger.info(f"Generating synthetic data: {n_users} users, {n_items} items, {n_interactions} interactions")
        
        # Set random seeds
        random.seed(seed)
        np.random.seed(seed)
        
        # Generate user IDs
        user_ids = [f"user_{i:04d}" for i in range(n_users)]
        
        # Generate item IDs and metadata
        item_ids = [f"item_{i:04d}" for i in range(n_items)]
        
        # Generate item categories and descriptions
        categories = ["Action", "Comedy", "Drama", "Horror", "Romance", "Sci-Fi", "Thriller"]
        genres = ["Adventure", "Animation", "Biography", "Crime", "Documentary", "Family", "Fantasy", "History"]
        
        items_data = []
        for i, item_id in enumerate(item_ids):
            category = np.random.choice(categories)
            genre = np.random.choice(genres)
            description = f"{category} {genre} movie with engaging storyline"
            
            items_data.append({
                "item_id": item_id,
                "title": f"Movie {i+1}",
                "category": category,
                "genre": genre,
                "description": description,
                "year": np.random.randint(1990, 2024),
                "rating": np.random.uniform(3.0, 5.0)
            })
        
        self.items_df = pd.DataFrame(items_data)
        
        # Generate user profiles
        users_data = []
        for i, user_id in enumerate(user_ids):
            age = np.random.randint(18, 65)
            gender = np.random.choice(["M", "F", "Other"])
            
            users_data.append({
                "user_id": user_id,
                "age": age,
                "gender": gender,
                "preferred_category": np.random.choice(categories)
            })
        
        self.users_df = pd.DataFrame(users_data)
        
        # Generate interactions with popularity bias and user preferences
        interactions_data = []
        
        # Create popularity distribution (power law)
        item_popularity = np.random.power(0.5, n_items)
        item_popularity = item_popularity / item_popularity.sum()
        
        for _ in range(n_interactions):
            # Select user
            user_id = np.random.choice(user_ids)
            user_pref = self.users_df[self.users_df["user_id"] == user_id]["preferred_category"].iloc[0]
            
            # Select item with bias towards user preference and popularity
            preferred_items = self.items_df[self.items_df["category"] == user_pref]["item_id"].tolist()
            
            if np.random.random() < 0.7 and preferred_items:  # 70% chance to pick preferred category
                item_id = np.random.choice(preferred_items)
            else:
                item_id = np.random.choice(item_ids, p=item_popularity)
            
            # Generate rating with some noise
            base_rating = self.items_df[self.items_df["item_id"] == item_id]["rating"].iloc[0]
            rating = max(1, min(5, int(np.random.normal(base_rating, 0.5))))
            
            # Generate timestamp (last 2 years)
            timestamp = pd.Timestamp.now() - pd.Timedelta(days=np.random.randint(0, 730))
            
            interactions_data.append({
                "user_id": user_id,
                "item_id": item_id,
                "rating": rating,
                "timestamp": timestamp,
                "weight": 1.0
            })
        
        self.interactions_df = pd.DataFrame(interactions_data)
        
        # Save generated data
        self.save_data()
        logger.info("Synthetic data generation completed")
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
        """Load data from files.
        
        Returns:
            Tuple of (interactions_df, items_df, users_df).
        """
        interactions_path = self.data_dir / "interactions.csv"
        items_path = self.data_dir / "items.csv"
        users_path = self.data_dir / "users.csv"
        
        if not interactions_path.exists():
            logger.warning("Data files not found. Generating synthetic data...")
            self.generate_synthetic_data()
        
        self.interactions_df = pd.read_csv(interactions_path)
        self.items_df = pd.read_csv(items_path)
        
        if users_path.exists():
            self.users_df = pd.read_csv(users_path)
        else:
            self.users_df = None
        
        logger.info(f"Loaded data: {len(self.interactions_df)} interactions, {len(self.items_df)} items")
        return self.interactions_df, self.items_df, self.users_df
    
    def save_data(self) -> None:
        """Save data to CSV files."""
        if self.interactions_df is not None:
            self.interactions_df.to_csv(self.data_dir / "interactions.csv", index=False)
        
        if self.items_df is not None:
            self.items_df.to_csv(self.data_dir / "items.csv", index=False)
        
        if self.users_df is not None:
            self.users_df.to_csv(self.data_dir / "users.csv", index=False)
        
        logger.info("Data saved to CSV files")
    
    def encode_ids(self) -> Tuple[np.ndarray, np.ndarray]:
        """Encode user and item IDs to integer indices.
        
        Returns:
            Tuple of (user_indices, item_indices).
        """
        if self.interactions_df is None:
            raise ValueError("No interactions data loaded")
        
        # Fit encoders
        self.user_encoder.fit(self.interactions_df["user_id"])
        self.item_encoder.fit(self.interactions_df["item_id"])
        
        # Transform IDs to indices
        user_indices = self.user_encoder.transform(self.interactions_df["user_id"])
        item_indices = self.item_encoder.transform(self.interactions_df["item_id"])
        
        return user_indices, item_indices
    
    def create_train_test_split(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        time_based: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Create train/test split for evaluation.
        
        Args:
            test_size: Proportion of data to use for testing.
            random_state: Random seed for reproducibility.
            time_based: If True, use time-based split (last interactions for test).
            
        Returns:
            Tuple of (train_df, test_df).
        """
        if self.interactions_df is None:
            raise ValueError("No interactions data loaded")
        
        if time_based:
            # Sort by timestamp and split chronologically
            df_sorted = self.interactions_df.sort_values("timestamp")
            split_idx = int(len(df_sorted) * (1 - test_size))
            train_df = df_sorted.iloc[:split_idx]
            test_df = df_sorted.iloc[split_idx:]
        else:
            # Random split
            train_df, test_df = train_test_split(
                self.interactions_df,
                test_size=test_size,
                random_state=random_state
            )
        
        logger.info(f"Train/test split: {len(train_df)} train, {len(test_df)} test")
        return train_df, test_df
    
    def get_user_item_matrix(self, df: Optional[pd.DataFrame] = None) -> Tuple[np.ndarray, List[str], List[str]]:
        """Create user-item interaction matrix.
        
        Args:
            df: DataFrame to use (default: self.interactions_df).
            
        Returns:
            Tuple of (matrix, user_ids, item_ids).
        """
        if df is None:
            df = self.interactions_df
        
        if df is None:
            raise ValueError("No interactions data available")
        
        # Create pivot table
        matrix = df.pivot_table(
            index="user_id",
            columns="item_id",
            values="rating",
            fill_value=0
        )
        
        user_ids = matrix.index.tolist()
        item_ids = matrix.columns.tolist()
        
        return matrix.values, user_ids, item_ids
    
    def get_item_features(self) -> Optional[pd.DataFrame]:
        """Get item features for content-based filtering.
        
        Returns:
            DataFrame with item features or None if no items data.
        """
        return self.items_df
    
    def get_user_features(self) -> Optional[pd.DataFrame]:
        """Get user features for hybrid approaches.
        
        Returns:
            DataFrame with user features or None if no users data.
        """
        return self.users_df
