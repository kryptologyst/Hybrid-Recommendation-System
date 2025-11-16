"""Utility functions for the hybrid recommendation system."""

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    logger.info(f"Random seeds set to {seed}")


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configuration dictionary.
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Configuration loaded from {config_path}")
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary.
        config_path: Path to save configuration.
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    
    logger.info(f"Configuration saved to {config_path}")


def create_directory_structure(base_path: Union[str, Path]) -> None:
    """Create the standard directory structure for the project.
    
    Args:
        base_path: Base path for the project.
    """
    base_path = Path(base_path)
    
    directories = [
        'src/data',
        'src/models',
        'src/evaluation',
        'src/utils',
        'configs',
        'data',
        'notebooks',
        'scripts',
        'tests',
        'assets',
        'results'
    ]
    
    for directory in directories:
        (base_path / directory).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Directory structure created at {base_path}")


def validate_data_format(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate that DataFrame has required columns.
    
    Args:
        df: DataFrame to validate.
        required_columns: List of required column names.
        
    Returns:
        True if validation passes, False otherwise.
    """
    missing_columns = set(required_columns) - set(df.columns)
    
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        return False
    
    return True


def calculate_sparsity(interactions_df: pd.DataFrame) -> float:
    """Calculate the sparsity of the interaction matrix.
    
    Args:
        interactions_df: DataFrame containing interactions.
        
    Returns:
        Sparsity value (0-1).
    """
    n_users = len(interactions_df['user_id'].unique())
    n_items = len(interactions_df['item_id'].unique())
    n_interactions = len(interactions_df)
    
    total_possible = n_users * n_items
    sparsity = 1 - (n_interactions / total_possible)
    
    return sparsity


def get_user_item_stats(interactions_df: pd.DataFrame) -> Dict[str, Any]:
    """Get statistics about users and items in the dataset.
    
    Args:
        interactions_df: DataFrame containing interactions.
        
    Returns:
        Dictionary with statistics.
    """
    stats = {}
    
    # Basic counts
    stats['n_users'] = len(interactions_df['user_id'].unique())
    stats['n_items'] = len(interactions_df['item_id'].unique())
    stats['n_interactions'] = len(interactions_df)
    
    # User statistics
    user_counts = interactions_df['user_id'].value_counts()
    stats['avg_user_interactions'] = user_counts.mean()
    stats['min_user_interactions'] = user_counts.min()
    stats['max_user_interactions'] = user_counts.max()
    
    # Item statistics
    item_counts = interactions_df['item_id'].value_counts()
    stats['avg_item_interactions'] = item_counts.mean()
    stats['min_item_interactions'] = item_counts.min()
    stats['max_item_interactions'] = item_counts.max()
    
    # Rating statistics
    if 'rating' in interactions_df.columns:
        stats['avg_rating'] = interactions_df['rating'].mean()
        stats['rating_std'] = interactions_df['rating'].std()
        stats['min_rating'] = interactions_df['rating'].min()
        stats['max_rating'] = interactions_df['rating'].max()
    
    # Sparsity
    stats['sparsity'] = calculate_sparsity(interactions_df)
    
    return stats


def format_time(seconds: float) -> str:
    """Format time duration in a human-readable format.
    
    Args:
        seconds: Time duration in seconds.
        
    Returns:
        Formatted time string.
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def print_progress_bar(iteration: int, total: int, prefix: str = '', suffix: str = '', length: int = 50) -> None:
    """Print a progress bar.
    
    Args:
        iteration: Current iteration.
        total: Total iterations.
        prefix: Prefix string.
        suffix: Suffix string.
        length: Length of the progress bar.
    """
    percent = ("{0:.1f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='\r')
    
    if iteration == total:
        print()


def log_model_performance(model_name: str, metrics: Dict[str, float], logger: logging.Logger) -> None:
    """Log model performance metrics.
    
    Args:
        model_name: Name of the model.
        metrics: Dictionary of metrics.
        logger: Logger instance.
    """
    logger.info(f"Performance metrics for {model_name}:")
    
    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")


def create_model_summary(models_info: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Create a summary DataFrame of model information.
    
    Args:
        models_info: Dictionary with model information.
        
    Returns:
        DataFrame with model summary.
    """
    summary_data = []
    
    for model_name, info in models_info.items():
        summary_data.append({
            'Model': model_name,
            'Type': info.get('type', 'Unknown'),
            'Fitted': info.get('is_fitted', False),
            'Parameters': len(info.get('parameters', {}))
        })
    
    return pd.DataFrame(summary_data)


def save_results_summary(results_df: pd.DataFrame, output_path: Union[str, Path]) -> None:
    """Save results summary with additional information.
    
    Args:
        results_df: DataFrame with results.
        output_path: Path to save the summary.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create summary
    summary = {
        'timestamp': pd.Timestamp.now().isoformat(),
        'n_models': len(results_df),
        'n_metrics': len(results_df.columns),
        'best_model_overall': results_df.mean(axis=1).idxmax(),
        'best_model_per_metric': results_df.idxmax().to_dict()
    }
    
    # Save results
    results_df.to_csv(output_path)
    
    # Save summary
    summary_path = output_path.parent / f"{output_path.stem}_summary.json"
    import json
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Results and summary saved to {output_path}")


def check_dependencies() -> bool:
    """Check if all required dependencies are installed.
    
    Returns:
        True if all dependencies are available, False otherwise.
    """
    required_packages = [
        'numpy', 'pandas', 'scikit-learn', 'scipy', 'pyyaml',
        'streamlit', 'plotly', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing required packages: {missing_packages}")
        return False
    
    logger.info("All required dependencies are available")
    return True
