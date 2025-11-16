#!/usr/bin/env python3
"""Script to run the hybrid recommendation system with different configurations."""

import argparse
import logging
import sys
from pathlib import Path

from main import HybridRecommendationSystem

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function for the script."""
    parser = argparse.ArgumentParser(
        description="Run the hybrid recommendation system"
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='results.csv',
        help='Output file for results'
    )
    
    parser.add_argument(
        '--models',
        nargs='+',
        default=None,
        help='Specific models to run (default: all enabled models)'
    )
    
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Run with smaller dataset for quick testing'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Check if config file exists
    if not Path(args.config).exists():
        logger.error(f"Configuration file not found: {args.config}")
        sys.exit(1)
    
    try:
        # Initialize system
        logger.info("Initializing recommendation system...")
        system = HybridRecommendationSystem(args.config)
        
        # Modify config for quick run
        if args.quick:
            logger.info("Running in quick mode with smaller dataset")
            system.config.update({
                'n_users': 100,
                'n_items': 50,
                'n_interactions': 500,
                'k_values': [5, 10],
                'n_recommendations': 10
            })
        
        # Filter models if specified
        if args.models:
            logger.info(f"Running only specified models: {args.models}")
            enabled_models = {}
            for model_name in args.models:
                if model_name in system.config.get('models', {}):
                    enabled_models[model_name] = system.config['models'][model_name]
                else:
                    logger.warning(f"Model {model_name} not found in configuration")
            
            if enabled_models:
                system.config['models'] = enabled_models
            else:
                logger.error("No valid models specified")
                sys.exit(1)
        
        # Run the pipeline
        logger.info("Running recommendation pipeline...")
        results_df = system.run_full_pipeline()
        
        if results_df.empty:
            logger.error("No results generated")
            sys.exit(1)
        
        # Save results
        system.save_results(args.output)
        logger.info(f"Results saved to {args.output}")
        
        # Print summary
        print("\n" + "="*60)
        print("RECOMMENDATION SYSTEM RESULTS SUMMARY")
        print("="*60)
        print(results_df.round(4))
        
        # Find best model for each metric
        print("\n" + "="*60)
        print("BEST MODELS BY METRIC")
        print("="*60)
        
        for metric in results_df.columns:
            if '@' in metric:  # Only show @K metrics
                best_model = results_df[metric].idxmax()
                best_score = results_df.loc[best_model, metric]
                print(f"{metric:15}: {best_model:20} ({best_score:.4f})")
        
        logger.info("Pipeline completed successfully")
        
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
