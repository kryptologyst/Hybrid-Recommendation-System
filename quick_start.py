#!/usr/bin/env python3
"""Quick start script for the Hybrid Recommendation System."""

import sys
import subprocess
from pathlib import Path

def main():
    """Main function for quick start."""
    print("🎯 Hybrid Recommendation System - Quick Start")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Check if requirements are installed
    try:
        import numpy, pandas, sklearn, streamlit
        print("✅ Required packages are installed")
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)
    
    print("\n🚀 Starting the recommendation system...")
    
    # Run the main system
    try:
        from main import HybridRecommendationSystem
        
        # Initialize with small dataset for quick demo
        system = HybridRecommendationSystem()
        system.config.update({
            'n_users': 100,
            'n_items': 50,
            'n_interactions': 500,
            'k_values': [5, 10],
            'n_recommendations': 10
        })
        
        print("📊 Running recommendation pipeline...")
        results_df = system.run_full_pipeline()
        
        print("\n📈 Results Summary:")
        print(results_df.round(4))
        
        print("\n🏆 Best Models:")
        for metric in results_df.columns:
            if '@' in metric:
                best_model = results_df[metric].idxmax()
                best_score = results_df.loc[best_model, metric]
                print(f"  {metric}: {best_model} ({best_score:.4f})")
        
        print("\n✅ System test completed successfully!")
        
        # Ask if user wants to launch demo
        print("\n🎨 Would you like to launch the interactive demo?")
        response = input("Type 'y' to launch Streamlit demo, or any other key to exit: ").lower()
        
        if response == 'y':
            print("🚀 Launching Streamlit demo...")
            print("The demo will open in your browser at http://localhost:8501")
            subprocess.run([sys.executable, "-m", "streamlit", "run", "demo.py"])
        else:
            print("👋 Thanks for trying the Hybrid Recommendation System!")
            print("To run the demo later, use: streamlit run demo.py")
    
    except Exception as e:
        print(f"❌ Error running the system: {e}")
        print("Please check the logs for more details")
        sys.exit(1)

if __name__ == "__main__":
    main()
