"""Streamlit demo for the hybrid recommendation system."""

import logging
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from main import HybridRecommendationSystem

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Hybrid Recommendation System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .recommendation-item {
        background-color: #ffffff;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin: 0.25rem 0;
        border-left: 3px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_system():
    """Load the recommendation system with caching."""
    try:
        system = HybridRecommendationSystem()
        system.run_full_pipeline()
        return system
    except Exception as e:
        st.error(f"Error loading system: {e}")
        return None

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎯 Hybrid Recommendation System</h1>', unsafe_allow_html=True)
    
    # Load system
    with st.spinner("Loading recommendation system..."):
        system = load_system()
    
    if system is None:
        st.error("Failed to load recommendation system. Please check the logs.")
        return
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Overview", "User Recommendations", "Item Similarity", "Model Comparison", "Data Analysis"]
    )
    
    if page == "Overview":
        show_overview(system)
    elif page == "User Recommendations":
        show_user_recommendations(system)
    elif page == "Item Similarity":
        show_item_similarity(system)
    elif page == "Model Comparison":
        show_model_comparison(system)
    elif page == "Data Analysis":
        show_data_analysis(system)

def show_overview(system):
    """Show system overview."""
    st.header("System Overview")
    
    # System info
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Models", len(system.models))
    
    with col2:
        fitted_models = sum(1 for model in system.models.values() if getattr(model, 'is_fitted', False))
        st.metric("Fitted Models", fitted_models)
    
    with col3:
        st.metric("Evaluation Metrics", len(system.results.get(list(system.results.keys())[0], {})) if system.results else 0)
    
    # Model information
    st.subheader("Model Information")
    model_info = system.get_model_info()
    
    for name, info in model_info.items():
        with st.expander(f"{name} - {info.get('type', 'Unknown')}"):
            st.json(info)
    
    # Quick stats
    st.subheader("Quick Statistics")
    
    # Load data for stats
    try:
        interactions_df, items_df, users_df = system.data_loader.load_data()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Users", len(interactions_df['user_id'].unique()))
        
        with col2:
            st.metric("Total Items", len(interactions_df['item_id'].unique()))
        
        with col3:
            st.metric("Total Interactions", len(interactions_df))
        
        with col4:
            avg_rating = interactions_df['rating'].mean()
            st.metric("Average Rating", f"{avg_rating:.2f}")
        
    except Exception as e:
        st.error(f"Error loading data statistics: {e}")

def show_user_recommendations(system):
    """Show user recommendation interface."""
    st.header("User Recommendations")
    
    # Load data
    try:
        interactions_df, items_df, users_df = system.data_loader.load_data()
        unique_users = interactions_df['user_id'].unique()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return
    
    # User selection
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_user = st.selectbox(
            "Select a user",
            unique_users,
            help="Choose a user to get recommendations for"
        )
    
    with col2:
        n_recommendations = st.slider(
            "Number of recommendations",
            min_value=5,
            max_value=50,
            value=10,
            step=5
        )
    
    # Model selection
    fitted_models = [name for name, model in system.models.items() if getattr(model, 'is_fitted', False)]
    
    if not fitted_models:
        st.error("No fitted models available")
        return
    
    selected_model = st.selectbox(
        "Select recommendation model",
        fitted_models,
        help="Choose which model to use for recommendations"
    )
    
    # Get recommendations
    if st.button("Get Recommendations", type="primary"):
        try:
            recommendations = system.get_recommendations(
                selected_user,
                selected_model,
                n_recommendations
            )
            
            if not recommendations:
                st.warning("No recommendations available for this user")
                return
            
            # Display recommendations
            st.subheader(f"Recommendations for {selected_user}")
            
            # Create recommendations dataframe
            rec_df = pd.DataFrame(recommendations, columns=['Item ID', 'Score'])
            
            # Merge with item information
            rec_df = rec_df.merge(items_df, left_on='Item ID', right_on='item_id', how='left')
            rec_df = rec_df[['Item ID', 'title', 'category', 'genre', 'Score']]
            rec_df.columns = ['Item ID', 'Title', 'Category', 'Genre', 'Score']
            
            # Display table
            st.dataframe(rec_df, use_container_width=True)
            
            # Show user's history
            st.subheader("User's Interaction History")
            user_history = interactions_df[interactions_df['user_id'] == selected_user]
            user_history = user_history.merge(items_df, on='item_id', how='left')
            user_history = user_history[['item_id', 'title', 'category', 'rating', 'timestamp']]
            user_history.columns = ['Item ID', 'Title', 'Category', 'Rating', 'Timestamp']
            
            st.dataframe(user_history, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error getting recommendations: {e}")

def show_item_similarity(system):
    """Show item similarity interface."""
    st.header("Item Similarity")
    
    # Load data
    try:
        interactions_df, items_df, users_df = system.data_loader.load_data()
        unique_items = items_df['item_id'].unique()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return
    
    # Item selection
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_item = st.selectbox(
            "Select an item",
            unique_items,
            help="Choose an item to find similar items"
        )
    
    with col2:
        n_similar = st.slider(
            "Number of similar items",
            min_value=5,
            max_value=20,
            value=10,
            step=1
        )
    
    # Model selection for similarity
    similarity_models = ['tfidf', 'category']
    available_models = [name for name in similarity_models if name in system.models and getattr(system.models[name], 'is_fitted', False)]
    
    if not available_models:
        st.error("No similarity models available")
        return
    
    selected_model = st.selectbox(
        "Select similarity model",
        available_models,
        help="Choose which model to use for finding similar items"
    )
    
    # Get similar items
    if st.button("Find Similar Items", type="primary"):
        try:
            similar_items = system.get_similar_items(
                selected_item,
                selected_model,
                n_similar
            )
            
            if not similar_items:
                st.warning("No similar items found")
                return
            
            # Display similar items
            st.subheader(f"Items Similar to {selected_item}")
            
            # Create similar items dataframe
            sim_df = pd.DataFrame(similar_items, columns=['Item ID', 'Similarity Score'])
            
            # Merge with item information
            sim_df = sim_df.merge(items_df, left_on='Item ID', right_on='item_id', how='left')
            sim_df = sim_df[['Item ID', 'title', 'category', 'genre', 'Similarity Score']]
            sim_df.columns = ['Item ID', 'Title', 'Category', 'Genre', 'Similarity Score']
            
            # Display table
            st.dataframe(sim_df, use_container_width=True)
            
            # Show selected item info
            st.subheader("Selected Item Information")
            item_info = items_df[items_df['item_id'] == selected_item].iloc[0]
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Title", item_info['title'])
            
            with col2:
                st.metric("Category", item_info['category'])
            
            with col3:
                st.metric("Genre", item_info['genre'])
            
            st.text(f"Description: {item_info['description']}")
            
        except Exception as e:
            st.error(f"Error finding similar items: {e}")

def show_model_comparison(system):
    """Show model comparison results."""
    st.header("Model Comparison")
    
    if not system.results:
        st.error("No evaluation results available")
        return
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(system.results).T
    
    # Display results table
    st.subheader("Evaluation Results")
    st.dataframe(results_df.round(4), use_container_width=True)
    
    # Create visualizations
    st.subheader("Performance Visualization")
    
    # Select metrics to plot
    metric_options = [col for col in results_df.columns if '@' in col]
    selected_metrics = st.multiselect(
        "Select metrics to visualize",
        metric_options,
        default=metric_options[:3] if metric_options else []
    )
    
    if selected_metrics:
        # Create subplots
        fig = make_subplots(
            rows=len(selected_metrics),
            cols=1,
            subplot_titles=selected_metrics,
            vertical_spacing=0.1
        )
        
        for i, metric in enumerate(selected_metrics):
            fig.add_trace(
                go.Bar(
                    x=results_df.index,
                    y=results_df[metric],
                    name=metric,
                    showlegend=False
                ),
                row=i+1,
                col=1
            )
        
        fig.update_layout(
            height=300 * len(selected_metrics),
            title_text="Model Performance Comparison",
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Best model for each metric
        st.subheader("Best Model per Metric")
        best_models = results_df.idxmax()
        
        for metric in selected_metrics:
            best_model = best_models[metric]
            best_score = results_df.loc[best_model, metric]
            st.metric(f"Best {metric}", f"{best_model} ({best_score:.4f})")

def show_data_analysis(system):
    """Show data analysis and visualizations."""
    st.header("Data Analysis")
    
    # Load data
    try:
        interactions_df, items_df, users_df = system.data_loader.load_data()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return
    
    # Data overview
    st.subheader("Dataset Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Total Users", len(interactions_df['user_id'].unique()))
        st.metric("Total Items", len(interactions_df['item_id'].unique()))
        st.metric("Total Interactions", len(interactions_df))
    
    with col2:
        st.metric("Average Rating", f"{interactions_df['rating'].mean():.2f}")
        st.metric("Rating Std", f"{interactions_df['rating'].std():.2f}")
        st.metric("Sparsity", f"{1 - len(interactions_df) / (len(interactions_df['user_id'].unique()) * len(interactions_df['item_id'].unique())):.2%}")
    
    # Rating distribution
    st.subheader("Rating Distribution")
    rating_counts = interactions_df['rating'].value_counts().sort_index()
    
    fig = px.bar(
        x=rating_counts.index,
        y=rating_counts.values,
        title="Distribution of Ratings",
        labels={'x': 'Rating', 'y': 'Count'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Category distribution
    if 'category' in items_df.columns:
        st.subheader("Item Category Distribution")
        category_counts = items_df['category'].value_counts()
        
        fig = px.pie(
            values=category_counts.values,
            names=category_counts.index,
            title="Distribution of Item Categories"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # User activity
    st.subheader("User Activity")
    user_activity = interactions_df['user_id'].value_counts()
    
    fig = px.histogram(
        x=user_activity.values,
        title="Distribution of User Activity (Interactions per User)",
        labels={'x': 'Number of Interactions', 'y': 'Number of Users'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Item popularity
    st.subheader("Item Popularity")
    item_popularity = interactions_df['item_id'].value_counts()
    
    fig = px.histogram(
        x=item_popularity.values,
        title="Distribution of Item Popularity (Interactions per Item)",
        labels={'x': 'Number of Interactions', 'y': 'Number of Items'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Top items
    st.subheader("Most Popular Items")
    top_items = item_popularity.head(10)
    top_items_df = pd.DataFrame({
        'Item ID': top_items.index,
        'Interactions': top_items.values
    })
    top_items_df = top_items_df.merge(items_df, left_on='Item ID', right_on='item_id', how='left')
    top_items_df = top_items_df[['Item ID', 'title', 'category', 'Interactions']]
    top_items_df.columns = ['Item ID', 'Title', 'Category', 'Interactions']
    
    st.dataframe(top_items_df, use_container_width=True)

if __name__ == "__main__":
    main()
