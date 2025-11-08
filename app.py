import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np  # Add this missing import
from use_skin_system import CompleteSkinProductSystem
from PIL import Image
import os
import json  # Add this missing import

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(page_title="AI Skin Type & Skincare Recommendation", layout="wide")

# ============================================================
# HEADER AND NAVIGATION
# ============================================================
st.title("AI Skin Type Detection & Skincare Recommendation System")
st.markdown("""
Welcome to the **AI-powered skincare recommendation app**.  
Upload your **face image** to detect your **skin type**, explore **EDA** of skincare data, and get **personalized recommendations**.  
""")

# Sidebar Navigation
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to:", ["📊 EDA", "🧴 Skin Type Detection"])

# ============================================================
# DATA LOADING AND SYSTEM INITIALIZATION
# ============================================================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("skincare_products_clean.csv")
        df.columns = df.columns.str.strip()
        return df
    except FileNotFoundError:
        st.error("Dataset file 'skincare_products_clean.csv' not found!")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

@st.cache_resource
def load_skin_system():
    try:
        return CompleteSkinProductSystem(skin_model_path="./skin_type_model")
    except Exception as e:
        st.error(f"Error loading skin system: {e}")
        return None

# Load data and system
data = load_data()
system = load_skin_system()

# Check if data loaded successfully
if data.empty:
    st.error("No data available. Please check your dataset file.")
    st.stop()

# ============================================================
# EDA SECTION
# ============================================================
if page == "📊 EDA":
    st.header("📊 Exploratory Data Analysis (EDA)")
    st.markdown("Let's explore the skincare products dataset with comprehensive analysis.")

    # --------------------------------------------------------
    # Basic Dataset Overview
    # --------------------------------------------------------
    st.subheader("📋 Dataset Overview")
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Products", len(data))
    with col2:
        st.metric("Total Columns", len(data.columns))
    with col3:
        st.metric("Missing Values", data.isnull().sum().sum())
    with col4:
        st.metric("Unique Products", data['product_name'].nunique() if 'product_name' in data.columns else "N/A")

    # Dataset preview
    st.subheader("📋 Dataset Preview")
    st.dataframe(data.head(10))

    # --------------------------------------------------------
    # Missing Values Analysis
    # --------------------------------------------------------
    st.subheader("🔍 Missing Values Analysis")
    
    try:
        missing_data = data.isnull().sum()
        missing_percentage = (missing_data / len(data)) * 100
        missing_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Missing Percentage': missing_percentage.values
        }).sort_values('Missing Percentage', ascending=False)
        
        if missing_df['Missing Count'].sum() > 0:
            fig, ax = plt.subplots(figsize=(12, 6))
            bars = ax.bar(missing_df['Column'], missing_df['Missing Percentage'])
            ax.set_title("Missing Values by Column")
            ax.set_xlabel("Columns")
            ax.set_ylabel("Missing Percentage (%)")
            plt.xticks(rotation=45, ha='right')
            
            # Add percentage labels on bars
            for bar, pct in zip(bars, missing_df['Missing Percentage']):
                if pct > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'{pct:.1f}%', ha='center', va='bottom')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()  # Close figure to free memory
            st.dataframe(missing_df[missing_df['Missing Count'] > 0])
        else:
            st.success("✅ No missing values found in the dataset!")
    except Exception as e:
        st.error(f"Error in missing values analysis: {e}")

    # --------------------------------------------------------
    # Product Type Analysis
    # --------------------------------------------------------
    if 'product_type' in data.columns:
        st.subheader("🧴 Product Type Distribution")
        
        try:
            if not data['product_type'].isna().all():
                product_counts = data['product_type'].value_counts()
                
                # Charts side by side
                col1, col2 = st.columns(2)
                
                with col1:
                    fig, ax = plt.subplots(figsize=(10, 8))
                    colors = plt.cm.Set3(range(len(product_counts)))
                    wedges, texts, autotexts = ax.pie(product_counts.values, labels=product_counts.index, 
                                                     autopct='%1.1f%%', colors=colors, startangle=90)
                    ax.set_title("Product Type Distribution (Pie Chart)")
                    plt.setp(autotexts, size=8, weight="bold")
                    st.pyplot(fig)
                    plt.close()
                
                with col2:
                    fig, ax = plt.subplots(figsize=(10, 8))
                    sns.barplot(x=product_counts.values, y=product_counts.index, ax=ax, palette="viridis")
                    ax.set_title("Product Type Distribution (Bar Chart)")
                    ax.set_xlabel("Count")
                    
                    # Add count labels on bars
                    for i, v in enumerate(product_counts.values):
                        ax.text(v + 0.1, i, str(v), va='center')
                    
                    st.pyplot(fig)
                    plt.close()
                
                # Statistics table
                st.write("**Product Type Statistics:**")
                st.dataframe(product_counts.reset_index().rename(columns={'index': 'Product Type', 'product_type': 'Count'}))
                
            else:
                st.warning("No product type data available")
        except Exception as e:
            st.error(f"Error creating product type analysis: {e}")

    # --------------------------------------------------------
    # Brand Analysis
    # --------------------------------------------------------
    if 'product_name' in data.columns:
        st.subheader("🏷️ Brand Analysis")
        
        try:
            data_copy = data.copy()
            
            def extract_brand(product_name):
                if pd.isna(product_name):
                    return "Unknown"
                
                name = str(product_name).strip()
                
                # Common brand extraction patterns
                brand_indicators = ['by ', 'from ', '- ']
                for indicator in brand_indicators:
                    if indicator in name.lower():
                        parts = name.lower().split(indicator)
                        if len(parts) > 1:
                            return parts[1].split()[0].title()
                
                # Take first word as brand (fallback)
                return name.split()[0] if name else "Unknown"
            
            data_copy['brand'] = data_copy['product_name'].apply(extract_brand)
            brand_counts = data_copy['brand'].value_counts()
            top_brands = brand_counts.head(15)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Top 15 Brands by Product Count**")
                fig, ax = plt.subplots(figsize=(12, 8))
                sns.barplot(y=top_brands.index, x=top_brands.values, ax=ax, palette="plasma")
                ax.set_title("Top 15 Brands by Number of Products")
                ax.set_xlabel("Number of Products")
                
                # Add count labels
                for i, v in enumerate(top_brands.values):
                    ax.text(v + 0.1, i, str(v), va='center')
                
                st.pyplot(fig)
                plt.close()
            
            with col2:
                st.write("**Brand Diversity Metrics**")
                total_brands = len(brand_counts)
                avg_products_per_brand = brand_counts.mean()
                brand_diversity = brand_counts.std()
                
                st.metric("Total Unique Brands", total_brands)
                st.metric("Avg Products per Brand", f"{avg_products_per_brand:.1f}")
                st.metric("Brand Diversity (std)", f"{brand_diversity:.1f}")
                
                # Brand concentration analysis
                top_5_share = (top_brands.head(5).sum() / len(data)) * 100
                st.metric("Top 5 Brands Market Share", f"{top_5_share:.1f}%")
                
                # Brand distribution table
                st.write("**Brand Distribution:**")
                st.dataframe(top_brands.head(10).reset_index().rename(columns={'index': 'Brand', 'brand': 'Products'}))
            
        except Exception as e:
            st.error(f"Error in brand analysis: {e}")

    # --------------------------------------------------------
    # Price Analysis
    # --------------------------------------------------------
    if 'price' in data.columns:
        st.subheader("💰 Price Analysis")
        
        try:
            def clean_price(price_str):
                if pd.isna(price_str):
                    return None
                
                price_str = str(price_str).lower()
                # Remove common currency symbols and text
                for symbol in ['£', '$', '€', 'gbp', 'usd', 'eur', ',', ' ']:
                    price_str = price_str.replace(symbol, '')
                
                # Extract numeric value
                import re
                numbers = re.findall(r'\d+\.?\d*', price_str)
                if numbers:
                    return float(numbers[0])
                return None
            
            data_copy = data.copy()
            data_copy['clean_price'] = data_copy['price'].apply(clean_price)
            price_data = data_copy['clean_price'].dropna()
            
            if not price_data.empty:
                col1, col2 = st.columns(2)
                
                with col1:
                    # Price distribution histogram
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.hist(price_data, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
                    ax.set_title("Price Distribution")
                    ax.set_xlabel("Price (£)")
                    ax.set_ylabel("Frequency")
                    ax.axvline(price_data.mean(), color='red', linestyle='--', label=f'Mean: £{price_data.mean():.2f}')
                    ax.axvline(price_data.median(), color='green', linestyle='--', label=f'Median: £{price_data.median():.2f}')
                    ax.legend()
                    st.pyplot(fig)
                    plt.close()
                
                with col2:
                    # Price box plot
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.boxplot(y=price_data, ax=ax, color='lightcoral')
                    ax.set_title("Price Distribution (Box Plot)")
                    ax.set_ylabel("Price (£)")
                    st.pyplot(fig)
                    plt.close()
                
                # Price statistics
                st.write("**📊 Price Statistics:**")
                price_stats = {
                    'Mean': f"£{price_data.mean():.2f}",
                    'Median': f"£{price_data.median():.2f}",
                    'Min': f"£{price_data.min():.2f}",
                    'Max': f"£{price_data.max():.2f}",
                    'Std Dev': f"£{price_data.std():.2f}",
                    'Q1 (25%)': f"£{price_data.quantile(0.25):.2f}",
                    'Q3 (75%)': f"£{price_data.quantile(0.75):.2f}"
                }
                
                cols = st.columns(len(price_stats))
                for col, (stat, value) in zip(cols, price_stats.items()):
                    col.metric(stat, value)
                
                # Price by product type
                if 'product_type' in data.columns:
                    st.write("**💰 Price by Product Type:**")
                    data_with_price = data_copy.dropna(subset=['clean_price', 'product_type'])
                    
                    if not data_with_price.empty:
                        fig, ax = plt.subplots(figsize=(12, 8))
                        sns.boxplot(data=data_with_price, x='product_type', y='clean_price', ax=ax)
                        ax.set_title("Price Distribution by Product Type")
                        ax.set_xlabel("Product Type")
                        ax.set_ylabel("Price (£)")
                        plt.xticks(rotation=45, ha='right')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                        
                        # Price summary by product type
                        price_by_type = data_with_price.groupby('product_type')['clean_price'].agg(['mean', 'median', 'min', 'max', 'count']).round(2)
                        price_by_type.columns = ['Mean Price (£)', 'Median Price (£)', 'Min Price (£)', 'Max Price (£)', 'Product Count']
                        st.dataframe(price_by_type.sort_values('Mean Price (£)', ascending=False))
            
            else:
                st.warning("Could not parse price data for analysis")
                
        except Exception as e:
            st.error(f"Error in price analysis: {e}")

    # --------------------------------------------------------
    # Advanced Product Similarity Analysis
    # --------------------------------------------------------
    st.subheader("🔗 Advanced Product Similarity Analysis (t-SNE Visualization)")
    
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.manifold import TSNE
        from sklearn.metrics.pairwise import cosine_similarity
        
        if 'product_name' in data.columns:
            st.write("**Interactive Product Mapping:** Explore how products cluster based on name similarity")
            
            # Prepare data
            product_names = data['product_name'].dropna().astype(str).str.lower()
            product_types = data.loc[product_names.index, 'product_type'].fillna('Unknown') if 'product_type' in data.columns else pd.Series(['Unknown'] * len(product_names))
            
            if len(product_names) > 10:
                with st.spinner("Computing t-SNE embeddings and similarity analysis..."):
                    # Create TF-IDF vectors
                    vectorizer = TfidfVectorizer(max_features=100, stop_words='english', ngram_range=(1, 2))
                    tfidf_matrix = vectorizer.fit_transform(product_names)
                    
                    # Apply t-SNE for 2D visualization
                    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(product_names)-1), max_iter=1000)
                    tsne_results = tsne.fit_transform(tfidf_matrix.toarray())
                    
                    # Create visualization dataframe
                    viz_data = pd.DataFrame({
                        'X': tsne_results[:, 0],
                        'Y': tsne_results[:, 1],
                        'product_name': product_names.values,
                        'product_type': product_types.values,
                        'price': data.loc[product_names.index, 'price'].values if 'price' in data.columns else ['N/A'] * len(product_names)
                    })
                    
                    # Create color mapping for product types
                    unique_types = viz_data['product_type'].unique()
                    color_map = {ptype: plt.cm.tab20(i % 20) for i, ptype in enumerate(unique_types)}
                    
                    # Main t-SNE visualization
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        fig, ax = plt.subplots(figsize=(14, 10))
                        
                        # Plot each product type with different colors
                        for ptype in unique_types:
                            mask = viz_data['product_type'] == ptype
                            subset = viz_data[mask]
                            color = color_map[ptype]
                            ax.scatter(subset['X'], subset['Y'], 
                                     label=ptype, 
                                     s=100, 
                                     alpha=0.7, 
                                     c=[color],
                                     edgecolors='black',
                                     linewidth=0.5)
                        
                        ax.set_xlabel('t-SNE Component 1', fontsize=12, fontweight='bold')
                        ax.set_ylabel('t-SNE Component 2', fontsize=12, fontweight='bold')
                        ax.set_title('Product Similarity Map (t-SNE Visualization)\nEach point = Product, Proximity = Similarity', 
                                   fontsize=14, fontweight='bold')
                        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
                        ax.grid(True, alpha=0.3)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    
                    with col2:
                        st.write("**📊 Visualization Insights:**")
                        st.info("""
                        🎯 **How to read this map:**
                        - **Position**: Each dot is a product
                        - **Close dots**: Similar products (same type/name patterns)
                        - **Colors**: Different product categories
                        - **Clusters**: Product types naturally group together
                        """)
                        
                        st.write("**Product Type Distribution:**")
                        type_counts = viz_data['product_type'].value_counts()
                        for ptype, count in type_counts.items():
                            st.write(f"• **{ptype}**: {count} products")
            else:
                st.warning("Need more than 10 products for t-SNE analysis")
                    
        else:
            st.error("Product names column not found in dataset")
            
    except ImportError:
        st.error("scikit-learn not installed. Please install it to use t-SNE analysis.")
    except Exception as e:
        st.error(f"Error in advanced similarity analysis: {e}")

    # --------------------------------------------------------
    # Statistical Insights and Data Quality
    # --------------------------------------------------------
    st.subheader("📈 Statistical Insights")
    
    try:
        # Check for numerical columns first
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_columns) > 1:
            st.write("**🔗 Correlation Matrix (Numerical Features):**")
            corr_matrix = data[numeric_columns].corr()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                       square=True, linewidths=0.5, ax=ax)
            ax.set_title("Correlation Matrix of Numerical Features")
            st.pyplot(fig)
            plt.close()
            
        elif len(numeric_columns) == 1:
            st.info(f"Only one numerical column found: {numeric_columns[0]}. Need at least 2 for correlation analysis.")
        else:
            # Create numerical features if they don't exist
            st.write("**📊 Creating Numerical Features for Analysis:**")
            
            data_analysis = data.copy()
            
            # Price analysis (convert to numerical)
            if 'price' in data.columns:
                def extract_numeric_price(price_str):
                    if pd.isna(price_str):
                        return None
                    price_str = str(price_str).lower()
                    for symbol in ['£', '$', '€', 'gbp', 'usd', 'eur', ',', ' ']:
                        price_str = price_str.replace(symbol, '')
                    import re
                    numbers = re.findall(r'\d+\.?\d*', price_str)
                    return float(numbers[0]) if numbers else None
                
                data_analysis['price_numeric'] = data_analysis['price'].apply(extract_numeric_price)
            
            # Product name length
            if 'product_name' in data.columns:
                data_analysis['name_length'] = data_analysis['product_name'].str.len()
            
            # Ingredients count
            if 'ingredients' in data.columns:
                data_analysis['ingredient_count'] = data_analysis['ingredients'].str.count(',') + 1
                data_analysis['ingredient_count'] = data_analysis['ingredient_count'].fillna(0)
            
            # Now try correlation with new features
            numeric_cols = data_analysis.select_dtypes(include=[np.number]).columns.tolist()
            
            if len(numeric_cols) > 1:
                st.write(f"**📈 Enhanced Correlation Analysis ({len(numeric_cols)} numerical features):**")
                
                corr_matrix = data_analysis[numeric_cols].corr()
                
                fig, ax = plt.subplots(figsize=(12, 8))
                mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
                sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                           square=True, linewidths=0.5, ax=ax, fmt='.2f')
                ax.set_title("Enhanced Correlation Matrix")
                plt.xticks(rotation=45, ha='right')
                plt.yticks(rotation=0)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            else:
                st.info("Unable to create enough numerical features for correlation analysis.")
    
    except Exception as e:
        st.error(f"Error in enhanced statistical analysis: {e}")

    # --------------------------------------------------------
    # REAL Model Analysis Section
    # --------------------------------------------------------
    st.markdown("---")
    st.subheader("🤖 AI Model Analysis")
    
    if system is not None:
        st.write("**Real AI Skin Type Detection Model Information:**")
        
        try:
            model_path = "./skin_type_model"
            
            # Load model configuration
            config_path = os.path.join(model_path, "config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    model_config = json.load(f)
                
                st.write("**🏗️ Model Configuration:**")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Model Architecture", model_config.get('_name_or_path', 'Unknown'))
                    st.metric("Model Type", model_config.get('model_type', 'Vision Transformer'))
                    st.metric("Number of Labels", model_config.get('num_labels', 3))
                    
                    if 'image_size' in model_config:
                        st.metric("Input Image Size", f"{model_config['image_size']}x{model_config['image_size']}")
                
                with col2:
                    if 'hidden_size' in model_config:
                        st.metric("Hidden Size", model_config['hidden_size'])
                    if 'num_attention_heads' in model_config:
                        st.metric("Attention Heads", model_config['num_attention_heads'])
                    if 'num_hidden_layers' in model_config:
                        st.metric("Hidden Layers", model_config['num_hidden_layers'])
                
                # Display label mappings
                if 'id2label' in model_config:
                    st.write("**🎯 Skin Type Classes:**")
                    id2label = model_config['id2label']
                    for class_id, class_name in id2label.items():
                        st.write(f"• **{class_id}:** {class_name.title()}")
            
            # Model performance summary
            st.write("**🎯 Model Performance Summary:**")
            
            if 'id2label' in model_config:
                classes = list(model_config['id2label'].values())
                
                st.info(f"""
                **Model Overview:**
                - **Architecture**: {model_config.get('model_type', 'Vision Transformer')} 
                - **Classes**: {', '.join([c.title() for c in classes])}
                - **Input Size**: {model_config.get('image_size', 224)}x{model_config.get('image_size', 224)} pixels
                - **Fine-tuned**: Yes
                
                This model has been trained to classify skin types from facial images using computer vision.
                """)
            
        except Exception as e:
            st.error(f"Error reading model configuration: {e}")
    
    else:
        st.error("❌ Skin detection system not loaded. Cannot perform model analysis.")
        st.info("💡 Please ensure the model files are properly loaded to see detailed model analysis.")

    # Data quality metrics
    st.write("**📊 Data Quality Summary:**")
    quality_metrics = {
        'Completeness': f"{(1 - data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100:.1f}%",
        'Unique Products': f"{data['product_name'].nunique() if 'product_name' in data.columns else 'N/A'}",
        'Duplicate Rows': f"{data.duplicated().sum()}",
        'Data Types': f"{len(data.dtypes.unique())} different types"
    }
    
    cols = st.columns(len(quality_metrics))
    for col, (metric, value) in zip(cols, quality_metrics.items()):
        col.metric(metric, value)

# ============================================================
# SKIN TYPE DETECTION SECTION
# ============================================================
elif page == "🧴 Skin Type Detection":
    st.header("🧴 Detect Your Skin Type")

    if system is None:
        st.error("Skin detection system not available. Please check your model files.")
    else:
        # Analyze products if not done already
        if not hasattr(system, 'products_df') or system.products_df is None:
            with st.spinner("Analyzing product database..."):
                try:
                    system.analyze_product_database("skincare_products_clean.csv")
                except Exception as e:
                    st.error(f"Error analyzing products: {e}")

        # --------------------------------------------------------
        # Image Upload and Processing
        # --------------------------------------------------------
        uploaded_file = st.file_uploader("Upload a clear face image", type=['jpg', 'jpeg', 'png'])

        if uploaded_file:
            try:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Uploaded Image", use_container_width=True)

                st.write("🔍 Analyzing your skin type...")
                with st.spinner("Detecting skin type..."):
                    # Save uploaded image temporarily
                    image_path = "temp_image.jpg"
                    image.save(image_path)
                    
                    # Get prediction
                    result = system.predict_skin_type_from_image(image_path)
                    
                    # Clean up temporary file
                    if os.path.exists(image_path):
                        os.remove(image_path)

                if result:
                    # --------------------------------------------------------
                    # Display Skin Type Results
                    # --------------------------------------------------------
                    st.success(f"**Detected Skin Type:** {result['skin_type'].upper()}")
                    st.metric("Confidence", f"{result['confidence']*100:.2f}%")

                    # Create two columns for results
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.subheader("📊 Prediction Probabilities")
                        probs_df = pd.DataFrame.from_dict(result['all_probabilities'], orient='index', columns=['Probability'])
                        st.bar_chart(probs_df)
                        
                        # Show detailed probabilities
                        st.subheader("Detailed Probabilities")
                        for skin_type_name, prob in result['all_probabilities'].items():
                            st.write(f"**{skin_type_name.title()}:** {prob*100:.2f}%")
                    
                    with col2:
                        # --------------------------------------------------------
                        # Recommendation Customization
                        # --------------------------------------------------------
                        st.subheader("🎯 Customize Recommendations")
                        
                        concerns = st.multiselect(
                            "Select any skin concerns (optional):",
                            ["Acne", "Aging", "Brightening", "Sun Protection", "Sensitive", "Redness"],
                            help="Choose concerns to get more targeted recommendations"
                        )
                        
                        max_price = st.number_input(
                            "Maximum price (£):", 
                            min_value=0, 
                            value=50, 
                            step=5,
                            help="Set your budget limit"
                        )
                        
                        top_n = st.slider(
                            "Number of recommendations:", 
                            min_value=3, 
                            max_value=15, 
                            value=5,
                            help="How many products to recommend"
                        )

                    # --------------------------------------------------------
                    # Product Recommendations
                    # --------------------------------------------------------
                    st.markdown("---")
                    st.header("🛍️ Recommended Products for Your Skin Type")
                    
                    if hasattr(system, 'products_df') and system.products_df is not None:
                        with st.spinner("Finding perfect products for your skin..."):
                            try:
                                # Get recommendations for detected skin type
                                detected_skin_type = result['skin_type']
                                
                                recs = system.recommend_products_for_skin_type(
                                    skin_type=detected_skin_type, 
                                    concerns=concerns, 
                                    max_price=max_price, 
                                    top_n=top_n
                                )
                                
                                if not recs.empty:
                                    st.success(f"Found {len(recs)} products perfect for your **{detected_skin_type.upper()}** skin!")
                                    
                                    # Display recommendations in a nice format
                                    for i, (_, row) in enumerate(recs.iterrows(), 1):
                                        with st.expander(f"💧 {i}. {row['product_name']}", expanded=i<=3):
                                            col1, col2 = st.columns(2)
                                            
                                            with col1:
                                                st.write(f"💰 **Price:** {row['price']}")
                                                st.write(f"🏷️ **Type:** {row['product_type']}")
                                                
                                                # Show why it's recommended
                                                reasons = []
                                                if hasattr(row, 'suitable_oily') and row.get('suitable_oily', False) and detected_skin_type.lower() == 'oily':
                                                    reasons.append("✓ Perfect for oily skin")
                                                elif hasattr(row, 'suitable_dry') and row.get('suitable_dry', False) and detected_skin_type.lower() == 'dry':
                                                    reasons.append("✓ Perfect for dry skin")
                                                elif hasattr(row, 'suitable_normal') and row.get('suitable_normal', False) and detected_skin_type.lower() == 'normal':
                                                    reasons.append("✓ Perfect for normal skin")
                                                
                                                # Add confidence-based reasoning
                                                confidence_level = result['confidence'] * 100
                                                if confidence_level > 80:
                                                    reasons.append(f"✓ High confidence match ({confidence_level:.1f}%)")
                                                elif confidence_level > 60:
                                                    reasons.append(f"✓ Good confidence match ({confidence_level:.1f}%)")
                                                
                                                if reasons:
                                                    st.write("**Why recommended:**")
                                                    for reason in reasons:
                                                        st.write(f"  {reason}")
                                            
                                            with col2:
                                                # Show benefits
                                                benefits = []
                                                if hasattr(row, 'treats_acne') and row.get('treats_acne', False): 
                                                    benefits.append("🎯 Acne treatment")
                                                if hasattr(row, 'anti_aging') and row.get('anti_aging', False): 
                                                    benefits.append("🕐 Anti-aging")
                                                if hasattr(row, 'brightening') and row.get('brightening', False): 
                                                    benefits.append("✨ Brightening")
                                                if hasattr(row, 'sun_protection') and row.get('sun_protection', False): 
                                                    benefits.append("☀️ Sun protection")
                                                if hasattr(row, 'suitable_sensitive') and row.get('suitable_sensitive', False): 
                                                    benefits.append("🤲 Gentle formula")
                                                if hasattr(row, 'reduces_redness') and row.get('reduces_redness', False): 
                                                    benefits.append("🌸 Reduces redness")
                                                
                                                if benefits:
                                                    st.write("**Additional benefits:**")
                                                    for benefit in benefits:
                                                        st.write(f"  {benefit}")
                                                else:
                                                    st.write("**Key features:**")
                                                    st.write(f"  • Suitable for {detected_skin_type} skin")
                                                    st.write(f"  • {row['product_type'].lower()} formula")
                                            
                                            # Ingredients (truncated)
                                            if 'ingredients' in row and pd.notna(row.get('ingredients')):
                                                ingredients_text = str(row['ingredients'])
                                                if len(ingredients_text) > 200:
                                                    ingredients_text = ingredients_text[:200] + "..."
                                                st.write(f"🌿 **Key Ingredients:** {ingredients_text}")
                                            
                                            # Product link
                                            if 'product_url' in row and pd.notna(row.get('product_url')):
                                                st.markdown(f"[🛒 **Buy Now**]({row['product_url']})")
                                    
                                    # Add some helpful tips
                                    st.markdown("---")
                                    st.info("💡 **Tip:** Consider patch testing new products first!")
                                    
                                else:
                                    st.warning(f"No suitable products found for {detected_skin_type} skin under these criteria.")
                                    st.info("💡 Try adjusting your filters (increase price range, remove concerns) to see more options.")
                                    
                            except Exception as e:
                                st.error(f"Error getting recommendations: {e}")
                    else:
                        st.error("Product database not available for recommendations.")
                        
                else:
                    st.error("Could not detect skin type. Please try a clearer image.")
                    st.info("💡 **Tips for better results:**\n- Use good lighting\n- Face should be clearly visible\n- Avoid heavy makeup\n- Try a front-facing photo")
                    
            except Exception as e:
                st.error(f"Error processing image: {e}")

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("*Powered by AI and machine learning for personalized skincare recommendations*")