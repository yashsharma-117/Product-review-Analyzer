import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io
from textblob import TextBlob

from utils import scrape_and_preprocess_data, clean_text, get_sentiment, get_emotion, train_ml_model, predict_ml_sentiment

# Set page configuration
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI Enhancements
st.markdown("""
    <style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: bold;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #666;
    }
    </style>
""", unsafe_allow_html=True)

# --- AUTHENTICATION SYSTEM ---
USERS = {
    "admin": "1234",
    "yash_sharma": "@1234"
}

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False

def login():
    st.title("🔒 Login to Sentiment Analysis Dashboard")
    
    # Center the login form
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit_button = st.form_submit_button("Login")
            
            if submit_button:
                if not username or not password:
                    st.error("Please enter both username and password.")
                elif username in USERS and USERS[username] == password:
                    st.session_state['logged_in'] = True
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

if not st.session_state['logged_in']:
    login()
    st.stop()

def logout():
    st.session_state['logged_in'] = False

# --- MAIN DASHBOARD ---
st.sidebar.button("Logout", on_click=logout)
st.sidebar.markdown("---")

# Application Title
st.title("📊 Product Sentiment Analysis Dashboard")
st.markdown("Analyze customer reviews, extract sentiments, and uncover valuable insights.")

# Data Loading with Spinner
@st.cache_data
def load_data():
    return scrape_and_preprocess_data()

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Refresh Data"):
    load_data.clear()
    st.rerun()

with st.spinner("Scraping and processing dataset..."):
    df = load_data()

if df is None or df.empty:
    st.error("Error: Failed to fetch dataset from the web source.")
    st.stop()

# Train ML Model
@st.cache_resource
def get_trained_model(_data):
    return train_ml_model(_data)

ml_model = get_trained_model(df)

# Sidebar Filters
st.sidebar.header("🔍 Filters")

# Date Filter
min_date = df['date'].min()
max_date = df['date'].max()

if pd.notnull(min_date) and pd.notnull(max_date):
    date_range = st.sidebar.date_input(
        "Select Date Range",
        [min_date, max_date],
        min_value=min_date,
        max_value=max_date
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    elif isinstance(date_range, tuple) and len(date_range) == 1:
        start_date, end_date = date_range[0], date_range[0]
    else:
        start_date, end_date = None, None
else:
    start_date, end_date = None, None

# Product Filter
products = ["All"] + sorted(df['product_name'].dropna().unique().tolist())
selected_product = st.sidebar.selectbox("Filter by Product", products)

# Sentiment Filter
sentiments = ["All"] + sorted(df['sentiment'].dropna().unique().tolist())
selected_sentiment = st.sidebar.selectbox("Filter by Sentiment", sentiments)

# Apply Filters
filtered_df = df.copy()
if start_date and end_date:
    filtered_df = filtered_df[(filtered_df['date'] >= start_date) & (filtered_df['date'] <= end_date)]
if selected_product != "All":
    filtered_df = filtered_df[filtered_df['product_name'] == selected_product]
if selected_sentiment != "All":
    filtered_df = filtered_df[filtered_df['sentiment'] == selected_sentiment]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Total Reviews Processed:** {len(df)}")
st.sidebar.markdown(f"**Filtered Reviews:** {len(filtered_df)}")

# Download Filtered Data
if not filtered_df.empty:
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.sidebar.download_button(
        label="⬇️ Download Filtered CSV",
        data=csv,
        file_name='filtered_reviews.csv',
        mime='text/csv',
    )

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📈 Dashboard", "🧠 Analysis", "💡 Insights", "⚡ Real-Time"])

# --- TAB 1: Dashboard ---
with tab1:
    st.header("Overview Metrics")
    
    if filtered_df.empty:
        st.warning("No data matches the selected filters.")
    else:
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Reviews", len(filtered_df))
        with col2:
            positive_count = len(filtered_df[filtered_df['sentiment'] == 'Positive'])
            perc_pos = (positive_count / len(filtered_df) * 100) if len(filtered_df) > 0 else 0
            st.metric("Positive Reviews", f"{perc_pos:.1f}%", f"{positive_count} total", delta_color="normal")
        with col3:
            avg_rating = filtered_df['rating'].mean()
            st.metric("Average Rating", f"{avg_rating:.2f} ⭐" if pd.notnull(avg_rating) else "N/A")
        with col4:
            negative_count = len(filtered_df[filtered_df['sentiment'] == 'Negative'])
            perc_neg = (negative_count / len(filtered_df) * 100) if len(filtered_df) > 0 else 0
            st.metric("Negative Reviews", f"{perc_neg:.1f}%", f"{negative_count} total", delta_color="inverse")
            
        st.markdown("---")
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.subheader("Sentiment Distribution")
            sentiment_counts = filtered_df['sentiment'].value_counts().reset_index()
            sentiment_counts.columns = ['Sentiment', 'Count']
            fig_bar = px.bar(sentiment_counts, x='Sentiment', y='Count', 
                             color='Sentiment', 
                             color_discrete_map={"Positive": "#2ca02c", "Neutral": "#7f7f7f", "Negative": "#d62728"},
                             text_auto=True)
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with col_chart2:
            st.subheader("Sentiment Proportion")
            fig_pie = px.pie(sentiment_counts, values='Count', names='Sentiment',
                             color='Sentiment',
                             color_discrete_map={"Positive": "#2ca02c", "Neutral": "#7f7f7f", "Negative": "#d62728"},
                             hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)
    
        st.subheader("Data Preview")
        st.dataframe(filtered_df[['review_id', 'product_name', 'review_text', 'rating', 'sentiment', 'predicted_emotion', 'date']].head(100), use_container_width=True)

# --- TAB 2: Analysis ---
with tab2:
    st.header("Deep Dive Analysis")
    
    if filtered_df.empty:
        st.warning("No data matches the selected filters.")
    else:
        col_a1, col_a2 = st.columns(2)
        
        with col_a1:
            st.subheader("Reviews Over Time (Daily)")
            daily_counts = filtered_df.groupby('date').size().reset_index(name='Review Count')
            fig_line = px.line(daily_counts, x='date', y='Review Count', markers=True)
            st.plotly_chart(fig_line, use_container_width=True)
            
        with col_a2:
            st.subheader("Reviews by Day of Week")
            if 'day' in filtered_df.columns:
                day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                day_counts = filtered_df['day'].value_counts().reindex(day_order).fillna(0).reset_index()
                day_counts.columns = ['Day', 'Count']
                fig_day = px.bar(day_counts, x='Day', y='Count', color='Count', color_continuous_scale='Blues')
                st.plotly_chart(fig_day, use_container_width=True)
            else:
                st.info("Day column not found in dataset.")
                
        st.markdown("---")
        
        st.subheader("Word Cloud of Reviews")
        text = " ".join(review for review in filtered_df['cleaned_text'] if isinstance(review, str))
        if len(text) > 10:
            wordcloud = WordCloud(width=800, height=400, background_color='white', max_words=100, colormap='viridis').generate(text)
            fig_wc, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis("off")
            st.pyplot(fig_wc)
        else:
            st.info("Not enough text data to generate Word Cloud.")
            
        st.markdown("---")
        st.subheader("Peak Review Hours")
        if 'hour' in filtered_df.columns:
            hour_counts = filtered_df['hour'].value_counts().sort_index().reset_index()
            hour_counts.columns = ['Hour', 'Review Count']
            fig_hour = px.line(hour_counts, x='Hour', y='Review Count', markers=True, 
                               labels={'Hour': 'Hour of Day (0-23)'})
            fig_hour.update_xaxes(tickmode='linear', tick0=0, dtick=1)
            st.plotly_chart(fig_hour, use_container_width=True)

# --- TAB 3: Insights ---
with tab3:
    st.header("Product Insights")
    
    if df.empty:
        st.warning("Dataset is empty.")
    else:
        if selected_product == "All":
            product_stats = filtered_df.groupby('product_name').agg(
                Total_Reviews=('review_id', 'count'),
                Average_Rating=('rating', 'mean')
            ).reset_index()
            
            # Add positive/negative sentiment percentages
            sentiment_crosstab = pd.crosstab(filtered_df['product_name'], filtered_df['sentiment'], normalize='index') * 100
            sentiment_crosstab = sentiment_crosstab.reset_index()
            
            # Merge stats
            product_insights = pd.merge(product_stats, sentiment_crosstab, on='product_name', how='left')
            
            col_i1, col_i2, col_i3 = st.columns(3)
            
            if not product_insights.empty and 'Positive' in product_insights.columns and 'Negative' in product_insights.columns:
                most_positive = product_insights.sort_values(by='Positive', ascending=False).iloc[0]
                most_negative = product_insights.sort_values(by='Negative', ascending=False).iloc[0]
                highest_rated = product_insights.sort_values(by='Average_Rating', ascending=False).iloc[0]
                
                with col_i1:
                    st.success(f"**Most Positive Product**\n\n🏆 {most_positive['product_name']}\n\n({most_positive.get('Positive', 0):.1f}% Positive)")
                with col_i2:
                    st.error(f"**Most Negative Product**\n\n📉 {most_negative['product_name']}\n\n({most_negative.get('Negative', 0):.1f}% Negative)")
                with col_i3:
                    st.info(f"**Highest Rated Product**\n\n⭐ {highest_rated['product_name']}\n\n({highest_rated['Average_Rating']:.2f}/5)")
                    
                st.subheader("Detailed Product Comparison")
                st.dataframe(
                    product_insights.style.background_gradient(cmap='Greens', subset=pd.IndexSlice[:, ['Positive']]).background_gradient(cmap='Reds', subset=pd.IndexSlice[:, ['Negative']]).format({'Average_Rating': '{:.2f}'}), 
                    use_container_width=True
                )
            else:
                st.info("Not enough data to calculate product insights.")
        else:
            st.info("Insights overview is best viewed when 'All' products are selected in the filter.")
            st.write(f"Currently viewing insights for **{selected_product}**.")
            if not filtered_df.empty:
                avg_rtg = filtered_df['rating'].mean()
                st.write(f"Average Rating: {avg_rtg:.2f} ⭐")
                st.write(f"Total Reviews: {len(filtered_df)}")


# --- TAB 4: Real-Time ---
with tab4:
    st.header("Real-Time Sentiment Analysis")
    st.write("Type a custom product review below to see instant sentiment and emotion predictions.")
    
    user_input = st.text_area("Enter product review:", height=150, placeholder="e.g., The quality of this product is absolutely amazing! Highly recommend it.")
    
    if st.button("Analyze Review", type="primary"):
        if user_input.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing text..."):
                # Rule-based / TextBlob predictions
                tb_sentiment = get_sentiment(user_input)
                tb_emotion = get_emotion(user_input)
                
                # ML Model prediction
                ml_pred = predict_ml_sentiment(ml_model, user_input)
                
                st.subheader("Analysis Results:")
                
                res_col1, res_col2, res_col3 = st.columns(3)
                
                with res_col1:
                    st.markdown("**Rule-Based Sentiment (TextBlob)**")
                    if tb_sentiment == "Positive":
                        st.success(f"{tb_sentiment} 👍")
                    elif tb_sentiment == "Negative":
                        st.error(f"{tb_sentiment} 👎")
                    else:
                        st.info(f"{tb_sentiment} 😐")
                        
                with res_col2:
                    st.markdown("**Detected Emotion**")
                    st.info(f"### {tb_emotion}")
                    
                with res_col3:
                    st.markdown("**ML Model Prediction (Naive Bayes)**")
                    if ml_pred == "Positive":
                        st.success(f"{ml_pred} 👍")
                    elif ml_pred == "Negative":
                        st.error(f"{ml_pred} 👎")
                    else:
                        st.info(f"{ml_pred} 😐")
                        
                st.markdown("---")
                blob = TextBlob(user_input)
                st.write(f"**Text Polarity Score:** {blob.sentiment.polarity:.2f} (Ranges from -1.0 to 1.0, where > 0 is positive)")
                st.write(f"**Text Subjectivity Score:** {blob.sentiment.subjectivity:.2f} (Ranges from 0.0 to 1.0, where 1.0 is highly subjective)")
