import streamlit as st
from pipeline.pipeline import AnimeREcommendationPipeline
from dotenv import load_dotenv

st.set_page_config(page_title="Anime Recommendation System")

load_dotenv()

@st.cache_resource
def get_recommendation_pipeline():
    pipeline = AnimeREcommendationPipeline()
    return pipeline

pipe_line = get_recommendation_pipeline()
st.title("Anime Recommendation System")
user_query = st.text_input("Enter an anime description or title to get recommendations. ex: light hearted with school setup")
if user_query:
    with st.spinner("Generating recommendations..."):
        recommendations = pipe_line.recommend(user_query)
        print(recommendations)
        st.subheader("Recommended Animes:")
        st.write(recommendations)
            