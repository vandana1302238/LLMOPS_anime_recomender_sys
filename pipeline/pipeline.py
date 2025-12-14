from src.vector_store import VectorStoreBuilder
from src.recommender import AnimeRecommender
from config.config import GROQ_API_KEY, MODEL_NAME
from utils.logger import get_logger
from utils.custom_exception import CustomException

logger = get_logger(name=__name__)

class AnimeREcommendationPipeline:
    def __init__(self, persist_dir = "chroma_db"):
        try:
            logger.info("Initializing Animer recommendation pipeline")
            vector_builder = VectorStoreBuilder(csv_path="", persist_directory=persist_dir)
            
            retriever = vector_builder.load_vectorstore().as_retriever()
            self.recommender = AnimeRecommender(retriever=retriever, api_key=GROQ_API_KEY, model_name=MODEL_NAME)
            logger.info("Anime recommendation pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Anime recommendation pipeline, {str(e)}")
            raise CustomException("Error in initializing Anime recommendation pipeline", e) 
        
        
    def recommend(self, query:str):
        try:
            logger.info(f"Query received: {query}")
            recommendation = self.recommender.get_recommendation(query)
            logger.info("Recommendation generated successfully")
            return recommendation
        except Exception as e:
            logger.error(f"Failed to generate recommendation, {str(e)}")
            raise CustomException("Error in generating recommendation", e)