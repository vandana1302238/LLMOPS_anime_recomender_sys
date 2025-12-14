from pathlib import Path
from src.data_loader import AnimeDataLoader
from src.vector_store import VectorStoreBuilder
from utils import custom_exception
from utils.logger import get_logger

# Get project root directory
PROJECT_ROOT = Path(__file__).parent.parent

logger=get_logger(name=__name__)
def main():
    try:
        logger.info("Starting to build pipeline...")
        loader = AnimeDataLoader(
            original_csv=str(PROJECT_ROOT / "data" / "anime_with_synopsis.csv"),
            processed_csv=str(PROJECT_ROOT / "data" / "processed_anime.csv")
        )
        processed_csv = loader.load_and_process()
        logger.info("Data loaded and processed successfully..")
        vector_builder = VectorStoreBuilder(csv_path=processed_csv)
        vector_builder.load_and_save_vectorstore()
        logger.info("Vector store built and saved successfully..")
        logger.info("Pipeline build completed.")
    except Exception as e:
        logger.error(f"Error in building pipeline: {str(e)}")
        raise custom_exception.CustomException("Error in building pipeline", e)
        
if __name__ == "__main__":
    main()