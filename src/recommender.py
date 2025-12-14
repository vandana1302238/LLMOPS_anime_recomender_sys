from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


def get_anime_prompt() -> ChatPromptTemplate:
    """Create the anime recommendation prompt template."""
    return ChatPromptTemplate.from_messages([
        ("system", "You are an anime recommendation expert. Based on the following context and user query, provide personalized anime recommendations."),
        ("human", "Context:\n{context}\n\nUser Query: {query}")
    ])


class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model_name: str):
        self.llm = ChatGroq(api_key=api_key, model=model_name, temperature=0)
        self.retriever = retriever
        self.prompt = get_anime_prompt()
        
        # Build the RAG chain using LCEL (LangChain Expression Language)
        self.qa_chain = (
            {
                "context": retriever | self._format_docs,
                "query": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    @staticmethod
    def _format_docs(docs) -> str:
        """Format retrieved documents into a string."""
        return "\n\n".join(doc.page_content for doc in docs)
    
    def get_recommendation(self, query: str) -> str:
        """Get anime recommendation for the given query."""
        return self.qa_chain.invoke(query)