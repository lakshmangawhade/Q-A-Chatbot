"""
Configuration file for the Enhanced RAG Pipeline
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class ModelConfig:
    """Configuration for language models and embeddings"""
    
    # Mistral 8 Configuration
    mistral_model: str = "mistralai/Mixtral-8x7B-Instruct-v0.1"
    mistral_temperature: float = 0.1
    mistral_max_tokens: int = 2048
    mistral_base_url: str = "https://api.together.xyz/v1"
    
    # Embedding Configuration
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    
    # Reranking Configuration
    rerank_model: str = "rerank-english-v2.0"
    rerank_top_n: int = 10

@dataclass
class RetrievalConfig:
    """Configuration for retrieval system"""
    
    # Chunking Parameters
    chunk_size: int = 1000
    chunk_overlap: int = 200
    add_start_index: bool = True
    
    # Retrieval Parameters
    initial_retrieval_k: int = 10
    final_retrieval_k: int = 5
    similarity_threshold: float = 0.7
    
    # Hybrid Search Weights
    dense_weight: float = 0.7
    sparse_weight: float = 0.3

@dataclass
class EvaluationConfig:
    """Configuration for RAGAS evaluation"""
    
    # RAGAS Metrics
    metrics: List[str] = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["context_recall", "context_precision"]
    
    # Test Questions for Evaluation
    test_questions: List[str] = None
    
    def __post_init__(self):
        if self.test_questions is None:
            self.test_questions = [
                "What was Apple's revenue in 2022?",
                "How did Amazon perform in 2021?",
                "What were Meta's main challenges in 2023?",
                "What is Microsoft's profit margin?",
                "How does Google compare to competitors?"
            ]

@dataclass
class UIConfig:
    """Configuration for user interface"""
    
    # Page Configuration
    page_title: str = "Enhanced Financial Reports RAG Chatbot"
    page_icon: str = "📊"
    layout: str = "wide"
    
    # Styling
    primary_color: str = "#667eea"
    secondary_color: str = "#764ba2"
    success_color: str = "#2ecc71"
    warning_color: str = "#f39c12"
    error_color: str = "#e74c3c"
    
    # Confidence Thresholds
    high_confidence_threshold: float = 0.8
    medium_confidence_threshold: float = 0.6
    low_confidence_threshold: float = 0.3

@dataclass
class SystemConfig:
    """System-wide configuration"""
    
    # File Paths
    data_directory: str = "data"
    pdf_directory: str = "data/pdfs"
    vectorstore_directory: str = "data/faiss_vectordb"
    
    # Session Management
    session_timeout: int = 3600  # 1 hour
    max_session_history: int = 100
    
    # Performance Settings
    max_concurrent_requests: int = 5
    request_timeout: int = 30
    
    # Logging
    log_level: str = "INFO"
    enable_debug: bool = False

class Config:
    """Main configuration class that combines all configs"""
    
    def __init__(self):
        self.model = ModelConfig()
        self.retrieval = RetrievalConfig()
        self.evaluation = EvaluationConfig()
        self.ui = UIConfig()
        self.system = SystemConfig()
        
        # Load environment variables
        self._load_env_vars()
    
    def _load_env_vars(self):
        """Load configuration from environment variables"""
        
        # API Keys
        self.together_api_key = os.getenv("TOGETHER_API_KEY")
        self.langchain_api_key = os.getenv("LANGCHAIN_API_KEY")
        self.langchain_tracing_v2 = os.getenv("LANGCHAIN_TRACING_V2", "true")
        self.cohere_api_key = os.getenv("COHERE_API_KEY")
        
        # Model overrides
        if os.getenv("MISTRAL_MODEL"):
            self.model.mistral_model = os.getenv("MISTRAL_MODEL")
        
        if os.getenv("EMBEDDING_MODEL"):
            self.model.embedding_model = os.getenv("EMBEDDING_MODEL")
        
        # Retrieval overrides
        if os.getenv("CHUNK_SIZE"):
            self.retrieval.chunk_size = int(os.getenv("CHUNK_SIZE"))
        
        if os.getenv("CHUNK_OVERLAP"):
            self.retrieval.chunk_overlap = int(os.getenv("CHUNK_OVERLAP"))
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration as dictionary"""
        return {
            "mistral_model": self.model.mistral_model,
            "mistral_temperature": self.model.mistral_temperature,
            "mistral_max_tokens": self.model.mistral_max_tokens,
            "mistral_base_url": self.model.mistral_base_url,
            "embedding_model": self.model.embedding_model,
            "embedding_dimension": self.model.embedding_dimension,
            "rerank_model": self.model.rerank_model,
            "rerank_top_n": self.model.rerank_top_n
        }
    
    def get_retrieval_config(self) -> Dict[str, Any]:
        """Get retrieval configuration as dictionary"""
        return {
            "chunk_size": self.retrieval.chunk_size,
            "chunk_overlap": self.retrieval.chunk_overlap,
            "add_start_index": self.retrieval.add_start_index,
            "initial_retrieval_k": self.retrieval.initial_retrieval_k,
            "final_retrieval_k": self.retrieval.final_retrieval_k,
            "similarity_threshold": self.retrieval.similarity_threshold,
            "dense_weight": self.retrieval.dense_weight,
            "sparse_weight": self.retrieval.sparse_weight
        }
    
    def get_evaluation_config(self) -> Dict[str, Any]:
        """Get evaluation configuration as dictionary"""
        return {
            "metrics": self.evaluation.metrics,
            "test_questions": self.evaluation.test_questions
        }
    
    def get_ui_config(self) -> Dict[str, Any]:
        """Get UI configuration as dictionary"""
        return {
            "page_title": self.ui.page_title,
            "page_icon": self.ui.page_icon,
            "layout": self.ui.layout,
            "primary_color": self.ui.primary_color,
            "secondary_color": self.ui.secondary_color,
            "success_color": self.ui.success_color,
            "warning_color": self.ui.warning_color,
            "error_color": self.ui.error_color,
            "high_confidence_threshold": self.ui.high_confidence_threshold,
            "medium_confidence_threshold": self.ui.medium_confidence_threshold,
            "low_confidence_threshold": self.ui.low_confidence_threshold
        }
    
    def get_system_config(self) -> Dict[str, Any]:
        """Get system configuration as dictionary"""
        return {
            "data_directory": self.system.data_directory,
            "pdf_directory": self.system.pdf_directory,
            "vectorstore_directory": self.system.vectorstore_directory,
            "session_timeout": self.system.session_timeout,
            "max_session_history": self.system.max_session_history,
            "max_concurrent_requests": self.system.max_concurrent_requests,
            "request_timeout": self.system.request_timeout,
            "log_level": self.system.log_level,
            "enable_debug": self.system.enable_debug
        }
    
    def validate(self) -> bool:
        """Validate configuration"""
        errors = []
        
        # Check required API keys
        if not self.together_api_key:
            errors.append("TOGETHER_API_KEY is required")
        
        if not self.cohere_api_key:
            errors.append("COHERE_API_KEY is required")
        
        # Check model configuration
        if self.model.mistral_temperature < 0 or self.model.mistral_temperature > 1:
            errors.append("Mistral temperature must be between 0 and 1")
        
        if self.model.mistral_max_tokens <= 0:
            errors.append("Mistral max tokens must be positive")
        
        # Check retrieval configuration
        if self.retrieval.chunk_size <= 0:
            errors.append("Chunk size must be positive")
        
        if self.retrieval.chunk_overlap < 0:
            errors.append("Chunk overlap must be non-negative")
        
        if self.retrieval.chunk_overlap >= self.retrieval.chunk_size:
            errors.append("Chunk overlap must be less than chunk size")
        
        # Check UI configuration
        if self.ui.high_confidence_threshold <= self.ui.medium_confidence_threshold:
            errors.append("High confidence threshold must be greater than medium threshold")
        
        if self.ui.medium_confidence_threshold <= self.ui.low_confidence_threshold:
            errors.append("Medium confidence threshold must be greater than low threshold")
        
        if errors:
            print("Configuration validation errors:")
            for error in errors:
                print(f"  - {error}")
            return False
        
        return True

# Global configuration instance
config = Config()

# Convenience functions
def get_config() -> Config:
    """Get the global configuration instance"""
    return config

def get_model_config() -> Dict[str, Any]:
    """Get model configuration"""
    return config.get_model_config()

def get_retrieval_config() -> Dict[str, Any]:
    """Get retrieval configuration"""
    return config.get_retrieval_config()

def get_evaluation_config() -> Dict[str, Any]:
    """Get evaluation configuration"""
    return config.get_evaluation_config()

def get_ui_config() -> Dict[str, Any]:
    """Get UI configuration"""
    return config.get_ui_config()

def get_system_config() -> Dict[str, Any]:
    """Get system configuration"""
    return config.get_system_config()

# Default configuration values
DEFAULT_CONFIG = {
    "model": {
        "mistral_model": "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "mistral_temperature": 0.1,
        "mistral_max_tokens": 2048,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "rerank_model": "rerank-english-v2.0"
    },
    "retrieval": {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "initial_retrieval_k": 10,
        "final_retrieval_k": 5
    },
    "evaluation": {
        "metrics": ["context_recall", "context_precision"]
    },
    "ui": {
        "page_title": "Enhanced Financial Reports RAG Chatbot",
        "page_icon": "📊",
        "layout": "wide"
    }
}
