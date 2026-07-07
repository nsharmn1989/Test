"""
Retriever Agent - Document Discovery & Relevance Ranking
Rewritten to use direct LLM integration and new architecture.
"""
import time
from typing import Dict, Any, List, Optional
import logging
import sys
import os
import anthropic
# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.agent_interface import AgentInterface, AgentOutput, AgentStatus
from core.llm_client import LLMClient
from core.security.prompt_injection_defense import PromptInjectionDefense
from utils.vector_store import VectorStore
from utils.document_loader import DocumentLoader

logger = logging.getLogger(__name__)


class RetrieverAgent(AgentInterface):
    """
    Retriever Agent - Discovers and ranks relevant documents.

    Capabilities:
    - Query understanding and enhancement
    - Semantic search across document corpus
    - Relevance ranking
    - Context-aware recommendations

    Implements Design Document Section 3.2.1
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Retriever Agent.

        Args:
            config: Configuration with llm_config, vector_store_config, etc.
        """
        super().__init__(config)

        self.llm_client: Optional[LLMClient] = None
        self.vector_store: Optional[VectorStore] = None
        self.document_loader: Optional[DocumentLoader] = None
        self.injection_defense = PromptInjectionDefense()

        # Configuration
        self.top_k = config.get("top_k", 5)
        self.relevance_threshold = config.get("relevance_threshold", 0.7)

    def initialize(self) -> bool:
        """
        Initialize agent resources.

        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info("Initializing Retriever Agent...")

            # Initialize LLM client (direct Anthropic SDK)
            llm_config = self.config.get("llm_config", {})
            self.llm_client = LLMClient(
                api_key=llm_config.get("api_key"),      # not in agent_config → None
                model=llm_config.get("model", "claude-sonnet-4-6"),  # not in agent_config → falls back to default
                temperature=llm_config.get("temperature", 0.3),
                max_retries=llm_config.get("max_retries", 3)
                )
            self._resources["llm_client"] = self.llm_client

            # Initialize vector store
            vector_store_config = self.config.get("vector_store_config", {})
            self.vector_store = VectorStore(
                persist_directory=vector_store_config.get("persist_directory", "data/vector_store"),
                embedding_model=vector_store_config.get("embedding_model", "text-embedding-ada-002")
            )
            self._resources["vector_store"] = self.vector_store

            # Initialize document loader
            self.document_loader = DocumentLoader(
                data_directory=self.config.get("data_directory", "data/raw")
            )
            self._resources["document_loader"] = self.document_loader

            self.status = AgentStatus.INITIALIZED
            self.logger.info("Retriever Agent initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Initialization failed: {e}")
            self.status = AgentStatus.FAILED
            return False

    def execute(self, state: Dict[str, Any]) -> AgentOutput:
        """
        Execute retrieval logic.

        Args:
            state: Shared state with rfp_requirement

        Returns:
            AgentOutput with search_results and recommendations
        """
        if self.vector_store is None:
            self.logger.error("execute() called before initialize() — vector_store is None")
            return AgentOutput(success=False, data={}, error="Agent not initialized")

        start_time = time.time()
        self.status = AgentStatus.EXECUTING

        try:
            # Validate input
            if not self.validate_input(state):
                return AgentOutput(
                    success=False,
                    data={},
                    error="Invalid input state"
                )

            rfp_requirement = state.get("rfp_requirement", "")
            user_context = state.get("user_context", "")

            self.logger.info(f"Retrieving documents for requirement: {rfp_requirement[:100]}...")

            # Step 1: Detect injection attempts
            injection_check = self.injection_defense.detect_injection(rfp_requirement)
            if injection_check.is_injection:
                self.logger.warning(f"Injection attempt detected: {injection_check.attack_type}")
                rfp_requirement = injection_check.sanitized_input

            # Step 2: Enhance query using LLM
            enhanced_query = self._enhance_query(rfp_requirement, user_context)

            # Step 3: Search vector store
            search_results = self._search_documents(enhanced_query)

            # Step 4: Rank and filter results
            ranked_results = self._rank_results(search_results, rfp_requirement)

            # Step 5: Generate recommendations
            recommendations = self._generate_recommendations(ranked_results, rfp_requirement)

            # Update metrics
            execution_time = time.time() - start_time
            self._update_metrics(execution_time, success=True)

            self.status = AgentStatus.COMPLETED
            self.logger.info(f"Retrieved {len(ranked_results)} documents in {execution_time:.2f}s")

            return AgentOutput(
                success=True,
                data={
                    "search_results": ranked_results,
                    "enhanced_query": enhanced_query,
                    "recommendations": recommendations,
                    "injection_detected": injection_check.is_injection
                },
                metadata={
                    "execution_time": execution_time,
                    "documents_found": len(ranked_results),
                    "agent": "RetrieverAgent"
                }
            )

        except Exception as e:
            execution_time = time.time() - start_time
            self._update_metrics(execution_time, success=False)
            self.status = AgentStatus.FAILED
            self.logger.error(f"Execution failed: {e}")

            return AgentOutput(
                success=False,
                data={},
                error=str(e)
            )

    def validate_input(self, state: Dict[str, Any]) -> bool:
        """
        Validate input state.

        Args:
            state: State dictionary

        Returns:
            True if valid, False otherwise
        """
        if not isinstance(state, dict):
            self.logger.error("State must be a dictionary")
            return False

        if "rfp_requirement" not in state or not state["rfp_requirement"]:
            self.logger.error("rfp_requirement is required")
            return False

        return True

    def _enhance_query(self, requirement: str, context: str = "") -> str:
        """
        Enhance query using LLM.

        Args:
            requirement: RFP requirement text
            context: Additional context

        Returns:
            Enhanced query
        """
        try:
            system_prompt = """You are a query enhancement specialist for document retrieval.

Your task: Transform RFP requirements into optimized search queries that will find the most relevant documents.

Instructions:
1. Extract key concepts, technical terms, and requirements
2. Identify implicit information needs
3. Add relevant synonyms and related terms
4. Format as a clear, focused search query

Output only the enhanced query, nothing else."""

            user_prompt = f"""RFP Requirement:
{requirement}

{f'Additional Context: {context}' if context else ''}

Enhanced query:"""

            # Reuse the already-configured client/model from initialize().
            # NOTE: llm_config is a local variable scoped to initialize() and
            # is not available here — that was the source of the original
            # "name 'llm_config' is not defined" error. self.llm_client
            # already holds the api_key/model set up during initialize().
            #
            # If your LLMClient wrapper exposes the underlying Anthropic SDK
            # client under a different attribute name (e.g. self.llm_client._client),
            # update the line below to match.
            response = self.llm_client.client.messages.create(
                model=self.llm_client.model,
                max_tokens=50,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_prompt}
                ],
            )

            # response.content is a list of content blocks (not a dict),
            # so pull text off the first block.
            enhanced_query = response.content[0].text.strip()
            self.logger.debug(f"Enhanced query: {enhanced_query}")

            return enhanced_query

        except Exception as e:
            self.logger.error(f"Query enhancement failed: {e}")
            return requirement  # Fallback to original

    def _search_documents(self, query: str) -> List[Dict[str, Any]]:
        """
        Search vector store.

        Args:
            query: Search query

        Returns:
            List of search results
        """
        try:
            # Search vector store (text-based, embedding handled internally)
            results_with_scores = self.vector_store.search(
                query=query,
                k=self.top_k * 2,  # Get more for ranking
                score_threshold=0.0
            )

            # Convert to expected format
            results = []
            for doc, score in results_with_scores:
                results.append({
                    "title": doc.metadata.get("source", "Untitled"),
                    "content": doc.page_content,
                    "preview": doc.page_content[:500],
                    "score": score,
                    "source": doc.metadata.get("source", ""),
                    "metadata": doc.metadata
                })

            return results

        except Exception as e:
            self.logger.error(f"Document search failed: {e}")
            return []

    def _rank_results(
        self,
        results: List[Dict[str, Any]],
        requirement: str
    ) -> List[Dict[str, Any]]:
        """
        Rank and filter search results.

        Args:
            results: Raw search results
            requirement: Original requirement

        Returns:
            Ranked and filtered results
        """
        # Filter by relevance threshold
        filtered = [
            r for r in results
            if r.get("score", 0) >= self.relevance_threshold
        ]

        # Sort by score (descending)
        ranked = sorted(filtered, key=lambda x: x.get("score", 0), reverse=True)

        # Limit to top_k
        return ranked[:self.top_k]

    def _generate_recommendations(
        self,
        results: List[Dict[str, Any]],
        requirement: str
    ) -> List[str]:
        """
        Generate recommendations based on results.

        Args:
            results: Ranked search results
            requirement: RFP requirement

        Returns:
            List of recommendation strings
        """
        recommendations = []

        if len(results) == 0:
            recommendations.append("No relevant documents found. Consider expanding search criteria or adding documents.")
        elif len(results) < 3:
            recommendations.append(f"Limited results ({len(results)} documents). Consider reviewing search terms.")
        else:
            recommendations.append(f"Found {len(results)} highly relevant documents.")

        # Check diversity
        sources = set(r.get("source", "unknown") for r in results)
        if len(sources) < 2:
            recommendations.append("Results from limited sources. Consider expanding document corpus.")

        return recommendations