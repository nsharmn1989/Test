"""
Multi-Provider LLM Client - Supports OpenAI and Claude (Anthropic).
Simple SDK integration with unified interface.
Implements Design Document requirements with direct API calls.
"""
import os
from typing import Dict, Any, List, Optional
import logging
import time
from openai import OpenAI
from openai import OpenAIError, RateLimitError, APITimeoutError
from anthropic import Anthropic, APIError as AnthropicAPIError

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Multi-Provider LLM API client supporting OpenAI and Claude.
    
    Features:
    - Simple, direct SDK usage
    - Automatic retry with exponential backoff
    - Token usage tracking
    - Error handling
    - Unified interface across providers
    """
    
    def __init__(
        self,
        provider: str = "openai",
        api_key: Optional[str] = None,
        model: str = None,
        temperature: float = 0.7,
        max_retries: int = 3
    ):
        """
        Initialize LLM client.
        
        Args:
            provider: Provider name ("openai" or "claude")
            api_key: API key (or use env vars OPENAI_API_KEY/CLAUDE_API_KEY)
            model: Model name (default varies by provider)
            temperature: Sampling temperature (0.0-1.0)
            max_retries: Maximum retry attempts
        """
        self.provider = provider.lower()
        self.temperature = temperature
        self.max_retries = max_retries
        
        # if self.provider == "claude":
        self.api_key = api_key or os.getenv("CLAUDE_API_KEY")
        if not self.api_key:
                raise ValueError("Claude API key required. Set CLAUDE_API_KEY env var or pass api_key parameter.")
            
        self.client = Anthropic(api_key=self.api_key)
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
            
        # else:  # openai
        #     self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        #     if not self.api_key:
        #         raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var or pass api_key parameter.")
            
        #     self.client = OpenAI(api_key=self.api_key)
        #     self.model = model or os.getenv("OPENAI_MODEL", "gpt-4")
        
        # Metrics
        self.metrics = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_cost": 0.0
        }
        
        logger.info(f"LLMClient initialized with provider: {self.provider}, model: {self.model}")
    
    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate chat completion.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Override default temperature
            max_tokens: Maximum tokens in response
            **kwargs: Additional API parameters
        
        Returns:
            Response dictionary with 'content', 'usage', 'model'
        """
        self.metrics["total_requests"] += 1
        
        if self.provider == "claude":
            return self._chat_completion_claude(messages, temperature, max_tokens, **kwargs)
        else:
            return self._chat_completion_openai(messages, temperature, max_tokens, **kwargs)
    
    def _chat_completion_openai(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """OpenAI-specific chat completion."""
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature or self.temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )
                
                # Extract response
                content = response.choices[0].message.content
                usage = response.usage
                
                # Update metrics
                self.metrics["successful_requests"] += 1
                self.metrics["total_tokens"] += usage.total_tokens
                self.metrics["prompt_tokens"] += usage.prompt_tokens
                self.metrics["completion_tokens"] += usage.completion_tokens
                
                # Estimate cost (GPT-4 pricing)
                prompt_cost = usage.prompt_tokens * 0.03 / 1000
                completion_cost = usage.completion_tokens * 0.06 / 1000
                self.metrics["total_cost"] += prompt_cost + completion_cost
                
                logger.debug(f"OpenAI completion successful. Tokens: {usage.total_tokens}")
                
                return {
                    "content": content,
                    "usage": {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens
                    },
                    "model": response.model,
                    "finish_reason": response.choices[0].finish_reason
                }
            
            except RateLimitError as e:
                wait_time = 2 ** attempt
                logger.warning(f"Rate limit hit. Retrying in {wait_time}s... (attempt {attempt + 1}/{self.max_retries})")
                if attempt < self.max_retries - 1:
                    time.sleep(wait_time)
                else:
                    self.metrics["failed_requests"] += 1
                    raise
            
            except APITimeoutError as e:
                logger.warning(f"Request timeout. Retrying... (attempt {attempt + 1}/{self.max_retries})")
                if attempt < self.max_retries - 1:
                    time.sleep(1)
                else:
                    self.metrics["failed_requests"] += 1
                    raise
            
            except OpenAIError as e:
                logger.error(f"OpenAI API error: {e}")
                self.metrics["failed_requests"] += 1
                raise
    
    def _chat_completion_claude(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Claude-specific chat completion."""
        for attempt in range(self.max_retries):
            try:
                # Convert messages format for Claude
                system_message = None
                claude_messages = []
                
                for msg in messages:
                    if msg["role"] == "system":
                        system_message = msg["content"]
                    else:
                        claude_messages.append({
                            "role": msg["role"],
                            "content": msg["content"]
                        })
                
                # Call Claude API
                request_params = {
                    "model": self.model,
                    "messages": claude_messages,
                    "temperature": temperature or self.temperature,
                    "max_tokens": max_tokens or 4096,
                }
                
                if system_message:
                    request_params["system"] = system_message
                
                response = self.client.messages.create(**request_params)
                
                # Extract response
                content = response.content[0].text
                
                # Update metrics
                self.metrics["successful_requests"] += 1
                self.metrics["total_tokens"] += response.usage.input_tokens + response.usage.output_tokens
                self.metrics["prompt_tokens"] += response.usage.input_tokens
                self.metrics["completion_tokens"] += response.usage.output_tokens
                
                # Estimate cost (Claude pricing)
                prompt_cost = response.usage.input_tokens * 0.003 / 1000
                completion_cost = response.usage.output_tokens * 0.015 / 1000
                self.metrics["total_cost"] += prompt_cost + completion_cost
                
                logger.debug(f"Claude completion successful. Tokens: {response.usage.input_tokens + response.usage.output_tokens}")
                
                return {
                    "content": content,
                    "usage": {
                        "prompt_tokens": response.usage.input_tokens,
                        "completion_tokens": response.usage.output_tokens,
                        "total_tokens": response.usage.input_tokens + response.usage.output_tokens
                    },
                    "model": response.model,
                    "finish_reason": response.stop_reason
                }
            
            except AnthropicAPIError as e:
                if "rate_limit" in str(e).lower():
                    wait_time = 2 ** attempt
                    logger.warning(f"Rate limit hit. Retrying in {wait_time}s... (attempt {attempt + 1}/{self.max_retries})")
                    if attempt < self.max_retries - 1:
                        time.sleep(wait_time)
                    else:
                        self.metrics["failed_requests"] += 1
                        raise
                else:
                    logger.error(f"Claude API error: {e}")
                    self.metrics["failed_requests"] += 1
                    raise
    
    def generate_embeddings(
        self,
        texts: List[str],
        model: str = "text-embedding-ada-002"
    ) -> List[List[float]]:
        """
        Generate embeddings for texts.
        
        Args:
            texts: List of texts to embed
            model: Embedding model name
        
        Returns:
            List of embedding vectors
        """
        try:
            response = self.client.embeddings.create(
                model=model,
                input=texts
            )
            
            embeddings = [data.embedding for data in response.data]
            
            logger.debug(f"Generated {len(embeddings)} embeddings")
            return embeddings
        
        except OpenAIError as e:
            logger.error(f"Embedding generation error: {e}")
            raise
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get usage metrics.
        
        Returns:
            Dictionary of metrics
        """
        return self.metrics.copy()
    
    def reset_metrics(self) -> None:
        """Reset metrics counters."""
        self.metrics = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_cost": 0.0
        }
        logger.info("Metrics reset")


class LLMFactory:
    """
    Factory for creating LLM clients.
    
    Supports multiple providers (OpenAI, Azure, etc.) but uses direct SDKs.
    """
    
    @staticmethod
    def create_client(
        provider: str = "openai",
        config: Optional[Dict[str, Any]] = None
    ) -> LLMClient:
        """
        Create LLM client.
        
        Args:
            provider: Provider name ("openai", "azure")
            config: Provider-specific configuration
        
        Returns:
            LLM client instance
        """
        config = config or {}
        
        if provider.lower() == "openai":
            return LLMClient(
                provider="openai",
                api_key=config.get("api_key"),
                model=config.get("model", "gpt-4"),
                temperature=config.get("temperature", 0.7),
                max_retries=config.get("max_retries", 3)
            )
        
        elif provider.lower() == "claude":
            return LLMClient(
                provider="claude",
                api_key=config.get("api_key"),
                model=config.get("model", "claude-3-5-sonnet-20241022"),
                temperature=config.get("temperature", 0.7),
                max_retries=config.get("max_retries", 3)
            )
        
        elif provider.lower() == "azure":
            # Azure OpenAI uses same SDK but different base URL
            from openai import AzureOpenAI
            
            api_key = config.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY")
            azure_endpoint = config.get("azure_endpoint") or os.getenv("AZURE_OPENAI_ENDPOINT")
            api_version = config.get("api_version", "2024-02-01")
            
            if not api_key or not azure_endpoint:
                raise ValueError("Azure OpenAI requires api_key and azure_endpoint")
            
            # For Azure, we'd need a slight modification to LLMClient
            # For now, return standard OpenAI client
            logger.warning("Azure OpenAI support requires client modification. Using standard OpenAI client.")
            return LLMClient(
                api_key=api_key,
                model=config.get("model", "gpt-4"),
                temperature=config.get("temperature", 0.7),
                max_retries=config.get("max_retries", 3)
            )
        
        else:
            raise ValueError(f"Unsupported provider: {provider}. Supported: openai, azure")


# Convenience function for backwards compatibility
def get_llm_client(config: Optional[Dict[str, Any]] = None) -> LLMClient:
    """
    Get configured LLM client.
    
    Args:
        config: Optional configuration override
    
    Returns:
        LLM client instance
    """
    return LLMFactory.create_client(provider="openai", config=config)
