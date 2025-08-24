import requests
import json
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from dotenv import load_dotenv
import os

load_dotenv()

@dataclass
class APIResponse:
    provider: str
    model: str
    content: Optional[str]
    usage: Optional[Dict[str, Any]]
    success: bool
    error: Optional[str]

class OpenRouterClient:
    """Client for accessing multiple AI providers through OpenRouter API"""
    
    PROVIDERS = {
        'openai': 'openai/gpt-4o',
        # 'claude': 'anthropic/claude-3-sonnet',
        # 'gemini': 'google/gemini-2.5-flash',
        # 'qwen3': 'qwen/qwen-2.5-72b-instruct',
        # 'mistral': 'mistralai/mistral-large',
        'deepseek': 'deepseek/deepseek-chat'
    }
    
    def __init__(self):
        self.api_key = os.getenv('OPENROUTER_API_KEY')
        if not self.api_key:
            raise ValueError('OPENROUTER_API_KEY environment variable is required')
        
        self.base_url = 'https://openrouter.ai/api/v1'
        self.headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            'HTTP-Referer': 'https://github.com/elvtr/knowledge-graph-extraction',
            'X-Title': 'Knowledge Graph Extraction Multi-Provider Evaluation'
        }
        self.timeout = 60
    
    def call_model(self, provider: str, prompt: str, content: str, max_tokens: int = 2000) -> APIResponse:
        """Call a specific AI provider with the given prompt and content"""
        model = self.PROVIDERS.get(provider)
        if not model:
            return APIResponse(
                provider=provider,
                model='unknown',
                content=None,
                usage=None,
                success=False,
                error=f'Unknown provider: {provider}'
            )
        
        payload = {
            'model': model,
            'messages': [
                {
                    'role': 'user',
                    'content': f"{prompt}\n\nCONTENT TO ANALYZE:\n{content}"
                }
            ],
            'max_tokens': max_tokens,
            'temperature': 0.1
        }
        
        try:
            response = requests.post(
                f'{self.base_url}/chat/completions',
                headers=self.headers,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            data = response.json()
            return APIResponse(
                provider=provider,
                model=model,
                content=data['choices'][0]['message']['content'],
                usage=data.get('usage'),
                success=True,
                error=None
            )
            
        except requests.exceptions.RequestException as e:
            return APIResponse(
                provider=provider,
                model=model,
                content=None,
                usage=None,
                success=False,
                error=str(e)
            )
        except (KeyError, IndexError) as e:
            return APIResponse(
                provider=provider,
                model=model,
                content=None,
                usage=None,
                success=False,
                error=f'Invalid response format: {str(e)}'
            )
    
    def call_all_providers(self, prompt: str, content: str, delay: float = 1.0) -> Dict[str, APIResponse]:
        """Call all providers with the same prompt and content"""
        results = {}
        
        for provider in self.PROVIDERS.keys():
            print(f"Calling {provider}...")
            results[provider] = self.call_model(provider, prompt, content)
            
            # Add delay between requests to avoid rate limiting
            if delay > 0:
                time.sleep(delay)
        
        return results
    
    def get_provider_list(self) -> List[str]:
        """Get list of available providers"""
        return list(self.PROVIDERS.keys())