import os
from pathlib import Path
from typing import Dict

class PromptLoader:
    """Loads and manages prompts from the prompts directory"""
    
    def __init__(self, prompts_dir: str = None):
        if prompts_dir is None:
            self.prompts_dir = Path.cwd() / 'prompts'
        else:
            self.prompts_dir = Path(prompts_dir)
    
    def load_prompt(self, prompt_name: str) -> str:
        """Load a single prompt file"""
        prompt_path = self.prompts_dir / f"{prompt_name}.prompt"
        
        try:
            with open(prompt_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            return content
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        except Exception as e:
            raise Exception(f"Failed to load prompt {prompt_name}: {str(e)}")
    
    def load_all_prompts(self) -> Dict[str, str]:
        """Load all available prompts"""
        prompt_names = [
            'entity_extraction',
            'relationship_extraction',
            'dimension_extraction',
            'intent_extraction'
        ]
        
        prompts = {}
        for name in prompt_names:
            try:
                prompts[name] = self.load_prompt(name)
            except FileNotFoundError:
                print(f"Warning: Prompt file {name}.prompt not found, skipping...")
                continue
        
        return prompts
    
    def get_available_prompts(self) -> list:
        """Get list of available prompt files"""
        if not self.prompts_dir.exists():
            return []
        
        prompt_files = list(self.prompts_dir.glob("*.prompt"))
        return [f.stem for f in prompt_files]