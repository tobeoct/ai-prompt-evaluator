import json
import time
from datetime import datetime
from typing import Dict, Any, List
from dataclasses import dataclass, asdict
from tqdm import tqdm

from .openrouter_client import OpenRouterClient, APIResponse
from .prompt_loader import PromptLoader
from .data_manager import DataManager

@dataclass
class ExperimentConfig:
    providers: List[str]
    prompt_types: List[str]
    sample_count: int
    timestamp: str

class ExperimentRunner:
    """Runs knowledge graph extraction experiments across multiple AI providers"""
    
    def __init__(self):
        self.client = OpenRouterClient()
        self.prompt_loader = PromptLoader()
        self.data_manager = DataManager()
        self.delay_between_calls = 1.0  # seconds
    
    def run_experiment(self) -> Dict[str, Any]:
        """Run the complete experiment across all providers and prompts"""
        print("Starting Knowledge Graph Extraction Experiment")
        print("=" * 60)
        
        # Load prompts and sample data
        print("Loading prompts and sample data...")
        prompts = self.prompt_loader.load_all_prompts()
        samples = self.data_manager.load_sample_data()
        
        if not prompts:
            raise Exception("No prompts found. Check prompts directory.")
        if not samples:
            raise Exception("No sample data found. Check data directory.")
        
        print(f"Loaded {len(prompts)} prompt types: {list(prompts.keys())}")
        print(f"Loaded {len(samples)} sample files: {list(samples.keys())}")
        print(f"Testing {len(self.client.get_provider_list())} providers: {self.client.get_provider_list()}")
        
        # Initialize results structure
        results = {
            'timestamp': datetime.now().isoformat(),
            'experiment_config': ExperimentConfig(
                providers=self.client.get_provider_list(),
                prompt_types=list(prompts.keys()),
                sample_count=len(samples),
                timestamp=datetime.now().isoformat()
            ),
            'results': {}
        }
        
        # Calculate total API calls for progress bar
        total_calls = len(samples) * len(prompts) * len(self.client.get_provider_list())
        print(f"\nTotal API calls to make: {total_calls}")
        
        # Run experiments with progress bar
        with tqdm(total=total_calls, desc="Running experiments") as pbar:
            for sample_name, sample_content in samples.items():
                print(f"\nProcessing sample: {sample_name}")
                results['results'][sample_name] = {}
                
                for prompt_type, prompt_content in prompts.items():
                    print(f"  Running {prompt_type} extraction...")
                    results['results'][sample_name][prompt_type] = {}
                    
                    # Call all providers for this prompt and sample
                    provider_results = self.client.call_all_providers(
                        prompt_content, 
                        sample_content, 
                        delay=self.delay_between_calls
                    )
                    
                    # Convert APIResponse objects to dictionaries
                    for provider, response in provider_results.items():
                        results['results'][sample_name][prompt_type][provider] = asdict(response)
                        pbar.update(1)
        
        # Generate summary statistics
        summary = self._generate_summary(results)
        results['summary'] = summary
        
        # Save results
        results_file = self.data_manager.save_experiment_results(results)
        
        print("\nExperiment completed!")
        print(f"Results saved to: {results_file}")
        print(f"Success rate: {summary['overall_success_rate']:.1%}")
        
        return results
    
    def _generate_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary statistics from experiment results"""
        summary = {
            'total_api_calls': 0,
            'successful_calls': 0,
            'failed_calls': 0,
            'provider_success_rates': {},
            'prompt_success_rates': {},
            'average_response_lengths': {}
        }
        
        for sample_name in results['results']:
            for prompt_type in results['results'][sample_name]:
                for provider, result in results['results'][sample_name][prompt_type].items():
                    summary['total_api_calls'] += 1
                    
                    if result['success']:
                        summary['successful_calls'] += 1
                        
                        # Provider success tracking
                        if provider not in summary['provider_success_rates']:
                            summary['provider_success_rates'][provider] = {'success': 0, 'total': 0}
                        summary['provider_success_rates'][provider]['success'] += 1
                        
                        # Prompt success tracking
                        if prompt_type not in summary['prompt_success_rates']:
                            summary['prompt_success_rates'][prompt_type] = {'success': 0, 'total': 0}
                        summary['prompt_success_rates'][prompt_type]['success'] += 1
                        
                        # Response length tracking
                        if result['content']:
                            key = f"{provider}-{prompt_type}"
                            if key not in summary['average_response_lengths']:
                                summary['average_response_lengths'][key] = {'total_length': 0, 'count': 0}
                            summary['average_response_lengths'][key]['total_length'] += len(result['content'])
                            summary['average_response_lengths'][key]['count'] += 1
                    else:
                        summary['failed_calls'] += 1
                    
                    # Update totals
                    if provider not in summary['provider_success_rates']:
                        summary['provider_success_rates'][provider] = {'success': 0, 'total': 0}
                    summary['provider_success_rates'][provider]['total'] += 1
                    
                    if prompt_type not in summary['prompt_success_rates']:
                        summary['prompt_success_rates'][prompt_type] = {'success': 0, 'total': 0}
                    summary['prompt_success_rates'][prompt_type]['total'] += 1
        
        # Calculate rates
        for provider_stats in summary['provider_success_rates'].values():
            provider_stats['rate'] = provider_stats['success'] / provider_stats['total'] if provider_stats['total'] > 0 else 0
        
        for prompt_stats in summary['prompt_success_rates'].values():
            prompt_stats['rate'] = prompt_stats['success'] / prompt_stats['total'] if prompt_stats['total'] > 0 else 0
        
        for length_stats in summary['average_response_lengths'].values():
            length_stats['average'] = length_stats['total_length'] / length_stats['count'] if length_stats['count'] > 0 else 0
        
        summary['overall_success_rate'] = summary['successful_calls'] / summary['total_api_calls'] if summary['total_api_calls'] > 0 else 0
        
        return summary
    
    def print_summary(self, results: Dict[str, Any]):
        """Print a formatted summary of experiment results"""
        summary = results.get('summary', {})
        
        print("\nEXPERIMENT SUMMARY")
        print("=" * 50)
        
        print(f"Total API calls: {summary.get('total_api_calls', 0)}")
        print(f"Successful calls: {summary.get('successful_calls', 0)}")
        print(f"Failed calls: {summary.get('failed_calls', 0)}")
        print(f"Overall success rate: {summary.get('overall_success_rate', 0):.1%}")
        
        print("\nProvider Success Rates:")
        provider_rates = summary.get('provider_success_rates', {})
        for provider, stats in sorted(provider_rates.items(), key=lambda x: x[1]['rate'], reverse=True):
            print(f"  {provider}: {stats['rate']:.1%} ({stats['success']}/{stats['total']})")
        
        print("\nPrompt Type Success Rates:")
        prompt_rates = summary.get('prompt_success_rates', {})
        for prompt_type, stats in sorted(prompt_rates.items(), key=lambda x: x[1]['rate'], reverse=True):
            print(f"  {prompt_type}: {stats['rate']:.1%} ({stats['success']}/{stats['total']})")

def main():
    """Main function to run experiments from command line"""
    try:
        runner = ExperimentRunner()
        results = runner.run_experiment()
        runner.print_summary(results)
    except Exception as e:
        print(f"Experiment failed: {str(e)}")
        return 1
    return 0

if __name__ == "__main__":
    exit(main())