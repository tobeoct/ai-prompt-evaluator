import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple

from data_manager import DataManager
from ground_truth_evaluator import GroundTruthEvaluator

class PromptEffectivenessAnalyzer:
    """Analyzes prompt effectiveness using ground truth evaluation"""
    
    def __init__(self):
        self.data_manager = DataManager()
        self.ground_truth_evaluator = GroundTruthEvaluator()
    
    def analyze_latest_results(self) -> Dict[str, Any]:
        """Analyze the most recent experiment results using ground truth"""
        try:
            # Load latest experiment results
            experiment_files = [f for f in self.data_manager.get_results_files() 
                              if f.endswith('.json') and not f.endswith('-evaluation.json') 
                              and not f.endswith('-analysis.json')]
            
            if not experiment_files:
                raise FileNotFoundError("No experiment files found")
            
            latest_experiment_file = experiment_files[0]  # Already sorted by recency
            experiment_path = self.data_manager.results_dir / latest_experiment_file
            
            print(f"Analyzing experiment results: {experiment_path}")
            
            with open(experiment_path, 'r', encoding='utf-8') as f:
                experiment_results = json.load(f)
            
            # Perform ground truth evaluation
            evaluation_results = self.ground_truth_evaluator.evaluate_experiment_results(experiment_results)
            
            # Generate prompt effectiveness analysis
            analysis = self._generate_prompt_analysis(evaluation_results)
            
            # Save analysis results
            analysis_filename = latest_experiment_file.replace('.json', '-prompt-analysis.json')
            analysis_path = self.data_manager.results_dir / analysis_filename
            
            with open(analysis_path, 'w', encoding='utf-8') as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            
            print(f"Prompt analysis saved: {analysis_path}")
            return analysis
            
        except Exception as e:
            raise Exception(f"Failed to analyze prompt effectiveness: {str(e)}")
    
    def _generate_prompt_analysis(self, evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive prompt effectiveness analysis"""
        
        analysis = {
            'timestamp': datetime.now().isoformat(),
            'analysis_type': 'prompt_effectiveness',
            'source_evaluation': evaluation_results.get('timestamp'),
            'prompt_performance': {},
            'prompt_comparison': {},
            'key_insights': {},
            'recommendations': {}
        }
        
        # Extract prompt effectiveness data
        prompt_effectiveness = evaluation_results['summary']['prompt_effectiveness']
        provider_comparison = evaluation_results['summary']['provider_comparison']
        overall_stats = evaluation_results['summary']['overall_statistics']
        
        # Detailed prompt performance analysis
        for prompt_type, stats in prompt_effectiveness.items():
            analysis['prompt_performance'][prompt_type] = {
                'average_f1_score': stats['average_f1'],
                'effectiveness_level': stats['effectiveness_level'],
                'consistency': 'High' if stats['std_dev'] < 0.1 else 'Medium' if stats['std_dev'] < 0.2 else 'Variable',
                'performance_range': stats['max_f1'] - stats['min_f1'],
                'sample_coverage': stats['sample_count'],
                'detailed_metrics': {
                    'min_f1': stats['min_f1'],
                    'max_f1': stats['max_f1'],
                    'std_deviation': stats['std_dev']
                }
            }
        
        # Prompt ranking and comparison
        prompt_rankings = []
        for prompt_type, stats in prompt_effectiveness.items():
            prompt_rankings.append({
                'prompt_type': prompt_type,
                'average_f1': stats['average_f1'],
                'effectiveness_level': stats['effectiveness_level'],
                'consistency_score': max(0, 1 - stats['std_dev']),  # Higher is better
                'sample_count': stats['sample_count']
            })
        
        # Sort by F1 score
        prompt_rankings.sort(key=lambda x: x['average_f1'], reverse=True)
        analysis['prompt_comparison']['rankings'] = prompt_rankings
        
        # Generate key insights
        if prompt_rankings:
            best_prompt = prompt_rankings[0]
            worst_prompt = prompt_rankings[-1]
            
            analysis['key_insights'] = {
                'most_effective_prompt': best_prompt['prompt_type'],
                'least_effective_prompt': worst_prompt['prompt_type'],
                'performance_gap': best_prompt['average_f1'] - worst_prompt['average_f1'],
                'overall_prompt_quality': overall_stats['mean_f1_score'],
                'prompt_consistency_variance': overall_stats['std_dev'],
                'total_evaluations': overall_stats['total_evaluations'],
                'quality_distribution': self._categorize_prompts(prompt_rankings),
                'improvement_potential': 1.0 - overall_stats['mean_f1_score']
            }
        
        # Generate detailed analysis by examining specific failures and successes
        analysis['detailed_analysis'] = self._generate_detailed_analysis(evaluation_results)
        
        # Generate actionable recommendations
        analysis['recommendations'] = self._generate_recommendations(analysis, evaluation_results)
        
        return analysis
    
    def _categorize_prompts(self, prompt_rankings: List[Dict]) -> Dict[str, List[str]]:
        """Categorize prompts by effectiveness level"""
        categories = {
            'excellent': [],
            'good': [],
            'fair': [],
            'poor': []
        }
        
        for prompt in prompt_rankings:
            level = prompt['effectiveness_level'].lower()
            if level in categories:
                categories[level].append(prompt['prompt_type'])
        
        return categories
    
    def _generate_detailed_analysis(self, evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate detailed analysis of prompt performance patterns"""
        
        detailed = {
            'json_parsing_success': {},
            'precision_recall_analysis': {},
            'common_extraction_failures': {},
            'prompt_strengths_weaknesses': {}
        }
        
        # Analyze JSON parsing success rates
        json_success_by_prompt = {}
        precision_by_prompt = {}
        recall_by_prompt = {}
        
        for sample_name, sample_results in evaluation_results.get('prompt_evaluations', {}).items():
            for prompt_type, prompt_results in sample_results.items():
                if prompt_type not in json_success_by_prompt:
                    json_success_by_prompt[prompt_type] = []
                    precision_by_prompt[prompt_type] = []
                    recall_by_prompt[prompt_type] = []
                
                for provider, result in prompt_results.items():
                    if 'json_valid' in result:
                        json_success_by_prompt[prompt_type].append(1.0 if result['json_valid'] else 0.0)
                        precision_by_prompt[prompt_type].append(result.get('precision', 0.0))
                        recall_by_prompt[prompt_type].append(result.get('recall', 0.0))
        
        # Calculate JSON success rates
        for prompt_type, successes in json_success_by_prompt.items():
            detailed['json_parsing_success'][prompt_type] = {
                'success_rate': statistics.mean(successes) if successes else 0.0,
                'total_attempts': len(successes)
            }
        
        # Calculate precision/recall analysis
        for prompt_type, precisions in precision_by_prompt.items():
            if precisions and recall_by_prompt[prompt_type]:
                detailed['precision_recall_analysis'][prompt_type] = {
                    'average_precision': statistics.mean(precisions),
                    'average_recall': statistics.mean(recall_by_prompt[prompt_type]),
                    'precision_std': statistics.stdev(precisions) if len(precisions) > 1 else 0.0,
                    'recall_std': statistics.stdev(recall_by_prompt[prompt_type]) if len(recall_by_prompt[prompt_type]) > 1 else 0.0
                }
        
        # Identify prompt strengths and weaknesses
        for prompt_type in json_success_by_prompt.keys():
            json_rate = detailed['json_parsing_success'][prompt_type]['success_rate']
            
            if prompt_type in detailed['precision_recall_analysis']:
                precision = detailed['precision_recall_analysis'][prompt_type]['average_precision']
                recall = detailed['precision_recall_analysis'][prompt_type]['average_recall']
                
                strengths = []
                weaknesses = []
                
                if json_rate >= 0.9:
                    strengths.append("Excellent JSON format compliance")
                elif json_rate <= 0.5:
                    weaknesses.append("Poor JSON format adherence")
                
                if precision >= 0.8:
                    strengths.append("High precision - extracts accurate facts")
                elif precision <= 0.4:
                    weaknesses.append("Low precision - many incorrect extractions")
                
                if recall >= 0.8:
                    strengths.append("High recall - finds most expected facts")
                elif recall <= 0.4:
                    weaknesses.append("Low recall - misses many expected facts")
                
                detailed['prompt_strengths_weaknesses'][prompt_type] = {
                    'strengths': strengths,
                    'weaknesses': weaknesses
                }
        
        return detailed
    
    def _generate_recommendations(self, analysis: Dict[str, Any], evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate actionable recommendations for prompt improvement"""
        
        recommendations = {
            'prompt_improvements': [],
            'methodology_suggestions': [],
            'next_experiments': []
        }
        
        key_insights = analysis.get('key_insights', {})
        detailed_analysis = analysis.get('detailed_analysis', {})
        
        # Recommendations based on performance gaps
        performance_gap = key_insights.get('performance_gap', 0)
        if performance_gap > 0.3:
            recommendations['prompt_improvements'].append(
                f"Large performance gap ({performance_gap:.1%}) between best and worst prompts - "
                f"redesign {key_insights.get('least_effective_prompt', 'poor-performing')} prompt using "
                f"patterns from {key_insights.get('most_effective_prompt', 'top-performing')} prompt"
            )
        
        # JSON parsing recommendations
        json_analysis = detailed_analysis.get('json_parsing_success', {})
        for prompt_type, json_stats in json_analysis.items():
            if json_stats['success_rate'] < 0.8:
                recommendations['prompt_improvements'].append(
                    f"Improve JSON compliance for {prompt_type} prompt (current: {json_stats['success_rate']:.1%}) - "
                    f"add explicit JSON formatting examples and stricter output requirements"
                )
        
        # Precision/recall recommendations
        pr_analysis = detailed_analysis.get('precision_recall_analysis', {})
        for prompt_type, pr_stats in pr_analysis.items():
            precision = pr_stats['average_precision']
            recall = pr_stats['average_recall']
            
            if precision < 0.6 and recall >= 0.6:
                recommendations['prompt_improvements'].append(
                    f"Reduce false positives in {prompt_type} prompt - add more specific criteria "
                    f"and examples to improve precision from {precision:.1%}"
                )
            elif recall < 0.6 and precision >= 0.6:
                recommendations['prompt_improvements'].append(
                    f"Improve coverage in {prompt_type} prompt - add more comprehensive examples "
                    f"to improve recall from {recall:.1%}"
                )
            elif precision < 0.6 and recall < 0.6:
                recommendations['prompt_improvements'].append(
                    f"Major redesign needed for {prompt_type} prompt - both precision ({precision:.1%}) "
                    f"and recall ({recall:.1%}) are below acceptable thresholds"
                )
        
        # Methodology improvements
        total_evaluations = key_insights.get('total_evaluations', 0)
        if total_evaluations < 20:
            recommendations['methodology_suggestions'].append(
                f"Increase sample size from {total_evaluations} to 20+ evaluations for statistical significance"
            )
        
        consistency_variance = key_insights.get('prompt_consistency_variance', 0)
        if consistency_variance > 0.2:
            recommendations['methodology_suggestions'].append(
                "High variance suggests prompt sensitivity - test multiple variations of each prompt type"
            )
        
        # Next experiment suggestions
        recommendations['next_experiments'].append(
            "A/B test prompt variations: compare current prompts with modified versions addressing identified weaknesses"
        )
        
        recommendations['next_experiments'].append(
            "Cross-domain validation: test prompts on different business domains to assess generalizability"
        )
        
        if key_insights.get('improvement_potential', 0) > 0.2:
            recommendations['next_experiments'].append(
                "Prompt engineering workshop: systematic exploration of prompt components (instructions, examples, format requirements)"
            )
        
        return recommendations

def main():
    """Main function for command line usage"""
    try:
        analyzer = PromptEffectivenessAnalyzer()
        analysis = analyzer.analyze_latest_results()
        print("Prompt effectiveness analysis completed successfully")
        return 0
    except Exception as e:
        print(f"Prompt effectiveness analysis failed: {str(e)}")
        return 1

if __name__ == "__main__":
    exit(main())