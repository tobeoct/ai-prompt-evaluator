#!/usr/bin/env python3
"""
Knowledge Graph Extraction: Multi-Provider AI Evaluation Pipeline

This script orchestrates the complete evaluation pipeline for comparing
knowledge graph extraction capabilities across multiple AI providers.
"""

import sys
import argparse
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from src.experiment_runner import ExperimentRunner
from src.prompt_effectiveness_analyzer import PromptEffectivenessAnalyzer
from src.prompt_report_generator import PromptAnalysisReportGenerator

class KnowledgeGraphEvaluationPipeline:
    """Main pipeline orchestrator for knowledge graph evaluation"""
    
    def __init__(self):
        self.experiment_runner = ExperimentRunner()
        self.prompt_analyzer = PromptEffectivenessAnalyzer()
        self.prompt_report_generator = PromptAnalysisReportGenerator()
    
    def run_full_pipeline(self):
        """Run the complete evaluation pipeline"""
        print(">> Starting Knowledge Graph Extraction & Prompt Analysis Pipeline")
        print("=" * 70)
        
        try:
            # Step 1: Run experiments
            print("\nStep 1: Running experiments across all providers...")
            results = self.experiment_runner.run_experiment()
            self.experiment_runner.print_summary(results)
            
            # Step 2: Analyze prompt effectiveness with ground truth
            print("\nStep 2: Analyzing prompt effectiveness with ground truth...")
            prompt_analysis = self.prompt_analyzer.analyze_latest_results()
            
            # Step 3: Generate prompt effectiveness report
            print("\nStep 3: Generating PROMPT EFFECTIVENESS REPORT...")
            prompt_report_path = self.prompt_report_generator.generate_report_from_latest()
            
            print("\n" + "="*70)
            print("*** PIPELINE COMPLETED SUCCESSFULLY! ***")
            print("="*70)
            print(f"PROMPT ANALYSIS REPORT: {prompt_report_path}")
            print("\nGUIDE:")
            print("1. ** MAIN REPORT: Open the prompt effectiveness report")
            print("2. EVIDENCE: Check detailed analysis JSON files") 
            print("3. IMPROVEMENT: Use insights to refine your prompts")
            print("4. COMPARISON: See which prompts work best")
            
            return True
            
        except Exception as e:
            print(f"\n*** Pipeline failed: {str(e)}")
            
            if "OPENROUTER_API_KEY" in str(e):
                print("\nSetup required:")
                print("1. Copy .env.example to .env")
                print("2. Add your OpenRouter API key to .env")
                print("3. Get API key from: https://openrouter.ai/")
            
            return False
    
    def run_experiment_only(self):
        """Run experiments only"""
        print("Running experiments only...")
        try:
            results = self.experiment_runner.run_experiment()
            self.experiment_runner.print_summary(results)
            print("\nExperiments completed!")
            return True
        except Exception as e:
            print(f"\nExperiment failed: {str(e)}")
            return False
    
    def run_analysis_only(self):
        """Run analysis and report generation only"""
        print("Running prompt effectiveness analysis...")
        try:
            print("Analyzing prompt effectiveness with ground truth...")
            prompt_analysis = self.prompt_analyzer.analyze_latest_results()
            prompt_report_path = self.prompt_report_generator.generate_report_from_latest()
            
            print(f"\nAnalysis completed!")
            print(f"Prompt effectiveness report: {prompt_report_path}")
            return True
        except Exception as e:
            print(f"\nAnalysis failed: {str(e)}")
            return False

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Knowledge Graph Extraction Multi-Provider Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Run complete pipeline
  python main.py --experiment       # Run experiments only
  python main.py --analyze          # Run analysis only
  python main.py --help             # Show this help
        """
    )
    
    parser.add_argument(
        '--experiment', 
        action='store_true',
        help='Run experiments only (skip analysis and report)'
    )
    
    parser.add_argument(
        '--analyze',
        action='store_true', 
        help='Run analysis and report generation only (requires existing experiment results)'
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = KnowledgeGraphEvaluationPipeline()
    
    # Execute based on arguments
    if args.experiment:
        success = pipeline.run_experiment_only()
    elif args.analyze:
        success = pipeline.run_analysis_only()
    else:
        success = pipeline.run_full_pipeline()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()