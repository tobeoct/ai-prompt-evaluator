import os
from pathlib import Path
from typing import Dict, List
import json

class DataManager:
    """Manages sample data and results storage"""
    
    def __init__(self, data_dir: str = None, results_dir: str = None):
        if data_dir is None:
            self.data_dir = Path.cwd() / 'data'
        else:
            self.data_dir = Path(data_dir)
            
        if results_dir is None:
            self.results_dir = Path.cwd() / 'results'
        else:
            self.results_dir = Path(results_dir)
        
        # Create results directory if it doesn't exist
        self.results_dir.mkdir(exist_ok=True)
    
    def load_sample_data(self) -> Dict[str, str]:
        """Load all sample text files from data directory"""
        samples = {}
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        txt_files = list(self.data_dir.glob("*.txt"))
        if not txt_files:
            raise FileNotFoundError(f"No .txt files found in {self.data_dir}")
        
        for file_path in txt_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                sample_name = file_path.stem
                samples[sample_name] = content
            except Exception as e:
                print(f"Warning: Failed to load {file_path}: {str(e)}")
                continue
        
        return samples
    
    def save_experiment_results(self, results: Dict, filename: str = None) -> str:
        """Save experiment results to JSON file"""
        if filename is None:
            import time
            timestamp = int(time.time())
            filename = f"experiment-{timestamp}.json"
        
        filepath = self.results_dir / filename
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"Results saved to: {filepath}")
            return str(filepath)
        except Exception as e:
            raise Exception(f"Failed to save results: {str(e)}")
    
    def load_experiment_results(self, filename: str) -> Dict:
        """Load experiment results from JSON file"""
        filepath = Path(filename)
        if not filepath.is_absolute():
            filepath = self.results_dir / filename
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Results file not found: {filepath}")
        except json.JSONDecodeError as e:
            raise Exception(f"Invalid JSON in results file: {str(e)}")
    
    def get_latest_experiment_file(self) -> str:
        """Get the most recent experiment results file"""
        # Only get base experiment files, not analysis files
        experiment_files = []
        for file in self.results_dir.glob("experiment-*.json"):
            filename = file.name
            # Skip analysis, evaluation, and report files
            if not any(suffix in filename for suffix in ['-analysis.json', '-evaluation.json', '-prompt-analysis.json', '-report.json']):
                experiment_files.append(file)
        
        if not experiment_files:
            raise FileNotFoundError("No experiment results found")
        
        # Sort by modification time, most recent first
        experiment_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        return str(experiment_files[0])
    
    def list_sample_files(self) -> List[str]:
        """List available sample data files"""
        if not self.data_dir.exists():
            return []
        
        txt_files = list(self.data_dir.glob("*.txt"))
        return [f.name for f in txt_files]
    
    def get_results_files(self) -> List[str]:
        """Get list of all results files"""
        if not self.results_dir.exists():
            return []
        
        json_files = list(self.results_dir.glob("*.json"))
        return sorted([f.name for f in json_files], reverse=True)