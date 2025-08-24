import json
import re
from typing import Dict, List, Tuple, Any, Optional, Set
from dataclasses import dataclass
from datetime import datetime
import statistics
from pathlib import Path

@dataclass
class FactualMatch:
    """Represents a match between extracted and ground truth facts"""
    extracted_fact: Any
    ground_truth_fact: Any
    match_score: float
    match_type: str

@dataclass
class PromptEvaluationResult:
    """Results of evaluating a prompt's factual accuracy"""
    prompt_type: str
    provider: str
    sample: str
    precision: float
    recall: float
    f1_score: float
    entity_matches: List[FactualMatch]
    relationship_matches: List[FactualMatch]
    dimension_matches: List[FactualMatch]
    json_valid: bool
    total_extracted: int
    total_expected: int
    accuracy_breakdown: Dict[str, float]

class GroundTruthEvaluator:
    """Evaluates AI responses against factual ground truth data"""
    
    def __init__(self, ground_truth_path: str = None):
        if ground_truth_path is None:
            ground_truth_path = Path(__file__).parent.parent / "data" / "ground_truth.json"
        
        with open(ground_truth_path, 'r', encoding='utf-8') as f:
            self.ground_truth = json.load(f)
    
    def normalize_text(self, text: str) -> str:
        """Normalize text for comparison"""
        if not isinstance(text, str):
            return str(text).lower()
        return re.sub(r'[^\w\s]', '', text.lower().strip())
    
    def normalize_number(self, value: Any) -> Optional[float]:
        """Extract and normalize numerical values"""
        if isinstance(value, (int, float)):
            return float(value)
        
        if isinstance(value, str):
            # Remove currency symbols and commas
            cleaned = re.sub(r'[$€£,\s]', '', value)
            # Extract number from strings like "$50M", "€35M", "1.2B"
            number_match = re.search(r'(\d+\.?\d*)\s*([BMK]?)', cleaned.upper())
            if number_match:
                num = float(number_match.group(1))
                suffix = number_match.group(2)
                multipliers = {'B': 1e9, 'M': 1e6, 'K': 1e3}
                return num * multipliers.get(suffix, 1)
        
        return None
    
    def match_entity(self, extracted: Dict, expected: Dict) -> float:
        """Match an extracted entity against expected entity"""
        score = 0.0
        
        # Name matching (most important)
        if 'name' in extracted and 'name' in expected:
            name_score = self.text_similarity(extracted['name'], expected['name'])
            score += name_score * 0.6
        
        # Type matching
        if 'type' in extracted and 'type' in expected:
            type_score = 1.0 if self.normalize_text(extracted['type']) == self.normalize_text(expected['type']) else 0.0
            score += type_score * 0.4
        
        return min(score, 1.0)
    
    def match_relationship(self, extracted: Dict, expected: Dict) -> float:
        """Match an extracted relationship against expected relationship"""
        score = 0.0
        
        # Type matching
        if 'type' in extracted and 'type' in expected:
            type_score = 1.0 if self.normalize_text(extracted['type']) == self.normalize_text(expected['type']) else 0.0
            score += type_score * 0.4
        
        # From entity matching
        if 'from_entity' in extracted and 'from' in expected:
            from_score = self.text_similarity(extracted['from_entity'], expected['from'])
            score += from_score * 0.3
        elif 'from' in extracted and 'from' in expected:
            from_score = self.text_similarity(extracted['from'], expected['from'])
            score += from_score * 0.3
        
        # To entity matching
        if 'to_entity' in extracted and 'to' in expected:
            to_score = self.text_similarity(extracted['to_entity'], expected['to'])
            score += to_score * 0.3
        elif 'to' in extracted and 'to' in expected:
            to_score = self.text_similarity(extracted['to'], expected['to'])
            score += to_score * 0.3
        
        return min(score, 1.0)
    
    def match_dimension(self, extracted: Dict, expected: Dict) -> float:
        """Match an extracted dimension against expected dimension"""
        score = 0.0
        
        # Name/dimension matching
        name_fields = ['dimension_name', 'name']
        extracted_name = None
        expected_name = expected.get('name', '')
        
        for field in name_fields:
            if field in extracted:
                extracted_name = extracted[field]
                break
        
        if extracted_name:
            name_score = self.text_similarity(extracted_name, expected_name)
            score += name_score * 0.4
        
        # Value matching (most important for dimensions)
        extracted_val = self.normalize_number(extracted.get('value'))
        expected_val = self.normalize_number(expected.get('value'))
        
        if extracted_val is not None and expected_val is not None:
            # Allow for 5% tolerance in numerical values
            if expected_val == 0:
                value_score = 1.0 if extracted_val == 0 else 0.0
            else:
                tolerance = abs(expected_val * 0.05)
                value_score = 1.0 if abs(extracted_val - expected_val) <= tolerance else 0.0
            score += value_score * 0.6
        
        return min(score, 1.0)
    
    def text_similarity(self, text1: str, text2: str, threshold: float = 0.8) -> float:
        """Calculate text similarity score"""
        norm1 = self.normalize_text(text1)
        norm2 = self.normalize_text(text2)
        
        if norm1 == norm2:
            return 1.0
        
        # Check if one is contained in the other
        if norm1 in norm2 or norm2 in norm1:
            return 0.9
        
        # Simple word overlap
        words1 = set(norm1.split())
        words2 = set(norm2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        jaccard = intersection / union if union > 0 else 0.0
        return jaccard if jaccard >= threshold else 0.0
    
    def parse_ai_response(self, content: str, prompt_type: str) -> Tuple[Dict, bool]:
        """Parse AI response and extract structured data"""
        if not content:
            return {}, False
        
        try:
            # Clean up content - remove markdown formatting
            cleaned = content.strip()
            
            # Look for JSON blocks in markdown
            json_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', cleaned)
            if json_match:
                cleaned = json_match.group(1)
            else:
                # Try to find JSON object
                json_match = re.search(r'\{[\s\S]*\}', cleaned)
                if json_match:
                    cleaned = json_match.group(0)
            
            parsed = json.loads(cleaned)
            return parsed, True
            
        except json.JSONDecodeError:
            return {}, False
        except Exception:
            return {}, False
    
    def evaluate_prompt_response(self, sample_name: str, prompt_type: str, 
                                provider: str, ai_response: str) -> PromptEvaluationResult:
        """Evaluate AI response against ground truth for a specific prompt type"""
        
        # Get ground truth for this sample
        if sample_name not in self.ground_truth:
            raise ValueError(f"No ground truth found for sample: {sample_name}")
        
        ground_truth = self.ground_truth[sample_name]
        
        # Parse AI response
        parsed_response, json_valid = self.parse_ai_response(ai_response, prompt_type)
        
        # Initialize tracking
        entity_matches = []
        relationship_matches = []
        dimension_matches = []
        
        total_extracted = 0
        total_expected = 0
        
        # Evaluate based on prompt type
        if prompt_type == 'entity_extraction':
            extracted_entities = parsed_response.get('entities', [])
            expected_entities = ground_truth.get('entities', [])
            
            total_extracted = len(extracted_entities)
            total_expected = len(expected_entities)
            
            # Find matches
            for extracted in extracted_entities:
                best_match = None
                best_score = 0.0
                
                for expected in expected_entities:
                    score = self.match_entity(extracted, expected)
                    if score > best_score and score > 0.7:  # Threshold for valid match
                        best_score = score
                        best_match = expected
                
                if best_match:
                    entity_matches.append(FactualMatch(extracted, best_match, best_score, 'entity'))
        
        elif prompt_type == 'relationship_extraction':
            extracted_relationships = parsed_response.get('relationships', [])
            expected_relationships = ground_truth.get('relationships', [])
            
            total_extracted = len(extracted_relationships)
            total_expected = len(expected_relationships)
            
            # Find matches
            for extracted in extracted_relationships:
                best_match = None
                best_score = 0.0
                
                for expected in expected_relationships:
                    score = self.match_relationship(extracted, expected)
                    if score > best_score and score > 0.7:
                        best_score = score
                        best_match = expected
                
                if best_match:
                    relationship_matches.append(FactualMatch(extracted, best_match, best_score, 'relationship'))
        
        elif prompt_type == 'dimension_extraction':
            extracted_dimensions = parsed_response.get('dimensions', [])
            expected_dimensions = ground_truth.get('dimensions', [])
            
            total_extracted = len(extracted_dimensions)
            total_expected = len(expected_dimensions)
            
            # Find matches
            for extracted in extracted_dimensions:
                best_match = None
                best_score = 0.0
                
                for expected in expected_dimensions:
                    score = self.match_dimension(extracted, expected)
                    if score > best_score and score > 0.7:
                        best_score = score
                        best_match = expected
                
                if best_match:
                    dimension_matches.append(FactualMatch(extracted, best_match, best_score, 'dimension'))
        
        # Calculate precision, recall, F1
        all_matches = entity_matches + relationship_matches + dimension_matches
        true_positives = len(all_matches)
        
        precision = true_positives / total_extracted if total_extracted > 0 else 0.0
        recall = true_positives / total_expected if total_expected > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Accuracy breakdown
        accuracy_breakdown = {
            'json_validity': 1.0 if json_valid else 0.0,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
        
        return PromptEvaluationResult(
            prompt_type=prompt_type,
            provider=provider,
            sample=sample_name,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            entity_matches=entity_matches,
            relationship_matches=relationship_matches,
            dimension_matches=dimension_matches,
            json_valid=json_valid,
            total_extracted=total_extracted,
            total_expected=total_expected,
            accuracy_breakdown=accuracy_breakdown
        )
    
    def evaluate_experiment_results(self, experiment_results: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate entire experiment using ground truth"""
        
        evaluation = {
            'timestamp': datetime.now().isoformat(),
            'evaluation_type': 'ground_truth_factual_accuracy',
            'source_experiment': experiment_results.get('timestamp'),
            'prompt_evaluations': {},
            'summary': {
                'prompt_effectiveness': {},
                'provider_comparison': {},
                'overall_statistics': {}
            }
        }
        
        all_f1_scores = []
        prompt_scores = {}
        provider_scores = {}
        
        # Evaluate each sample/prompt/provider combination
        for sample_name, sample_results in experiment_results.get('results', {}).items():
            evaluation['prompt_evaluations'][sample_name] = {}
            
            for prompt_type, prompt_results in sample_results.items():
                evaluation['prompt_evaluations'][sample_name][prompt_type] = {}
                
                if prompt_type not in prompt_scores:
                    prompt_scores[prompt_type] = []
                
                for provider, result in prompt_results.items():
                    if result.get('success') and result.get('content'):
                        try:
                            eval_result = self.evaluate_prompt_response(
                                sample_name, prompt_type, provider, result['content']
                            )
                            
                            evaluation['prompt_evaluations'][sample_name][prompt_type][provider] = {
                                'precision': eval_result.precision,
                                'recall': eval_result.recall,
                                'f1_score': eval_result.f1_score,
                                'json_valid': eval_result.json_valid,
                                'total_extracted': eval_result.total_extracted,
                                'total_expected': eval_result.total_expected,
                                'matches_found': len(eval_result.entity_matches + eval_result.relationship_matches + eval_result.dimension_matches),
                                'accuracy_breakdown': eval_result.accuracy_breakdown
                            }
                            
                            # Track for summary
                            all_f1_scores.append(eval_result.f1_score)
                            prompt_scores[prompt_type].append(eval_result.f1_score)
                            
                            if provider not in provider_scores:
                                provider_scores[provider] = []
                            provider_scores[provider].append(eval_result.f1_score)
                            
                        except Exception as e:
                            evaluation['prompt_evaluations'][sample_name][prompt_type][provider] = {
                                'error': str(e),
                                'precision': 0.0,
                                'recall': 0.0,
                                'f1_score': 0.0
                            }
        
        # Calculate summary statistics
        for prompt_type, scores in prompt_scores.items():
            if scores:
                evaluation['summary']['prompt_effectiveness'][prompt_type] = {
                    'average_f1': statistics.mean(scores),
                    'std_dev': statistics.stdev(scores) if len(scores) > 1 else 0.0,
                    'min_f1': min(scores),
                    'max_f1': max(scores),
                    'sample_count': len(scores),
                    'effectiveness_level': self.get_effectiveness_level(statistics.mean(scores))
                }
        
        for provider, scores in provider_scores.items():
            if scores:
                evaluation['summary']['provider_comparison'][provider] = {
                    'average_f1': statistics.mean(scores),
                    'std_dev': statistics.stdev(scores) if len(scores) > 1 else 0.0,
                    'sample_count': len(scores)
                }
        
        evaluation['summary']['overall_statistics'] = {
            'mean_f1_score': statistics.mean(all_f1_scores) if all_f1_scores else 0.0,
            'std_dev': statistics.stdev(all_f1_scores) if len(all_f1_scores) > 1 else 0.0,
            'total_evaluations': len(all_f1_scores),
            'best_prompt': max(prompt_scores.keys(), key=lambda k: statistics.mean(prompt_scores[k])) if prompt_scores else None,
            'worst_prompt': min(prompt_scores.keys(), key=lambda k: statistics.mean(prompt_scores[k])) if prompt_scores else None
        }
        
        return evaluation
    
    def get_effectiveness_level(self, f1_score: float) -> str:
        """Determine effectiveness level based on F1 score"""
        if f1_score >= 0.8:
            return "Excellent"
        elif f1_score >= 0.6:
            return "Good"
        elif f1_score >= 0.4:
            return "Fair"
        else:
            return "Poor"

def main():
    """Main function for command line usage"""
    try:
        evaluator = GroundTruthEvaluator()
        print("Ground truth evaluator initialized successfully")
        return 0
    except Exception as e:
        print(f"Ground truth evaluator initialization failed: {str(e)}")
        return 1

if __name__ == "__main__":
    exit(main())