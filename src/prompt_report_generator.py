import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

from data_manager import DataManager

class PromptAnalysisReportGenerator:
    """Generates comprehensive reports focused on prompt effectiveness analysis"""
    
    def __init__(self):
        self.data_manager = DataManager()
    
    def generate_report_from_latest(self) -> str:
        """Generate prompt analysis report from the most recent analysis"""
        try:
            # Find latest prompt analysis file
            analysis_files = [f for f in self.data_manager.get_results_files() if 'prompt-analysis.json' in f]
            if not analysis_files:
                raise FileNotFoundError("No prompt analysis files found. Run prompt analysis first.")
            
            latest_analysis_file = analysis_files[0]  # Already sorted by recency
            analysis_path = self.data_manager.results_dir / latest_analysis_file
            
            print(f"Generating prompt analysis report from: {analysis_path}")
            
            # Load analysis data
            with open(analysis_path, 'r', encoding='utf-8') as f:
                analysis = json.load(f)
            
            # Generate markdown report
            report_content = self._build_prompt_analysis_report(analysis)
            
            # Save report
            report_filename = latest_analysis_file.replace('-prompt-analysis.json', '-prompt-report.md')
            report_path = self.data_manager.results_dir / report_filename
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            print(f"Prompt analysis report generated: {report_path}")
            return str(report_path)
            
        except Exception as e:
            raise Exception(f"Failed to generate prompt analysis report: {str(e)}")
    
    def _build_prompt_analysis_report(self, analysis: Dict[str, Any]) -> str:
        """Build comprehensive prompt effectiveness analysis report"""
        
        report = f"""# Prompt Engineering Effectiveness Analysis

*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*

## Executive Summary

This report analyzes the effectiveness of knowledge graph extraction prompts using ground truth evaluation. The analysis measures factual accuracy through precision, recall, and F1-score metrics to determine which prompt designs are most effective at extracting correct information.

### Key Results

{self._generate_executive_summary(analysis)}

---

## Methodology: Ground Truth Evaluation

### Evaluation Approach

**Ground Truth Benchmarking:**
- Each sample text has manually verified expected entities, relationships, and dimensions
- AI responses are matched against known facts using semantic similarity and numerical tolerance
- Factual accuracy is measured using precision/recall/F1-score rather than generic schema compliance

**Evaluation Metrics:**
- **Precision**: How many extracted facts are actually correct?
- **Recall**: How many expected facts were successfully found?
- **F1-Score**: Harmonic mean of precision and recall (overall effectiveness)
- **JSON Compliance**: Ability to follow structured output format

### Why This Approach is Better

Unlike generic schema validation, this evaluation:
- Validates actual factual correctness against known ground truth
- Measures prompt effectiveness at extracting specific information
- Provides actionable insights for prompt improvement
- Focuses on the core task: accurate knowledge extraction

---

## Prompt Effectiveness Results

### Prompt Performance Rankings

{self._generate_prompt_rankings_table(analysis)}

### Detailed Performance Analysis

{self._generate_detailed_performance_analysis(analysis)}

---

## Prompt Engineering Insights

{self._generate_prompt_insights(analysis)}

---

## Factual Accuracy Analysis

{self._generate_factual_accuracy_analysis(analysis)}

---

## Key Findings

{self._generate_key_findings(analysis)}

---

## Actionable Recommendations

{self._generate_recommendations_section(analysis)}

---

## Prompt Improvement Strategies

{self._generate_improvement_strategies(analysis)}

---

## Statistical Analysis

{self._generate_statistical_analysis(analysis)}

---

## Next Steps for Prompt Engineering

{self._generate_next_steps(analysis)}

---

## Appendix: Technical Details

### Ground Truth Validation Process

1. **Entity Matching**: Semantic similarity between extracted and expected entity names (60% weight) plus type matching (40% weight)
2. **Relationship Matching**: Type matching (40%) + source entity (30%) + target entity (30%) similarity
3. **Dimension Matching**: Name similarity (40%) + numerical value accuracy with 5% tolerance (60%)
4. **Match Threshold**: Minimum 70% similarity score required for positive match

### Scoring Methodology

- **Precision** = True Positives / (True Positives + False Positives)
- **Recall** = True Positives / (True Positives + False Negatives)  
- **F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)

### Effectiveness Thresholds

- **Excellent**: F1-Score ≥ 0.8
- **Good**: F1-Score ≥ 0.6
- **Fair**: F1-Score ≥ 0.4
- **Poor**: F1-Score < 0.4

---

*This report provides actionable insights for prompt engineering based on factual accuracy rather than format compliance. Use these findings to iteratively improve your prompt designs for better knowledge extraction performance.*

**Report Generation Time:** {datetime.now().isoformat()}  
**Analysis Source:** {analysis.get('source_evaluation', 'Unknown')}  
**Total Evaluations:** {analysis.get('key_insights', {}).get('total_evaluations', 'N/A')}
"""
        return report
    
    def _generate_executive_summary(self, analysis: Dict[str, Any]) -> str:
        """Generate executive summary section"""
        key_insights = analysis.get('key_insights', {})
        
        return f"""- **Most Effective Prompt:** {key_insights.get('most_effective_prompt', 'N/A').replace('_', ' ').title()}
- **Least Effective Prompt:** {key_insights.get('least_effective_prompt', 'N/A').replace('_', ' ').title()}
- **Performance Gap:** {key_insights.get('performance_gap', 0):.1%} between best and worst prompts
- **Overall F1-Score:** {key_insights.get('overall_prompt_quality', 0):.1%} factual accuracy
- **Improvement Potential:** {key_insights.get('improvement_potential', 0):.1%} room for enhancement
- **Prompt Consistency:** {'High' if key_insights.get('prompt_consistency_variance', 0) < 0.1 else 'Medium' if key_insights.get('prompt_consistency_variance', 0) < 0.2 else 'Variable'} variance across samples"""
    
    def _generate_prompt_rankings_table(self, analysis: Dict[str, Any]) -> str:
        """Generate prompt rankings table"""
        rankings = analysis.get('prompt_comparison', {}).get('rankings', [])
        
        table = """| Rank | Prompt Type | F1-Score | Effectiveness | Consistency | Samples |
|------|-------------|----------|---------------|-------------|---------|
"""
        
        for i, prompt in enumerate(rankings, 1):
            consistency = "High" if prompt.get('consistency_score', 0) > 0.8 else "Medium" if prompt.get('consistency_score', 0) > 0.6 else "Low"
            table += f"| {i} | **{prompt['prompt_type'].replace('_', ' ').title()}** | {prompt['average_f1']:.1%} | {prompt['effectiveness_level']} | {consistency} | {prompt['sample_count']} |\n"
        
        return table
    
    def _generate_detailed_performance_analysis(self, analysis: Dict[str, Any]) -> str:
        """Generate detailed performance analysis"""
        rankings = analysis.get('prompt_comparison', {}).get('rankings', [])
        prompt_performance = analysis.get('prompt_performance', {})
        
        if not rankings:
            return "No performance data available."
        
        analysis_text = ""
        
        for i, prompt_data in enumerate(rankings):
            prompt_type = prompt_data['prompt_type']
            performance = prompt_performance.get(prompt_type, {})
            
            rank_text = ["🥇 **Top Performer**", "🥈 **Second Place**", "🥉 **Third Place**", "**Bottom Performer**"][min(i, 3)]
            
            analysis_text += f"""
#### {rank_text}: {prompt_type.replace('_', ' ').title()}

- **F1-Score:** {prompt_data['average_f1']:.1%} ({prompt_data['effectiveness_level'].lower()})
- **Consistency:** {performance.get('consistency', 'Unknown')} (range: {performance.get('performance_range', 0):.1%})
- **Sample Coverage:** {prompt_data['sample_count']} evaluations
"""
            
            # Add specific insights based on performance
            if prompt_data['average_f1'] >= 0.8:
                analysis_text += "- **Strengths:** Excellent factual accuracy - suitable for production use\n"
            elif prompt_data['average_f1'] >= 0.6:
                analysis_text += "- **Status:** Good performance with room for optimization\n"
            elif prompt_data['average_f1'] >= 0.4:
                analysis_text += "- **Needs Work:** Fair performance requiring prompt engineering improvements\n"
            else:
                analysis_text += "- **Critical:** Poor performance requiring major prompt redesign\n"
        
        return analysis_text
    
    def _generate_prompt_insights(self, analysis: Dict[str, Any]) -> str:
        """Generate prompt engineering insights"""
        detailed = analysis.get('detailed_analysis', {})
        strengths_weaknesses = detailed.get('prompt_strengths_weaknesses', {})
        
        insights = "### What Makes Prompts Effective?\n\n"
        
        for prompt_type, sw_data in strengths_weaknesses.items():
            strengths = sw_data.get('strengths', [])
            weaknesses = sw_data.get('weaknesses', [])
            
            if strengths or weaknesses:
                insights += f"**{prompt_type.replace('_', ' ').title()}:**\n"
                
                if strengths:
                    insights += "- ✅ Strengths: " + "; ".join(strengths) + "\n"
                if weaknesses:
                    insights += "- ❌ Weaknesses: " + "; ".join(weaknesses) + "\n"
                insights += "\n"
        
        return insights
    
    def _generate_factual_accuracy_analysis(self, analysis: Dict[str, Any]) -> str:
        """Generate factual accuracy analysis"""
        detailed = analysis.get('detailed_analysis', {})
        json_success = detailed.get('json_parsing_success', {})
        pr_analysis = detailed.get('precision_recall_analysis', {})
        
        accuracy_text = "### JSON Format Compliance\n\n"
        
        for prompt_type, json_data in json_success.items():
            success_rate = json_data['success_rate']
            status_emoji = "✅" if success_rate >= 0.9 else "⚠️" if success_rate >= 0.7 else "❌"
            accuracy_text += f"- {status_emoji} **{prompt_type.replace('_', ' ').title()}:** {success_rate:.1%} JSON compliance\n"
        
        accuracy_text += "\n### Precision vs Recall Analysis\n\n"
        
        for prompt_type, pr_data in pr_analysis.items():
            precision = pr_data['average_precision']
            recall = pr_data['average_recall']
            
            accuracy_text += f"**{prompt_type.replace('_', ' ').title()}:**\n"
            accuracy_text += f"- Precision: {precision:.1%} (accuracy of extracted facts)\n"
            accuracy_text += f"- Recall: {recall:.1%} (coverage of expected facts)\n"
            
            # Interpretation
            if precision > 0.8 and recall > 0.8:
                accuracy_text += "- **Interpretation:** Excellent - finds most facts and rarely wrong\n"
            elif precision > 0.8 and recall <= 0.8:
                accuracy_text += "- **Interpretation:** Conservative - accurate but misses some facts\n"
            elif precision <= 0.8 and recall > 0.8:
                accuracy_text += "- **Interpretation:** Liberal - finds most facts but includes incorrect ones\n"
            else:
                accuracy_text += "- **Interpretation:** Needs improvement - both accuracy and coverage are low\n"
            
            accuracy_text += "\n"
        
        return accuracy_text
    
    def _generate_key_findings(self, analysis: Dict[str, Any]) -> str:
        """Generate key findings section"""
        key_insights = analysis.get('key_insights', {})
        quality_dist = key_insights.get('quality_distribution', {})
        
        findings = f"""### Primary Findings

1. **Prompt Effectiveness Range:** {key_insights.get('performance_gap', 0):.1%} gap between best ({key_insights.get('most_effective_prompt', 'N/A')}) and worst ({key_insights.get('least_effective_prompt', 'N/A')}) performing prompts
2. **Overall Quality:** {key_insights.get('overall_prompt_quality', 0):.1%} average F1-score across all prompts
3. **Consistency:** {key_insights.get('prompt_consistency_variance', 0):.1%} variance indicates {'stable' if key_insights.get('prompt_consistency_variance', 0) < 0.1 else 'moderate' if key_insights.get('prompt_consistency_variance', 0) < 0.2 else 'high'} variability in prompt performance
4. **Sample Coverage:** {key_insights.get('total_evaluations', 0)} total evaluations across all prompts

### Quality Distribution
"""
        
        for level, prompts in quality_dist.items():
            if prompts:
                findings += f"- **{level.title()}:** {len(prompts)} prompt(s) - {', '.join([p.replace('_', ' ').title() for p in prompts])}\n"
        
        findings += f"\n### Improvement Opportunity\n\n{key_insights.get('improvement_potential', 0):.1%} potential improvement available through prompt optimization"
        
        return findings
    
    def _generate_recommendations_section(self, analysis: Dict[str, Any]) -> str:
        """Generate recommendations section"""
        recommendations = analysis.get('recommendations', {})
        
        sections = []
        
        # Prompt improvements
        prompt_improvements = recommendations.get('prompt_improvements', [])
        if prompt_improvements:
            sections.append("### Immediate Prompt Improvements\n" + 
                          "\n".join(f"- {rec}" for rec in prompt_improvements))
        
        # Methodology suggestions
        methodology_suggestions = recommendations.get('methodology_suggestions', [])
        if methodology_suggestions:
            sections.append("### Methodology Enhancements\n" + 
                          "\n".join(f"- {rec}" for rec in methodology_suggestions))
        
        # Next experiments
        next_experiments = recommendations.get('next_experiments', [])
        if next_experiments:
            sections.append("### Recommended Next Experiments\n" + 
                          "\n".join(f"- {rec}" for rec in next_experiments))
        
        return "\n\n".join(sections)
    
    def _generate_improvement_strategies(self, analysis: Dict[str, Any]) -> str:
        """Generate improvement strategies based on analysis"""
        
        strategies = """### Evidence-Based Improvement Strategies

Based on the factual accuracy analysis, here are specific strategies for enhancing prompt effectiveness:

#### 1. **JSON Compliance Enhancement**
- Add explicit JSON formatting examples in prompt instructions
- Include error examples showing what NOT to do
- Use structured templates with clear field requirements

#### 2. **Precision Improvement (Reducing False Positives)**
- Add more specific criteria for what constitutes a valid entity/relationship/dimension
- Include negative examples in prompts
- Specify confidence thresholds

#### 3. **Recall Enhancement (Reducing False Negatives)**
- Provide more comprehensive examples covering edge cases
- Use prompt chains that encourage thorough analysis
- Add explicit instructions to "look for all possible..." instances

#### 4. **Consistency Optimization**
- Standardize prompt structure across all types
- Use consistent terminology and formatting requirements
- Test prompts across multiple sample variations

#### 5. **Domain-Specific Tuning**
- Include business domain context in prompts
- Add examples specific to financial/business entities
- Specify expected entity types for the domain
"""
        
        return strategies
    
    def _generate_statistical_analysis(self, analysis: Dict[str, Any]) -> str:
        """Generate statistical analysis section"""
        key_insights = analysis.get('key_insights', {})
        
        return f"""### Performance Statistics

- **Mean F1-Score:** {key_insights.get('overall_prompt_quality', 0):.3f}
- **Standard Deviation:** {key_insights.get('prompt_consistency_variance', 0):.3f}
- **Performance Range:** {key_insights.get('performance_gap', 0):.3f}
- **Sample Size:** {key_insights.get('total_evaluations', 0)} evaluations

### Statistical Significance

The evaluation uses ground truth validation with factual accuracy metrics, providing more reliable assessment than format-only validation. Sample size and variance indicate the reliability of these results for prompt engineering decisions.
"""
    
    def _generate_next_steps(self, analysis: Dict[str, Any]) -> str:
        """Generate next steps section"""
        return """### Immediate Actions

1. **Redesign Low-Performing Prompts:** Focus on prompts with F1-scores below 0.6
2. **Implement JSON Compliance Fixes:** Address format issues in prompts with <90% JSON success
3. **Test Prompt Variations:** A/B test modified versions of your current prompts
4. **Expand Ground Truth:** Add more sample texts to improve evaluation robustness

### Long-term Strategy

1. **Cross-Domain Validation:** Test prompts on different business domains
2. **Human-AI Comparison:** Compare AI extraction with human expert annotations  
3. **Production Deployment:** Use top-performing prompts for real-world applications
4. **Continuous Monitoring:** Track prompt performance on new data over time

### Assignment Deliverables

For your prompt engineering assignment, this analysis provides:
- **Creative Prompt Design:** Evidence of systematic prompt development
- **Output Analysis:** Quantitative assessment using precision/recall/F1 metrics
- **Insights & Recommendations:** Data-driven insights about effective prompt engineering strategies
"""

def main():
    """Main function for command line usage"""
    try:
        generator = PromptAnalysisReportGenerator()
        report_path = generator.generate_report_from_latest()
        print(f"Prompt analysis report successfully generated: {report_path}")
        return 0
    except Exception as e:
        print(f"Prompt analysis report generation failed: {str(e)}")
        return 1

if __name__ == "__main__":
    exit(main())