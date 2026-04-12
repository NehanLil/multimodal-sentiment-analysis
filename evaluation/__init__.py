"""
Evaluation Module
=================
Provides evaluation infrastructure for benchmark testing and ablation studies.

Key Features:
- Standard benchmark loading (TweetEval)
- Multimodal ablation evaluation
- Statistical testing (bootstrap CI, McNemar's test)
- Publication-ready LaTeX generation
"""

from .eval_benchmark import (
    EvaluationSample,
    EvaluationResult,
    AblationResult,
    EVALUATION_DATASET,
    EXTENDED_DATASET,
    PROFANITY_CONTEXT_DATASET,
    evaluate_text_sentiment,
    evaluate_baseline,
    run_ablation_study,
    run_normalization_impact_study,
    run_profanity_context_study,
    print_results_table,
    generate_latex_table,
    generate_confusion_matrix_latex,
    # Statistical functions
    compute_bootstrap_ci,
    compute_all_cis,
    mcnemar_test,
    format_ci,
)

__all__ = [
    # Data structures
    "EvaluationSample",
    "EvaluationResult",
    "AblationResult",
    # Datasets
    "EVALUATION_DATASET",
    "EXTENDED_DATASET",
    "PROFANITY_CONTEXT_DATASET",
    # Evaluation functions
    "evaluate_text_sentiment",
    "evaluate_baseline",
    "run_ablation_study",
    "run_normalization_impact_study",
    "run_profanity_context_study",
    # Output formatters
    "print_results_table",
    "generate_latex_table",
    "generate_confusion_matrix_latex",
    # Statistical functions
    "compute_bootstrap_ci",
    "compute_all_cis",
    "mcnemar_test",
    "format_ci",
]
