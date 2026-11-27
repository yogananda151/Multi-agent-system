"""
Agents Package
==============
Contains the core and specialized agents for the CD-NS-KG-MAS system:
- Agent 1: Syllabus & Requirement Analyzer
- Agent 2: Cross-Chapter Knowledge Graph & NCERT Textbook Retriever
- Agent 3: Few-Shot Multimodal Prompt Constructor
- Agent 4: Question & Solution Generator (Gemini + Synthetic Fallback)
- Specialized Agents: DistractorRanker, ConstraintAgent, FormulationAgent, VerificationAgent
"""

from .agent_1_requirement_analysis import (
    RequirementAnalysisAgent,
    DEFAULT_TOPICS,
    load_dataset_records,
)
from .agent_2_kg_retrieval import KnowledgeGraphRetrievalAgent
from .agent_3_prompt_construction import PromptConstructionAgent
from .agent_4_question_generation import (
    MultimodalChemistryAgent,
    ImageQuestionEngine,
    TextQuestionEngine,
    ORGANIC_BANK,
    INORGANIC_BANK,
    generate_matrix_match_question,
    export_sft_dataset,
)
from .specialized_agents import (
    ConstraintAgent,
    DistractorRanker,
    DistractorAgent,
    FormulationAgent,
    VerificationAgent,
)

# Friendly aliases
Agent1RequirementAnalysis = RequirementAnalysisAgent
Agent2KGRetrieval = KnowledgeGraphRetrievalAgent
Agent3PromptConstruction = PromptConstructionAgent
Agent4QuestionGeneration = MultimodalChemistryAgent

__all__ = [
    "RequirementAnalysisAgent",
    "Agent1RequirementAnalysis",
    "DEFAULT_TOPICS",
    "load_dataset_records",
    "KnowledgeGraphRetrievalAgent",
    "Agent2KGRetrieval",
    "PromptConstructionAgent",
    "Agent3PromptConstruction",
    "MultimodalChemistryAgent",
    "Agent4QuestionGeneration",
    "ImageQuestionEngine",
    "TextQuestionEngine",
    "ORGANIC_BANK",
    "INORGANIC_BANK",
    "generate_matrix_match_question",
    "export_sft_dataset",
    "ConstraintAgent",
    "DistractorRanker",
    "DistractorAgent",
    "FormulationAgent",
    "VerificationAgent",
]
