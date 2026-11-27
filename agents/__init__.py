"""
Agents Package
==============
Contains the core and specialized agents for the CD-NS-KG-MAS system:
- Agent 1: Syllabus & Requirement Analyzer
- Agent 2: Cross-Chapter Knowledge Graph & NCERT Textbook Retriever
- Agent 3: Few-Shot Multimodal Prompt Constructor
- Agent 4: Question & Solution Generator (Gemini + Synthetic Fallback)
- Specialized Agents: DistractorRanker (DPO preference pair generator)
"""

try:
    from agent_1_requirement_analysis import Agent1RequirementAnalysis
    from agent_2_kg_retrieval import Agent2KGRetrieval
    from agent_3_prompt_construction import Agent3PromptConstruction
    from agent_4_question_generation import Agent4QuestionGeneration
    from specialized_agents import DistractorRanker
except ImportError:
    from .agent_1_requirement_analysis import Agent1RequirementAnalysis
    from .agent_2_kg_retrieval import Agent2KGRetrieval
    from .agent_3_prompt_construction import Agent3PromptConstruction
    from .agent_4_question_generation import Agent4QuestionGeneration
    from .specialized_agents import DistractorRanker

__all__ = [
    "Agent1RequirementAnalysis",
    "Agent2KGRetrieval",
    "Agent3PromptConstruction",
    "Agent4QuestionGeneration",
    "DistractorRanker",
]
