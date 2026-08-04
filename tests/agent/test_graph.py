# tests/agent/test_graph.py
import pytest
from unittest.mock import patch, MagicMock
from agent.state import AgentState, TrajectoryStep
from agent.nodes import planner_node, retriever_node, synthesizer_node, should_continue


MINIMAL_STATE: AgentState = {
    "question": "What is attention in transformers?",
    "sub_goals": [],
    "current_goal_idx": 0,
    "goal_attempts": 0,
    "tried_tools_for_goal": [],
    "contexts": [],
    "trajectory": [],
    "final_answer": "",
    "step_count": 0,
    "max_steps": 6,
}


def test_planner_returns_sub_goals():
    mock_llm_response = MagicMock()
    mock_llm_response.content = '["What is attention?", "transformer architecture"]'
    with patch("agent.nodes._llm") as mock_llm:
        mock_llm.invoke.return_value = mock_llm_response
        result = planner_node(MINIMAL_STATE)
    assert isinstance(result["sub_goals"], list)
    assert len(result["sub_goals"]) >= 1
    assert result["current_goal_idx"] == 0
    assert len(result["trajectory"]) == 1


def test_planner_handles_invalid_json():
    mock_llm_response = MagicMock()
    mock_llm_response.content = "not valid json"
    with patch("agent.nodes._llm") as mock_llm:
        mock_llm.invoke.return_value = mock_llm_response
        result = planner_node(MINIMAL_STATE)
    # Falls back to original question as single sub-goal
    assert result["sub_goals"] == [MINIMAL_STATE["question"]]


def _mock_tool_call_response(tool_name: str, args: dict):
    response = MagicMock()
    response.tool_calls = [{"name": tool_name, "args": args, "id": "call_1"}]
    return response


def test_retriever_appends_contexts():
    state = {**MINIMAL_STATE, "sub_goals": ["attention mechanism"], "current_goal_idx": 0}
    mock_results = ["passage A", "passage B"]
    mock_vector_search = MagicMock()
    mock_vector_search.invoke.return_value = mock_results
    with patch("agent.nodes._llm_with_tools") as mock_llm, \
         patch("agent.nodes.RETRIEVAL_TOOLS", {"vector_search": mock_vector_search}), \
         patch("agent.nodes.vector_search", mock_vector_search):
        mock_llm.invoke.return_value = _mock_tool_call_response("vector_search", {"query": "attention mechanism"})
        result = retriever_node(state)
    assert result["contexts"] == mock_results
    assert result["current_goal_idx"] == 1
    assert result["step_count"] == 1
    step = result["trajectory"][-1]
    assert step.tool_called == "vector_search"


def test_retriever_uses_keyword_search_when_selected():
    state = {**MINIMAL_STATE, "sub_goals": ["what is BERT"], "current_goal_idx": 0}
    mock_results = ["bert passage"]
    mock_keyword_search = MagicMock()
    mock_keyword_search.invoke.return_value = mock_results
    with patch("agent.nodes._llm_with_tools") as mock_llm, \
         patch("agent.nodes.RETRIEVAL_TOOLS", {"keyword_search": mock_keyword_search}):
        mock_llm.invoke.return_value = _mock_tool_call_response("keyword_search", {"query": "BERT"})
        result = retriever_node(state)
    assert result["contexts"] == mock_results
    step = result["trajectory"][-1]
    assert step.tool_called == "keyword_search"
    assert step.tool_args["query"] == "BERT"


def test_retriever_uses_hybrid_search_when_selected():
    state = {**MINIMAL_STATE, "sub_goals": ["ambiguous goal"], "current_goal_idx": 0}
    mock_results = ["fused passage"]
    mock_hybrid_search = MagicMock()
    mock_hybrid_search.invoke.return_value = mock_results
    with patch("agent.nodes._llm_with_tools") as mock_llm, \
         patch("agent.nodes.RETRIEVAL_TOOLS", {"hybrid_search": mock_hybrid_search}):
        mock_llm.invoke.return_value = _mock_tool_call_response("hybrid_search", {"query": "ambiguous goal"})
        result = retriever_node(state)
    assert result["contexts"] == mock_results
    step = result["trajectory"][-1]
    assert step.tool_called == "hybrid_search"


def test_retriever_falls_back_to_vector_search_without_tool_call():
    state = {**MINIMAL_STATE, "sub_goals": ["attention mechanism"], "current_goal_idx": 0}
    mock_results = ["passage A"]
    mock_vector_search = MagicMock()
    mock_vector_search.invoke.return_value = mock_results
    with patch("agent.nodes._llm_with_tools") as mock_llm, \
         patch("agent.nodes.RETRIEVAL_TOOLS", {}), \
         patch("agent.nodes.vector_search", mock_vector_search):
        no_call_response = MagicMock()
        no_call_response.tool_calls = []
        mock_llm.invoke.return_value = no_call_response
        result = retriever_node(state)
    step = result["trajectory"][-1]
    assert step.tool_called == "vector_search"
    assert result["contexts"] == mock_results


def test_retriever_retries_with_different_tool_on_empty_result():
    state = {**MINIMAL_STATE, "sub_goals": ["obscure goal"], "current_goal_idx": 0, "goal_attempts": 0}
    mock_vector_search = MagicMock()
    mock_vector_search.invoke.return_value = []  # weak: nothing retrieved
    with patch("agent.nodes._llm_with_tools") as mock_llm, \
         patch("agent.nodes.RETRIEVAL_TOOLS", {"vector_search": mock_vector_search}):
        mock_llm.invoke.return_value = _mock_tool_call_response("vector_search", {"query": "obscure goal"})
        result = retriever_node(state)
    # Stays on the same sub-goal, records the attempt, doesn't advance.
    assert result["current_goal_idx"] == 0
    assert result["goal_attempts"] == 1
    assert result["tried_tools_for_goal"] == ["vector_search"]
    assert result["contexts"] == []
    assert result["step_count"] == 1


def test_retriever_excludes_already_tried_tools_from_prompt():
    state = {
        **MINIMAL_STATE,
        "sub_goals": ["obscure goal"],
        "current_goal_idx": 0,
        "goal_attempts": 1,
        "tried_tools_for_goal": ["vector_search"],
    }
    mock_keyword_search = MagicMock()
    mock_keyword_search.invoke.return_value = ["found it"]
    with patch("agent.nodes._llm_with_tools") as mock_llm, \
         patch("agent.nodes.RETRIEVAL_TOOLS", {"keyword_search": mock_keyword_search}):
        mock_llm.invoke.return_value = _mock_tool_call_response("keyword_search", {"query": "obscure goal"})
        retriever_node(state)
    prompt_messages = mock_llm.invoke.call_args[0][0]
    human_message = prompt_messages[-1].content
    assert "vector_search" in human_message  # listed as excluded


def test_retriever_gives_up_after_max_retries():
    state = {
        **MINIMAL_STATE,
        "sub_goals": ["obscure goal"],
        "current_goal_idx": 0,
        "goal_attempts": 2,  # already at RETRIEVAL_MAX_RETRIES
        "tried_tools_for_goal": ["vector_search", "keyword_search"],
    }
    mock_hybrid_search = MagicMock()
    mock_hybrid_search.invoke.return_value = []  # still weak
    with patch("agent.nodes._llm_with_tools") as mock_llm, \
         patch("agent.nodes.RETRIEVAL_TOOLS", {"hybrid_search": mock_hybrid_search}):
        mock_llm.invoke.return_value = _mock_tool_call_response("hybrid_search", {"query": "obscure goal"})
        result = retriever_node(state)
    # Retries exhausted: moves on instead of looping forever.
    assert result["current_goal_idx"] == 1
    assert result["goal_attempts"] == 0
    assert result["tried_tools_for_goal"] == []
    step = result["trajectory"][-1]
    assert "giving up" in step.observation


def test_should_continue_synthesize_when_goals_exhausted():
    state = {**MINIMAL_STATE, "sub_goals": ["goal1"], "current_goal_idx": 1, "step_count": 1}
    assert should_continue(state) == "synthesize"


def test_should_continue_retrieve_when_goals_remain():
    state = {**MINIMAL_STATE, "sub_goals": ["goal1", "goal2"], "current_goal_idx": 0, "step_count": 0}
    assert should_continue(state) == "retrieve"


def test_should_continue_synthesize_when_max_steps_hit():
    state = {**MINIMAL_STATE, "sub_goals": ["g1", "g2", "g3"], "current_goal_idx": 1, "step_count": 6}
    assert should_continue(state) == "synthesize"


def test_synthesizer_returns_answer():
    state = {**MINIMAL_STATE, "contexts": ["passage A"], "trajectory": []}
    mock_llm_response = MagicMock()
    mock_llm_response.content = "Attention is a mechanism that..."
    with patch("agent.nodes._llm") as mock_llm:
        mock_llm.invoke.return_value = mock_llm_response
        result = synthesizer_node(state)
    assert result["final_answer"] == "Attention is a mechanism that..."
    assert len(result["trajectory"]) == 1


def test_break_planner_forces_single_subgoal(monkeypatch):
    monkeypatch.setenv("BREAK_PLANNER", "1")
    mock_llm_response = MagicMock()
    mock_llm_response.content = '["What is attention in transformers?"]'
    with patch("agent.nodes._llm") as mock_llm:
        mock_llm.invoke.return_value = mock_llm_response
        result = planner_node({**MINIMAL_STATE, "question": "Compare attention in BERT vs GPT."})
    # With degraded planner, should return exactly 1 sub-goal
    assert len(result["sub_goals"]) == 1
