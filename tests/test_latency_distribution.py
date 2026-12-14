from scripts.analysis.latency_statistics import latency_distribution


def test_distribution_counts_only_measured_values_per_workload():
    rows = [
        {"workload": "a", "context_assembly_ms": "10", "response_processing_ms": "", "openshell_execution_ms": "5", "agent_tool_execution_ms": "7"},
        {"workload": "a", "context_assembly_ms": "30", "response_processing_ms": "", "openshell_execution_ms": "", "agent_tool_execution_ms": ""},
        {"workload": "b", "context_assembly_ms": "", "response_processing_ms": "8", "openshell_execution_ms": "", "agent_tool_execution_ms": ""},
    ]
    distribution = {
        (row["workload"], row["stage"]): row for row in latency_distribution(rows)
    }

    assert [key for key in distribution] == [
        ("all", "context_assembly_ms"), ("all", "response_processing_ms"), ("all", "openshell_execution_ms"),
        ("all", "agent_tool_execution_ms"),
        ("a", "context_assembly_ms"), ("a", "response_processing_ms"), ("a", "openshell_execution_ms"),
        ("a", "agent_tool_execution_ms"),
        ("b", "context_assembly_ms"), ("b", "response_processing_ms"), ("b", "openshell_execution_ms"),
        ("b", "agent_tool_execution_ms"),
    ]

    context_a = distribution[("a", "context_assembly_ms")]
    assert (context_a["n"], context_a["mean"], context_a["p50"], context_a["p95"]) == (2, 20.0, 20.0, 30.0)
    assert (context_a["min"], context_a["max"]) == (10.0, 30.0)

    response_a = distribution[("a", "response_processing_ms")]
    assert response_a["n"] == 0
    assert response_a["mean"] == ""

    context_all = distribution[("all", "context_assembly_ms")]
    assert context_all["n"] == 2
    assert distribution[("all", "response_processing_ms")]["n"] == 1
    assert distribution[("all", "agent_tool_execution_ms")]["n"] == 1
