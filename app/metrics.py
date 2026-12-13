from prometheus_client import Counter, Histogram

REQUESTS = Counter("ops_requests_total", "Requests submitted")
ANALYSES = Counter("ops_analyses_total", "Agent analyses", ["outcome"])
DECISIONS = Counter("ops_decisions_total", "Human decisions", ["decision"])
EXECUTIONS = Counter("ops_executions_total", "Executions", ["operation", "outcome"])
ANALYSIS_SECONDS = Histogram("ops_analysis_seconds", "Agent analysis latency")
EXECUTION_SECONDS = Histogram("ops_execution_seconds", "Execution latency")
AI_FALLBACKS = Counter("ops_ai_fallbacks_total", "Calls answered by a rule-based fallback because an AI service failed",
                       ["service", "component"])
