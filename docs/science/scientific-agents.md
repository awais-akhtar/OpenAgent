# Scientific Agents

This page describes the scientific agent implemented in `openagent/science/agent.py`. For each task, it constructs a plan, runs a typed workflow locally, verifies the result and returns a report using the standard project context, model gateway and audit log.

```mermaid
flowchart LR
  Goal[Goal] --> Plan[Validated plan]
  Plan -->|invalid or unavailable| Fallback[Deterministic plan]
  Plan --> Context[Project memory and papers]
  Plan --> Tools[Tool router]
  Tools --> Code[Bounded Python runner]
  Tools --> Solver[Numerical solver]
  Code --> Verify[Verifier]
  Solver --> Verify
  Verify --> Report[Report]
  Verify --> Analysis[Evidence-bound analysis]
  Analysis --> Report
```

## Steps

1. A configured local model may propose a JSON plan. Schema validation rejects unknown workflows, extra fields, oversized steps and malformed assumptions. On any failure the deterministic planner is used.
2. Project memory and indexed paper records are searched for evidence.
3. The tool router runs a deterministic solver, or a Python script in a subprocess inside a temporary directory. The runner enforces a timeout (the route clamps it to 0.1 to 30 s, default 10 s) and a memory limit (32 MB to 16,384 MB, default 512 MB). An AST policy is applied before every original or repaired attempt.
4. A failed script is passed with its traceback to a deterministic repair step and, if a local model is configured, to a model repair step.
5. Values, units, residuals and constraints are checked ([Scientific Verification](scientific-verification.md)).
6. A local model may interpret the completed calculation. Each accepted claim must cite an evidence id produced by the run; other output is discarded.
7. The report lists the plan, attempts, repairs, execution time, peak memory, evidence, limitations and next actions. Timeouts and memory kills are recorded as resource-limit events. The transcript contains tool actions and evidence, not model reasoning.

## Isolation limits

The AST policy blocks specified imports and calls. During execution, a Python audit hook refuses process creation, socket creation and file access outside the job directory, including access triggered by text evaluated by a library such as `sympy.sympify`. These controls provide defence in depth but do not constitute a sandbox: native code or code that defeats interpreter-level controls can bypass them. A script runs with the user's rights. The direct-code route therefore requires `approved: true` in the request.

## External retrieval

Remote paper retrieval never happens by default. The local paper index accepts remote results only through an approved research callback supplied by the caller.
