"""Separate the training-only system instruction from ordinary and evaluation prompts."""

PRIVILEGED = (
    "Private reasoning-method instruction for the teacher: decompose the problem into "
    "explicit subgoals, track constraints and invariants, check boundary cases, and "
    "verify the chosen route against an independent alternative when possible. "
    "Use only the problem statement."
)
MATH_BUDGET = 10_240


def training_messages(problem: str, system: str | None = None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system}] if system else []
    user = problem + "\nPlease reason step by step, and put your final answer within \\boxed{}."
    return messages + [{"role": "user", "content": user}]


def math_messages(problem: str, budget: int = MATH_BUDGET) -> list[dict[str, str]]:
    user = (
        f"{problem}\nPlease reason step by step. You have a strict response budget of at "
        f"most {budget:,} generated tokens. Finish the reasoning and put the final answer "
        "within \\boxed{} before reaching that limit; prioritize completing the answer "
        "over extending the analysis."
    )
    return [{"role": "user", "content": user}]
