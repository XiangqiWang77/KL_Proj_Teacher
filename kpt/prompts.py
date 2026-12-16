"""Only the training scorer receives a worked reference solution."""

MATH_BUDGET = 10_240
TEACHER_INSTRUCTION = (
    "After reading the reference solution, make sure you understand the reasoning behind "
    "each step. Do not copy or paraphrase it. Now solve the problem on your own, "
    "reasoning step by step, and put your final answer within \\boxed{}."
)


def student_messages(problem: str) -> list[dict[str, str]]:
    text = problem + "\nPlease reason step by step, and put your final answer within \\boxed{}."
    return [{"role": "user", "content": text}]


def teacher_messages(
    problem: str, reference_solution: str, *, instruction: str = TEACHER_INSTRUCTION
) -> list[dict[str, str]]:
    if not isinstance(reference_solution, str) or not reference_solution.strip():
        raise ValueError("The teacher requires a nonempty reference_solution")
    if not instruction.strip():
        raise ValueError("Missing teacher instruction")
    text = (
        f"{problem}\n"
        "Here is a reference solution to this problem:\n"
        "=== Reference Solution Begin ===\n"
        f"{reference_solution}\n"
        "=== Reference Solution End ===\n"
        f"{instruction}"
    )
    return [{"role": "user", "content": text}]


def math_messages(problem: str, budget: int = MATH_BUDGET) -> list[dict[str, str]]:
    user = (
        f"{problem}\nPlease reason step by step. You have a strict response budget of at "
        f"most {budget:,} generated tokens. Finish the reasoning and put the final answer "
        "within \\boxed{} before reaching that limit; prioritize completing the answer "
        "over extending the analysis."
    )
    return [{"role": "user", "content": user}]
