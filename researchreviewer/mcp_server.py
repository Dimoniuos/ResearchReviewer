import math
import statistics

from mcp.server.fastmcp import FastMCP


CALCULATIONS = ("difference", "percentage_points", "mean", "sample_stdev")


def calculate(operation, values):
    if operation not in CALCULATIONS or not 1 <= len(values) <= 200:
        raise ValueError("Неподдерживаемая операция или число значений")
    if not all(math.isfinite(value) and abs(value) <= 1e12 for value in values):
        raise ValueError("Числа должны быть конечными и не больше 10¹² по модулю")
    if operation in {"difference", "percentage_points"}:
        if len(values) != 2:
            raise ValueError("Для разности нужны два значения")
        if operation == "percentage_points" and not all(0 <= value <= 100 for value in values):
            raise ValueError("Процентные значения должны быть от 0 до 100")
        result = values[0] - values[1]
    elif operation == "sample_stdev":
        if len(values) < 2:
            raise ValueError("Для выборочного отклонения нужны минимум два значения")
        result = statistics.stdev(values)
    else:
        result = statistics.mean(values)
    return round(result, 10)


def make_server(corpus):
    server = FastMCP("ResearchReviewer", log_level="WARNING")

    @server.tool()
    def find_papers(query: str) -> dict[str, list[str]]:
        """Return IDs of matching passages in the local scientific corpus."""
        if not query.strip() or len(query) > 2500:
            raise ValueError("Недопустимый поисковый запрос")
        return {"sources": corpus.search(query)}

    @server.tool()
    def verify_calculation(operation: str, values: list[float]) -> dict[str, float]:
        """Recalculate a difference, percentage points, mean, or sample standard deviation."""
        return {"value": calculate(operation, values)}

    return server


if __name__ == "__main__":
    from researchreviewer.corpus import Corpus

    make_server(Corpus.load()).run(transport="stdio")
