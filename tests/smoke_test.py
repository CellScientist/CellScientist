import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_scientist.llm import create_client, get_response_from_llm
from ai_scientist.treesearch.backend import query
from ai_scientist.treesearch.backend.utils import FunctionSpec


MODEL = os.environ.get("MODEL", "gpt-5.6-sol")


def main() -> None:
    client, client_model = create_client(MODEL)
    response, _ = get_response_from_llm(
        prompt="Reply with exactly: OK",
        client=client,
        model=client_model,
        system_message="You are a connectivity test.",
        temperature=0,
    )
    print(f"Direct client: {response.strip()}")

    response = query(
        system_message="You are a connectivity test.",
        user_message="Reply with exactly: OK",
        model=MODEL,
        temperature=0,
        max_tokens=16,
    )
    print(f"Tree-search backend: {response.strip()}")

    status_spec = FunctionSpec(
        name="report_status",
        description="Report the connectivity test status.",
        json_schema={
            "type": "object",
            "properties": {"status": {"type": "string", "enum": ["ok"]}},
            "required": ["status"],
        },
    )
    response = query(
        system_message="You are a connectivity test.",
        user_message="Report a successful status.",
        model=MODEL,
        temperature=0,
        max_tokens=32,
        func_spec=status_spec,
    )
    if response.get("status") != "ok":
        raise RuntimeError(f"Unexpected function-call result: {response}")
    print("Function calling: OK")


if __name__ == "__main__":
    main()
