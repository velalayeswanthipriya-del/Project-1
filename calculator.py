from typing import TypedDict, Optional, List
from pydantic import BaseModel, field_validator
from langgraph.graph import StateGraph, END
import ollama
import json
import re


class RailwayMathDSL(BaseModel):
    operation: str
    numbers: List[float]
    scenario: str = "railway"

    @field_validator("operation")
    @classmethod
    def validate_operation(cls, operation):
        allowed = ["add", "subtract", "multiply", "divide"]
        if operation not in allowed:
            raise ValueError("Only add, subtract, multiply and divide are allowed")
        return operation

    @field_validator("numbers")
    @classmethod
    def validate_numbers(cls, numbers):
        if len(numbers) < 2:
            raise ValueError("Minimum two numbers are required")
        return numbers


class AgentState(TypedDict):
    question: str
    raw_llm_response: Optional[str]
    dsl: Optional[dict]
    safe_dsl: Optional[RailwayMathDSL]
    answer: Optional[float]
    status: Optional[str]
    error: Optional[str]


def get_json_from_text(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No valid JSON found from LLM")
    return json.loads(match.group())


def railway_llm_node(state: AgentState):
    prompt = f"""
You are a Railway Safe Calculator Agent.

Convert the railway/math word problem into strict JSON.

Return only JSON in this format:
{{
  "operation": "add/subtract/multiply/divide",
  "numbers": [number1, number2],
  "scenario": "railway"
}}

Rules:
- Do not explain.
- Do not add markdown.
- Use only one operation.
- For words like drop, remove, decrease: use subtract.
- For words like add, increase, attach: use add.
- For split or divide: use divide.

User problem:
{state["question"]}
"""

    try:
        response = ollama.chat(
            model="llama3.2:1b",
            messages=[
                {"role": "system", "content": "You output only strict JSON."},
                {"role": "user", "content": prompt}
            ]
        )

        raw_text = response["message"]["content"]
        dsl_json = get_json_from_text(raw_text)

        return {
            "raw_llm_response": raw_text,
            "dsl": dsl_json,
            "status": "LLM generated Railway DSL"
        }

    except Exception as e:
        return {"error": f"LLM Parser Error: {str(e)}"}


def safety_guardian_node(state: AgentState):
    try:
        checked_dsl = RailwayMathDSL(**state["dsl"])

        if checked_dsl.operation == "divide":
            for num in checked_dsl.numbers[1:]:
                if num == 0:
                    return {
                        "error": "Safety Guardian blocked the task: division by zero is not allowed"
                    }

        if checked_dsl.scenario != "railway":
            return {
                "error": "Safety Guardian blocked the task: only railway scenario is allowed"
            }

        return {
            "safe_dsl": checked_dsl,
            "status": "Safety Guardian approved the DSL"
        }

    except Exception as e:
        return {"error": f"Safety Validation Error: {str(e)}"}


def execution_node(state: AgentState):
    try:
        data = state["safe_dsl"]
        result = data.numbers[0]

        for number in data.numbers[1:]:
            if data.operation == "add":
                result += number
            elif data.operation == "subtract":
                result -= number
            elif data.operation == "multiply":
                result *= number
            elif data.operation == "divide":
                result /= number

        return {
            "answer": result,
            "status": "Calculation executed successfully"
        }

    except Exception as e:
        return {"error": f"Execution Error: {str(e)}"}


def route_after_node(state: AgentState):
    if state.get("error"):
        return "stop"
    return "next"


graph = StateGraph(AgentState)

graph.add_node("railway_llm_parser", railway_llm_node)
graph.add_node("safety_guardian", safety_guardian_node)
graph.add_node("calculator_executor", execution_node)

graph.set_entry_point("railway_llm_parser")

graph.add_conditional_edges(
    "railway_llm_parser",
    route_after_node,
    {
        "next": "safety_guardian",
        "stop": END
    }
)

graph.add_conditional_edges(
    "safety_guardian",
    route_after_node,
    {
        "next": "calculator_executor",
        "stop": END
    }
)

graph.add_edge("calculator_executor", END)

railway_agent = graph.compile()


def run_railway_agent(question: str):
    initial_state = {
        "question": question,
        "raw_llm_response": None,
        "dsl": None,
        "safe_dsl": None,
        "answer": None,
        "status": None,
        "error": None
    }

    final_state = railway_agent.invoke(initial_state)

    print("\n========== Railway Safe Calculator Agent ==========")
    print("User Question:", question)
    print("Raw LLM Response:", final_state.get("raw_llm_response"))
    print("Generated DSL:", final_state.get("dsl"))
    print("Validated DSL:", final_state.get("safe_dsl"))

    if final_state.get("error"):
        print("Final Status: FAILED")
        print("Error:", final_state["error"])
    else:
        print("Final Status: SUCCESS")
        print("Answer:", final_state["answer"])

    return final_state


if __name__ == "__main__":
    user_question = input("Enter railway/math word problem: ")
    run_railway_agent(user_question)