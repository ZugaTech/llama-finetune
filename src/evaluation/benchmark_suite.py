BENCHMARKS = [
    {
        "instruction": "Write a python function to add two numbers.",
        "expected": "def add(a, b):\n    return a + b",
        "tests": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]
    },
    {
        "instruction": "Return the first element of a list.",
        "expected": "def first_element(lst):\n    return lst[0]",
        "tests": ["assert first_element([10, 20]) == 10"]
    }
]

def load_benchmarks():
    return BENCHMARKS
