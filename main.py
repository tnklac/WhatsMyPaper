"""Command-line entry point for the paper search workflow."""

import argparse
import json

from nodes.paper_search_node import paper_search_node


def main():
    parser = argparse.ArgumentParser(description="Find research papers from a natural-language description.")
    parser.add_argument("description", help="Describe the papers you want to find.")
    parser.add_argument("--top-k", type=int, default=10, help="Maximum number of papers to return (default: 10).")
    args = parser.parse_args()

    result = paper_search_node({"description": args.description, "top_k": args.top_k})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
