from .rag import ask


def main():
    print("Offline AI STEM Tutor - Gemini RAG Version")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = ask(question)
        print("\nANSWER:\n")
        print(result["answer"])
        print("\nSOURCES:")
        for source in result["sources"]:
            print(f"- {source['source']}, page {source['page']}")
        print(f"\nTime: {result['response_time_seconds']} seconds")
        print("-" * 60)


if __name__ == "__main__":
    main()
