from textwrap import indent

from fine_tuning_approach import print_finetuning_report, preview_dataset
from prompt_templates import get_template_specs
from rag_pipeline import answer_query, build_vectorstore


def print_header(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def run_assessment_demo() -> None:
    print_header("1) Advanced Prompt Engineering")
    templates = get_template_specs()
    for key, spec in templates.items():
        print(f"\nTemplate: {key}")
        print(f"Rationale: {spec.rationale}")

    print_header("2) RAG with FAISS")
    store = build_vectorstore()
    questions = [
        "What are common sepsis red flags in adults?",
        "How to optimize therapy for HFrEF with CKD and elevated potassium risk?",
        "For post-MI patient with elevated LDL despite statin, what are next guideline-aligned steps?",
    ]
    for q in questions:
        answer, chunks = answer_query(
            vectorstore=store,
            query=q,
            specialty="general",
            evidence="citations",
            answer_mode="retrieve",
            k=4,
        )
        print(f"\nQuery: {q}")
        print(indent(answer, prefix="  "))
        print("  Retrieved IDs:", ", ".join([c.source_id for c in chunks]))

    print_header("3) Fine-Tuning Approach")
    print_finetuning_report()
    preview_dataset()
    print("\nAssessment demo complete.")


def print_chat_help() -> None:
    print("\nCommands:")
    print("  /help")
    print("  /settings")
    print("  /specialty <value>")
    print("  /evidence <summary|guidelines|citations>")
    print("  /history <text>")
    print("  /clearhistory")
    print("  /exit")


def run_chatbot() -> None:
    print_header("Interactive Clinician Chatbot")
    print("Building FAISS index...")
    store = build_vectorstore()
    print("Ready. Ask your clinical question.")

    specialty = "general"
    evidence = "citations"
    history = "No history provided."

    while True:
        user_input = input("\nClinician> ").strip()
        if not user_input:
            continue

        if user_input == "/exit":
            print("Exiting chatbot.")
            break
        if user_input == "/help":
            print_chat_help()
            continue
        if user_input == "/settings":
            print(f"specialty={specialty} | evidence={evidence} | history={history}")
            continue
        if user_input.startswith("/specialty "):
            specialty = user_input.replace("/specialty ", "", 1).strip() or specialty
            print(f"Updated specialty: {specialty}")
            continue
        if user_input.startswith("/evidence "):
            value = user_input.replace("/evidence ", "", 1).strip()
            if value in {"summary", "guidelines", "citations"}:
                evidence = value
                print(f"Updated evidence: {evidence}")
            else:
                print("Use one of: summary, guidelines, citations")
            continue
        if user_input.startswith("/history "):
            history = user_input.replace("/history ", "", 1).strip() or history
            print("Updated patient history.")
            continue
        if user_input == "/clearhistory":
            history = "No history provided."
            print("History cleared.")
            continue
        if user_input.startswith("/"):
            print("Unknown command. Type /help")
            continue

        query = f"Specialty: {specialty}\nPatient history: {history}\nClinical question: {user_input}"
        answer, chunks = answer_query(
            vectorstore=store,
            query=query,
            specialty=specialty,
            evidence=evidence,
            answer_mode="retrieve",
            k=4,
        )

        print("\nAssistant:")
        print(indent(answer, prefix="  "))
        print("\nTop evidence:")
        for c in chunks:
            print(f"  - rank={c.rank} [{c.source_id}] {c.title} ({c.specialty}) score={c.score:.4f}")


def main() -> None:
    print("\nIntelligent Clinician Assistant")
    print("1) Interactive chatbot")
    print("2) Full assessment demo")
    print("3) Exit")

    while True:
        choice = input("\nEnter choice (1/2/3): ").strip()
        if choice == "1":
            run_chatbot()
            break
        if choice == "2":
            run_assessment_demo()
            break
        if choice == "3":
            print("Exiting.")
            break
        print("Invalid choice. Enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
