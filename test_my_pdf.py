"""
Custom script to test vtool_agent on your high-resolution PDF image.
"""

from pathlib import Path
from vtool_agent import VisualToolRegistry, run_visual_agent
from vtool_agent.backends.local_qwen import LocalQwenBackend
from vtool_agent.docs_ingest import DocumentIngester

def main():
    print("=" * 70)
    print("Testing VTool Agent on Your PDF")
    print("=" * 70)

    # Setup backend (make sure vLLM server is running in Terminal 1)
    backend = LocalQwenBackend(
        base_url="http://localhost:8000",
        api_key="dummy",
        model="Qwen/Qwen2.5-VL-3B-Instruct",
    )
    tool_registry = VisualToolRegistry()

    # Ingest PDF
    print("\n[1] Looking for PDFs in sample_documents/...")
    docs_folder = Path("./sample_documents")

    if not docs_folder.exists() or not list(docs_folder.glob("*.pdf")):
        print("❌ No PDFs found in sample_documents/")
        print("\nPlease add your PDF:")
        print("  cp /path/to/your/file.pdf sample_documents/")
        return

    # Process all PDFs
    # DPI options: 150 (fast), 300 (default), 600 (high quality, slower)
    ingester = DocumentIngester(output_dir="./processed_docs", dpi=300)

    for pdf_path in docs_folder.glob("*.pdf"):
        print(f"\n[2] Processing: {pdf_path.name}")
        pages = ingester.ingest_pdf(pdf_path)
        print(f"    Extracted {len(pages)} page(s)")

        # Let user choose which page to analyze
        if len(pages) > 1:
            print(f"\n    Available pages: 1-{len(pages)}")
            try:
                page_num = int(input("    Which page to analyze? (default: 1): ") or "1")
                page_num = max(1, min(page_num, len(pages)))
            except:
                page_num = 1
        else:
            page_num = 1

        page_info = pages[page_num - 1]
        print(f"    Selected: Page {page_num}")

        # Show available questions
        print("\n[3] What would you like to know about this page?")
        print("\n    Example questions:")
        print("    1. What is the main content of this document?")
        print("    2. Extract all numbers and values from this page")
        print("    3. What are the key findings or conclusions?")
        print("    4. Summarize the tables and charts on this page")
        print("    5. What is the title and author?")
        print("    6. Custom question (you type it)")

        try:
            choice = int(input("\n    Choose 1-6 (default: 1): ") or "1")
        except:
            choice = 1

        questions = {
            1: "What is the main content of this document?",
            2: "Extract all numbers, values, and measurements from this page. List them clearly.",
            3: "What are the key findings or conclusions presented on this page?",
            4: "Summarize all tables, charts, and figures on this page. What data do they show?",
            5: "What is the title and author of this document? Also mention any dates or references.",
        }

        if choice == 6:
            question = input("    Your question: ")
        else:
            question = questions.get(choice, questions[1])

        print(f"\n[4] Processing page {page_num} with question:")
        print(f"    '{question}'")
        print("\n    This may take 10-30 seconds...")

        # Run the agent
        result = run_visual_agent(
            backend=backend,
            tool_registry=tool_registry,
            page_image=page_info["image"],
            user_instruction=question,
            metadata=None,  # No bbox metadata for now
        )

        # Display results
        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        print(f"\n📄 Document: {pdf_path.name}")
        print(f"📃 Page: {page_num} of {len(pages)}")
        print(f"❓ Question: {question}")
        print(f"\n✅ Success: {result['success']}")

        if result['tool_calls']:
            print(f"\n🔧 Tools Used: {len(result['tool_calls'])} call(s)")
            for i, call in enumerate(result['tool_calls'], 1):
                print(f"   {i}. Code executed:")
                print(f"      {call['code'][:100]}...")
                if call['error']:
                    print(f"      ❌ Error: {call['error']}")
        else:
            print("\n🔧 Tools Used: None (direct answer)")

        print(f"\n💬 Answer:\n")
        print(result['answer'])
        print("\n" + "=" * 70)

        # Ask if user wants to analyze another page
        if len(pages) > 1:
            again = input("\nAnalyze another page from this PDF? (y/n): ")
            if again.lower() != 'y':
                break

        # Ask if user wants to process another PDF
        more_pdfs = list(docs_folder.glob("*.pdf"))
        if len(more_pdfs) > 1:
            another = input("\nProcess another PDF? (y/n): ")
            if another.lower() != 'y':
                break

if __name__ == "__main__":
    main()
