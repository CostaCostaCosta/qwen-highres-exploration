"""
Example script demonstrating how to use the vtool_agent package.

This script shows:
1. Setting up a local Qwen backend (vLLM server)
2. Ingesting documents
3. Running the visual agent on document pages
"""

from pathlib import Path
from PIL import Image

from vtool_agent import VisualToolRegistry, run_visual_agent
from vtool_agent.backends.local_qwen import LocalQwenBackend
from vtool_agent.docs_ingest import DocumentIngester


def main():
    print("=" * 60)
    print("VTool Agent Example")
    print("=" * 60)

    # Step 1: Set up the backend
    # Make sure you have vLLM server running:
    # vllm serve Qwen/Qwen2.5-VL-3B-Instruct --dtype bfloat16 --port 8000 --api-key dummy
    print("\n[1] Setting up Qwen backend...")
    backend = LocalQwenBackend(
        base_url="http://localhost:8000",
        api_key="dummy",
        model="Qwen/Qwen2.5-VL-3B-Instruct",  # Use 3B for faster testing
    )
    print("Backend configured.")

    # Step 2: Set up tool registry
    print("\n[2] Setting up visual tool registry...")
    tool_registry = VisualToolRegistry()
    print("Tool registry ready.")

    # Step 3: Ingest documents
    # For this example, we'll use a sample image or PDF
    # Replace with your actual document path
    print("\n[3] Ingesting documents...")
    docs_folder = Path("./sample_documents")

    if not docs_folder.exists():
        print(f"Creating sample documents folder: {docs_folder}")
        docs_folder.mkdir(exist_ok=True)
        print(f"Please add some PDF or image files to {docs_folder} and run again.")
        return

    ingester = DocumentIngester(output_dir="./processed_docs", dpi=300)
    documents = ingester.ingest_folder(docs_folder)

    if not documents:
        print("No documents found! Please add PDFs or images to ./sample_documents")
        return

    print(f"Ingested {len(documents)} documents:")
    for doc_name, pages in documents.items():
        print(f"  - {doc_name}: {len(pages)} page(s)")

    # Step 4: Run the agent on a sample page
    print("\n[4] Running visual agent on the first page...")

    # Get the first document's first page
    first_doc_name = list(documents.keys())[0]
    first_page = documents[first_doc_name][0]
    page_image = first_page["image"]

    # Example query
    user_query = "What is the main topic or title of this document?"

    print(f"\nQuery: {user_query}")
    print("Processing...")

    # Run the agent
    result = run_visual_agent(
        backend=backend,
        tool_registry=tool_registry,
        page_image=page_image,
        user_instruction=user_query,
        metadata=None,  # You can add bbox metadata if available
        max_steps=2,
    )

    # Display results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nSuccess: {result['success']}")
    print(f"\nImages used: {result['images_used']}")
    print(f"\nTool calls: {len(result['tool_calls'])}")

    if result['tool_calls']:
        for i, call in enumerate(result['tool_calls']):
            print(f"\n  Tool call {i+1}:")
            print(f"    Code: {call['code'][:100]}...")
            if call['error']:
                print(f"    Error: {call['error']}")

    print(f"\nFinal Answer:\n{result['answer']}")
    print("\n" + "=" * 60)


def test_simple_query():
    """
    Simple test that doesn't require documents.
    Creates a dummy table image and asks a question.
    """
    print("\n" + "=" * 60)
    print("Running simple test with dummy image")
    print("=" * 60)

    # Create a simple test image (you can replace this with a real document)
    from PIL import Image, ImageDraw, ImageFont

    # Create a blank white image
    img = Image.new('RGB', (800, 600), 'white')
    draw = ImageDraw.Draw(img)

    # Draw a simple table
    draw.rectangle([(50, 50), (750, 500)], outline='black', width=2)
    draw.line([(50, 100), (750, 100)], fill='black', width=2)
    draw.line([(400, 50), (400, 500)], fill='black', width=2)

    # Add text
    try:
        draw.text((100, 70), "Sample Table", fill='black')
        draw.text((100, 150), "Column 1", fill='black')
        draw.text((450, 150), "Column 2", fill='black')
    except:
        # If font fails, just skip text
        pass

    print("Created test image.")

    # Set up backend and tool registry
    backend = LocalQwenBackend(
        base_url="http://localhost:8000",
        api_key="dummy",
        model="Qwen/Qwen2.5-VL-7B-Instruct",
    )

    tool_registry = VisualToolRegistry()

    # Run agent
    user_query = "What do you see in this image?"

    print(f"\nQuery: {user_query}")
    print("Processing...")

    result = run_visual_agent(
        backend=backend,
        tool_registry=tool_registry,
        page_image=img,
        user_instruction=user_query,
        metadata=None,
        max_steps=2,
    )

    print(f"\nAnswer: {result['answer']}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        # Run simple test
        test_simple_query()
    else:
        # Run full pipeline
        main()
