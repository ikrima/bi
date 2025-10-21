"""
Demo: Document Automation System

This example demonstrates:
1. Document classification
2. Entity extraction from W2 form
3. Workflow management
"""
import asyncio
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.document_automation.classifier import classify_document
from backend.document_automation.extractor import extract_entities
from backend.document_automation.models import DocumentType


async def demo_classification():
    """Demo: Classify a W2 document"""
    print("=" * 60)
    print("DEMO 1: Document Classification")
    print("=" * 60)

    # Sample W2 text (what OCR would extract)
    sample_w2 = """
    Form W-2 Wage and Tax Statement 2024

    a. Employee's social security number: 123-45-6789
    b. Employer identification number (EIN): 12-3456789

    c. Employer's name, address, and ZIP code:
    Acme Corporation
    123 Business St
    San Francisco, CA 94102

    e. Employee's name:
    John Doe
    456 Home Ave
    San Francisco, CA 94103

    1. Wages, tips, other compensation: $95,000.00
    2. Federal income tax withheld: $15,200.00
    3. Social security wages: $95,000.00
    4. Social security tax withheld: $5,890.00
    5. Medicare wages and tips: $95,000.00
    6. Medicare tax withheld: $1,377.50
    """

    print("\n📄 Sample Document Text:")
    print(sample_w2[:200] + "...")

    print("\n🤖 Classifying document with Claude...")
    result = await classify_document(sample_w2)

    print("\n✅ Classification Result:")
    print(f"  Document Type: {result.document_type.value}")
    print(f"  Confidence: {result.confidence:.2%}")
    print(f"  Reasoning: {result.reasoning}")

    return result.document_type


async def demo_extraction(document_type):
    """Demo: Extract structured data from W2"""
    print("\n" + "=" * 60)
    print("DEMO 2: Entity Extraction")
    print("=" * 60)

    sample_w2 = """
    Form W-2 Wage and Tax Statement 2024

    Employer: Acme Corporation
    EIN: 12-3456789

    Employee: John Doe
    SSN: 123-45-6789

    Box 1 - Wages, tips, other compensation: $95,000.00
    Box 2 - Federal income tax withheld: $15,200.00
    Box 3 - Social security wages: $95,000.00
    Box 5 - Medicare wages and tips: $95,000.00
    """

    print("\n🤖 Extracting structured data with Claude...")
    from backend.document_automation.extractor import extract_entities

    result = await extract_entities(document_type, sample_w2)

    print("\n✅ Extracted Data:")
    for key, value in result.extracted_data.items():
        print(f"  {key}: {value}")

    if result.validation_errors:
        print("\n⚠️  Validation Errors:")
        for error in result.validation_errors:
            print(f"  - {error}")
    else:
        print("\n✅ No validation errors - document is complete!")


async def demo_workflow():
    """Demo: Document collection workflow"""
    print("\n" + "=" * 60)
    print("DEMO 3: Document Workflow Management")
    print("=" * 60)

    from backend.document_automation.workflow import WorkflowManager
    from backend.document_automation.models import Document, DocumentStatus

    manager = WorkflowManager()

    # Create workflow for client
    print("\n📋 Creating workflow for client 'John Doe' (2024 tax year)...")
    workflow = manager.create_workflow(
        client_id="client_001",
        tax_year=2024,
        requested_documents=[
            DocumentType.W2,
            DocumentType.FORM_1099_MISC,
            DocumentType.BANK_STATEMENT,
            DocumentType.PREVIOUS_TAX_RETURN,
        ]
    )

    print(f"\n✅ Workflow created: {workflow.workflow_id}")
    print(f"  Requested documents: {len(workflow.requested_documents)}")
    print(f"  Missing documents: {len(workflow.missing_documents)}")
    print(f"  Completion: {workflow.completion_percentage:.0f}%")

    # Simulate receiving a W2
    print("\n📄 Client uploaded W2 document...")
    doc = Document(
        id="doc_001",
        client_id="client_001",
        filename="w2_2024.pdf",
        file_path="/data/documents/client_001/w2_2024.pdf",
        file_size=125000,
        mime_type="application/pdf",
        document_type=DocumentType.W2,
        status=DocumentStatus.VERIFIED,
        is_valid=True
    )

    manager.documents[doc.id] = doc
    updated_workflow = manager.add_document_to_workflow(workflow.workflow_id, doc)

    print(f"\n✅ Document added to workflow")
    print(f"  Received documents: {len(updated_workflow.received_documents)}")
    print(f"  Missing documents: {len(updated_workflow.missing_documents)}")
    print(f"  Completion: {updated_workflow.completion_percentage:.0f}%")

    # Generate reminder for missing documents
    print("\n📧 Generating reminder message...")
    reminder = manager.generate_reminder_message(workflow.workflow_id)
    print("\n" + reminder)


async def main():
    """Run all demos"""
    print("\n🏠 Real Estate AI Framework")
    print("📚 Document Automation Demo")
    print("=" * 60)

    # Check if API keys are set
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        print("\n⚠️  WARNING: No API keys found!")
        print("Please set OPENAI_API_KEY or ANTHROPIC_API_KEY in your .env file")
        print("\nFor demo purposes, we'll show the structure without live API calls.")
        return

    try:
        # Demo 1: Classification
        doc_type = await demo_classification()

        # Demo 2: Extraction
        await demo_extraction(doc_type)

        # Demo 3: Workflow
        await demo_workflow()

        print("\n" + "=" * 60)
        print("✅ All demos completed successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error running demo: {e}")
        print("\nMake sure to:")
        print("1. Set API keys in .env file")
        print("2. Run from project root directory")
        print("3. Install dependencies: pip install -r backend/requirements.txt")


if __name__ == "__main__":
    asyncio.run(main())
