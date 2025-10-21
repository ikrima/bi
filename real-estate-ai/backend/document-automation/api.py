"""
FastAPI endpoints for document automation system
"""
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from typing import List, Optional
import uuid
import os
from datetime import datetime

from .models import (
    Document, DocumentType, DocumentStatus,
    ClassificationResponse, ExtractionResponse,
    TaxDocumentRequest, DocumentWorkflow
)
from .classifier import classify_document
from .extractor import extract_entities
from .workflow import WorkflowManager

# Initialize FastAPI app
app = FastAPI(
    title="Document Automation API",
    description="Automated document processing for tax preparation",
    version="0.1.0"
)

# Global workflow manager (in production, use database)
workflow_manager = WorkflowManager()


@app.post("/api/documents/upload", response_model=Document)
async def upload_document(
    file: UploadFile = File(...),
    client_id: str = Form(...),
    workflow_id: Optional[str] = Form(None)
):
    """
    Upload and process a document

    Steps:
    1. Save file to storage
    2. Extract text via OCR
    3. Classify document type
    4. Extract structured data
    5. Validate and add to workflow
    """
    # Generate unique document ID
    doc_id = str(uuid.uuid4())

    # Save file (simplified - in production use proper storage)
    file_path = f"./data/documents/{client_id}/{doc_id}_{file.filename}"
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # Create document record
    document = Document(
        id=doc_id,
        client_id=client_id,
        filename=file.filename,
        file_path=file_path,
        file_size=len(content),
        mime_type=file.content_type or "application/octet-stream",
        status=DocumentStatus.UPLOADED
    )

    # TODO: Implement OCR extraction (requires pytesseract/pdf2image)
    # For now, use placeholder
    ocr_text = "Placeholder OCR text - implement actual OCR"
    document.ocr_text = ocr_text
    document.status = DocumentStatus.PROCESSING

    # Classify document
    try:
        classification = await classify_document(ocr_text)
        document.document_type = classification.document_type
        document.classification_confidence = classification.confidence
        document.status = DocumentStatus.CLASSIFIED
    except Exception as e:
        document.status = DocumentStatus.ERROR
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")

    # Extract entities
    try:
        extraction = await extract_entities(
            document.document_type,
            ocr_text
        )
        document.extracted_entities = extraction.extracted_data
        document.validation_errors = extraction.validation_errors
        document.status = DocumentStatus.EXTRACTED
        document.processed_at = datetime.utcnow()
    except Exception as e:
        document.status = DocumentStatus.ERROR
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")

    # Validate
    document.is_valid = len(document.validation_errors) == 0
    if document.is_valid:
        document.status = DocumentStatus.VERIFIED

    # Add to workflow if provided
    if workflow_id:
        try:
            workflow_manager.add_document_to_workflow(workflow_id, document)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    # Store document (in production, save to database)
    workflow_manager.documents[doc_id] = document

    return document


@app.post("/api/workflows", response_model=DocumentWorkflow)
async def create_workflow(
    client_id: str,
    tax_year: int,
    client_type: str = "individual"
):
    """
    Create a new document collection workflow

    Args:
        client_id: Client identifier
        tax_year: Tax year for documents
        client_type: Type of client (individual, business)

    Returns:
        Created workflow
    """
    required_docs = workflow_manager.get_standard_tax_documents(client_type)
    workflow = workflow_manager.create_workflow(client_id, tax_year, required_docs)
    return workflow


@app.get("/api/workflows/{workflow_id}")
async def get_workflow_status(workflow_id: str):
    """Get detailed status of a workflow"""
    try:
        status = workflow_manager.get_workflow_status(workflow_id)
        return status
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/workflows/{workflow_id}/reminder")
async def get_workflow_reminder(workflow_id: str):
    """Generate reminder message for missing documents"""
    try:
        message = workflow_manager.generate_reminder_message(workflow_id)
        return {"message": message}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/documents/{document_id}", response_model=Document)
async def get_document(document_id: str):
    """Get document by ID"""
    document = workflow_manager.documents.get(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@app.post("/api/documents/{document_id}/reclassify", response_model=ClassificationResponse)
async def reclassify_document(document_id: str):
    """Manually trigger document reclassification"""
    document = workflow_manager.documents.get(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    if not document.ocr_text:
        raise HTTPException(status_code=400, detail="No OCR text available")

    classification = await classify_document(document.ocr_text)

    # Update document
    document.document_type = classification.document_type
    document.classification_confidence = classification.confidence

    return classification


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "document-automation",
        "timestamp": datetime.utcnow().isoformat()
    }


# Example test endpoint
@app.get("/api/test/classify")
async def test_classification():
    """Test classification with sample W2 text"""
    sample_w2_text = """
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

    classification = await classify_document(sample_w2_text)
    return classification


@app.get("/api/test/extract")
async def test_extraction():
    """Test entity extraction with sample W2 text"""
    sample_w2_text = """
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

    extraction = await extract_entities(DocumentType.W2, sample_w2_text)
    return extraction


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
