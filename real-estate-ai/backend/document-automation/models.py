"""
Data models for document automation system
"""
from datetime import datetime
from enum import Enum
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    """Supported document types for CPA tax workflow"""
    W2 = "W2"
    W9 = "W9"
    FORM_1099_MISC = "1099-MISC"
    FORM_1099_INT = "1099-INT"
    FORM_1099_DIV = "1099-DIV"
    FORM_1099_B = "1099-B"
    FORM_1099_R = "1099-R"
    FORM_1099_NEC = "1099-NEC"
    BANK_STATEMENT = "Bank Statement"
    MORTGAGE_STATEMENT = "Mortgage Statement"
    PROPERTY_TAX_STATEMENT = "Property Tax Statement"
    INVESTMENT_STATEMENT = "Investment Statement"
    PREVIOUS_TAX_RETURN = "Previous Tax Return"
    BUSINESS_EXPENSE_RECEIPT = "Business Expense Receipt"
    CHARITABLE_DONATION = "Charitable Donation Receipt"
    MEDICAL_EXPENSE = "Medical Expense Receipt"
    STUDENT_LOAN_STATEMENT = "Student Loan Statement"
    TUITION_STATEMENT = "Tuition Statement (1098-T)"
    UNKNOWN = "Unknown"


class DocumentStatus(str, Enum):
    """Document processing status"""
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    CLASSIFIED = "classified"
    EXTRACTED = "extracted"
    VERIFIED = "verified"
    REJECTED = "rejected"
    ERROR = "error"


class Document(BaseModel):
    """Document metadata and processing info"""
    id: str = Field(description="Unique document ID")
    client_id: str = Field(description="Client who uploaded document")
    filename: str = Field(description="Original filename")
    file_path: str = Field(description="Storage path")
    file_size: int = Field(description="File size in bytes")
    mime_type: str = Field(description="MIME type")

    # Classification
    document_type: DocumentType = DocumentType.UNKNOWN
    classification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    # Processing
    status: DocumentStatus = DocumentStatus.UPLOADED
    ocr_text: Optional[str] = None
    extracted_entities: Dict[str, Any] = Field(default_factory=dict)

    # Metadata
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)
    processed_at: Optional[datetime] = None

    # Validation
    is_valid: bool = False
    validation_errors: List[str] = Field(default_factory=list)


class TaxDocumentRequest(BaseModel):
    """Request for specific tax documents from client"""
    client_id: str
    tax_year: int
    documents_needed: List[DocumentType]
    deadline: Optional[datetime] = None
    notes: Optional[str] = None


class W2Data(BaseModel):
    """Extracted data from W2 form"""
    employer_name: Optional[str] = None
    employer_ein: Optional[str] = None
    employee_name: Optional[str] = None
    employee_ssn: Optional[str] = None
    wages: Optional[float] = None
    federal_tax_withheld: Optional[float] = None
    social_security_wages: Optional[float] = None
    medicare_wages: Optional[float] = None
    state_wages: Optional[float] = None
    state_tax_withheld: Optional[float] = None


class Form1099Data(BaseModel):
    """Extracted data from 1099 forms"""
    payer_name: Optional[str] = None
    payer_tin: Optional[str] = None
    recipient_name: Optional[str] = None
    recipient_tin: Optional[str] = None
    income_amount: Optional[float] = None
    federal_tax_withheld: Optional[float] = None
    form_type: Optional[str] = None  # MISC, INT, DIV, etc.


class BankStatementData(BaseModel):
    """Extracted data from bank statement"""
    bank_name: Optional[str] = None
    account_number: Optional[str] = None
    account_holder: Optional[str] = None
    statement_period_start: Optional[str] = None
    statement_period_end: Optional[str] = None
    beginning_balance: Optional[float] = None
    ending_balance: Optional[float] = None
    total_deposits: Optional[float] = None
    total_withdrawals: Optional[float] = None


class DocumentWorkflow(BaseModel):
    """Complete document collection workflow for a client"""
    workflow_id: str
    client_id: str
    tax_year: int
    requested_documents: List[DocumentType]
    received_documents: List[str] = Field(default_factory=list)  # Document IDs
    missing_documents: List[DocumentType] = Field(default_factory=list)
    completion_percentage: float = 0.0
    status: str = "in_progress"  # in_progress, completed, overdue
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None


class ClassificationRequest(BaseModel):
    """Request to classify a document"""
    document_id: str
    ocr_text: str


class ClassificationResponse(BaseModel):
    """Response from document classification"""
    document_type: DocumentType
    confidence: float
    reasoning: Optional[str] = None


class ExtractionRequest(BaseModel):
    """Request to extract entities from document"""
    document_id: str
    document_type: DocumentType
    ocr_text: str


class ExtractionResponse(BaseModel):
    """Response from entity extraction"""
    extracted_data: Dict[str, Any]
    confidence_scores: Dict[str, float] = Field(default_factory=dict)
    validation_errors: List[str] = Field(default_factory=list)
