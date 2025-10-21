"""
Document classification using LLMs
"""
from typing import Tuple
from .models import DocumentType, ClassificationRequest, ClassificationResponse
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.llm_client import llm_client


class DocumentClassifier:
    """Classify documents using LLM-based analysis"""

    def __init__(self):
        self.llm = llm_client

    async def classify(self, ocr_text: str) -> Tuple[DocumentType, float, str]:
        """
        Classify document based on OCR text

        Args:
            ocr_text: Text extracted from document via OCR

        Returns:
            Tuple of (document_type, confidence, reasoning)
        """
        # Build classification prompt
        prompt = self._build_classification_prompt(ocr_text)

        # Call LLM for classification
        response = await self.llm.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert tax document classifier. Analyze documents and classify them accurately."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            provider="anthropic",  # Use Claude for document analysis
            temperature=0.1,  # Low temperature for consistent classification
            max_tokens=500
        )

        # Parse response
        doc_type, confidence, reasoning = self._parse_classification_response(response)

        return doc_type, confidence, reasoning

    def _build_classification_prompt(self, ocr_text: str) -> str:
        """Build prompt for document classification"""
        # Truncate very long text
        text_sample = ocr_text[:2000] if len(ocr_text) > 2000 else ocr_text

        return f"""Classify the following document based on its text content.

Document Text:
{text_sample}

Available document types:
- W2: Employee wage and tax statement
- W9: Request for taxpayer identification
- 1099-MISC: Miscellaneous income
- 1099-INT: Interest income
- 1099-DIV: Dividend income
- 1099-B: Proceeds from broker transactions
- 1099-R: Distributions from pensions, annuities, retirement
- 1099-NEC: Nonemployee compensation
- Bank Statement: Monthly bank account statement
- Mortgage Statement: Mortgage interest statement
- Property Tax Statement: Property tax bill or receipt
- Investment Statement: Brokerage or investment account statement
- Previous Tax Return: Prior year's tax return (Form 1040)
- Business Expense Receipt: Receipt for business expenses
- Charitable Donation Receipt: Receipt for charitable contributions
- Medical Expense Receipt: Receipt for medical/dental expenses
- Student Loan Statement: Student loan interest statement
- Tuition Statement (1098-T): Tuition payment statement
- Unknown: Cannot determine document type

Instructions:
1. Analyze the document text carefully
2. Look for specific form numbers, headers, and key phrases
3. Determine the most likely document type
4. Provide confidence score (0.0 to 1.0)
5. Explain your reasoning briefly

Respond in this exact format:
DOCUMENT_TYPE: [type from list above]
CONFIDENCE: [0.0 to 1.0]
REASONING: [brief explanation]

Example response:
DOCUMENT_TYPE: W2
CONFIDENCE: 0.95
REASONING: Document contains "Form W-2 Wage and Tax Statement", employer EIN, employee SSN, and wage information typical of W2 forms.
"""

    def _parse_classification_response(self, response: str) -> Tuple[DocumentType, float, str]:
        """Parse LLM response into structured classification"""
        lines = response.strip().split('\n')

        doc_type_str = "Unknown"
        confidence = 0.0
        reasoning = ""

        for line in lines:
            if line.startswith("DOCUMENT_TYPE:"):
                doc_type_str = line.replace("DOCUMENT_TYPE:", "").strip()
            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line.replace("CONFIDENCE:", "").strip())
                except ValueError:
                    confidence = 0.5
            elif line.startswith("REASONING:"):
                reasoning = line.replace("REASONING:", "").strip()

        # Map string to enum
        doc_type = self._map_to_document_type(doc_type_str)

        return doc_type, confidence, reasoning

    def _map_to_document_type(self, type_string: str) -> DocumentType:
        """Map classification string to DocumentType enum"""
        type_mapping = {
            "W2": DocumentType.W2,
            "W9": DocumentType.W9,
            "1099-MISC": DocumentType.FORM_1099_MISC,
            "1099-INT": DocumentType.FORM_1099_INT,
            "1099-DIV": DocumentType.FORM_1099_DIV,
            "1099-B": DocumentType.FORM_1099_B,
            "1099-R": DocumentType.FORM_1099_R,
            "1099-NEC": DocumentType.FORM_1099_NEC,
            "Bank Statement": DocumentType.BANK_STATEMENT,
            "Mortgage Statement": DocumentType.MORTGAGE_STATEMENT,
            "Property Tax Statement": DocumentType.PROPERTY_TAX_STATEMENT,
            "Investment Statement": DocumentType.INVESTMENT_STATEMENT,
            "Previous Tax Return": DocumentType.PREVIOUS_TAX_RETURN,
            "Business Expense Receipt": DocumentType.BUSINESS_EXPENSE_RECEIPT,
            "Charitable Donation Receipt": DocumentType.CHARITABLE_DONATION,
            "Medical Expense Receipt": DocumentType.MEDICAL_EXPENSE,
            "Student Loan Statement": DocumentType.STUDENT_LOAN_STATEMENT,
            "Tuition Statement (1098-T)": DocumentType.TUITION_STATEMENT,
        }

        return type_mapping.get(type_string, DocumentType.UNKNOWN)


# Example usage
async def classify_document(ocr_text: str) -> ClassificationResponse:
    """Classify a document from OCR text"""
    classifier = DocumentClassifier()
    doc_type, confidence, reasoning = await classifier.classify(ocr_text)

    return ClassificationResponse(
        document_type=doc_type,
        confidence=confidence,
        reasoning=reasoning
    )
