"""
Entity extraction from classified documents using LLMs
"""
from typing import Dict, Any, List, Tuple
from .models import (
    DocumentType, W2Data, Form1099Data, BankStatementData,
    ExtractionResponse
)
import sys
import os
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.llm_client import llm_client


class EntityExtractor:
    """Extract structured data from documents using LLMs"""

    def __init__(self):
        self.llm = llm_client

    async def extract(
        self,
        document_type: DocumentType,
        ocr_text: str
    ) -> Tuple[Dict[str, Any], List[str]]:
        """
        Extract entities from document based on its type

        Args:
            document_type: Type of document
            ocr_text: OCR text from document

        Returns:
            Tuple of (extracted_data, validation_errors)
        """
        # Get extraction prompt for document type
        prompt = self._build_extraction_prompt(document_type, ocr_text)

        # Call LLM for extraction
        response = await self.llm.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert at extracting structured data from tax and financial documents. Extract information accurately and validate it."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            provider="anthropic",  # Use Claude for careful extraction
            temperature=0.0,  # Zero temperature for precise extraction
            max_tokens=1500
        )

        # Parse response into structured data
        extracted_data, errors = self._parse_extraction_response(
            document_type,
            response
        )

        return extracted_data, errors

    def _build_extraction_prompt(
        self,
        document_type: DocumentType,
        ocr_text: str
    ) -> str:
        """Build extraction prompt based on document type"""

        # Truncate text if too long
        text_sample = ocr_text[:3000] if len(ocr_text) > 3000 else ocr_text

        if document_type == DocumentType.W2:
            return self._build_w2_prompt(text_sample)
        elif "1099" in document_type.value:
            return self._build_1099_prompt(text_sample)
        elif document_type == DocumentType.BANK_STATEMENT:
            return self._build_bank_statement_prompt(text_sample)
        else:
            return self._build_generic_prompt(document_type, text_sample)

    def _build_w2_prompt(self, ocr_text: str) -> str:
        """Build prompt for W2 extraction"""
        return f"""Extract all relevant information from this W2 form.

Document Text:
{ocr_text}

Extract the following fields (use null if not found):
- employer_name: Name of employer
- employer_ein: Employer identification number (format: XX-XXXXXXX)
- employee_name: Name of employee
- employee_ssn: Employee social security number (format: XXX-XX-XXXX)
- wages: Box 1 - Wages, tips, other compensation
- federal_tax_withheld: Box 2 - Federal income tax withheld
- social_security_wages: Box 3 - Social security wages
- medicare_wages: Box 5 - Medicare wages and tips
- state_wages: Box 16 - State wages, tips, etc.
- state_tax_withheld: Box 17 - State income tax

Respond with valid JSON only:
{{
  "employer_name": "string or null",
  "employer_ein": "string or null",
  "employee_name": "string or null",
  "employee_ssn": "string or null",
  "wages": number or null,
  "federal_tax_withheld": number or null,
  "social_security_wages": number or null,
  "medicare_wages": number or null,
  "state_wages": number or null,
  "state_tax_withheld": number or null,
  "validation_errors": ["list any issues found"]
}}
"""

    def _build_1099_prompt(self, ocr_text: str) -> str:
        """Build prompt for 1099 extraction"""
        return f"""Extract all relevant information from this 1099 form.

Document Text:
{ocr_text}

Extract the following fields (use null if not found):
- payer_name: Name of payer
- payer_tin: Payer's taxpayer identification number
- recipient_name: Name of recipient
- recipient_tin: Recipient's taxpayer identification number
- income_amount: Primary income amount reported
- federal_tax_withheld: Federal income tax withheld
- form_type: Specific 1099 form type (MISC, INT, DIV, B, R, NEC)

Respond with valid JSON only:
{{
  "payer_name": "string or null",
  "payer_tin": "string or null",
  "recipient_name": "string or null",
  "recipient_tin": "string or null",
  "income_amount": number or null,
  "federal_tax_withheld": number or null,
  "form_type": "string or null",
  "validation_errors": ["list any issues found"]
}}
"""

    def _build_bank_statement_prompt(self, ocr_text: str) -> str:
        """Build prompt for bank statement extraction"""
        return f"""Extract all relevant information from this bank statement.

Document Text:
{ocr_text}

Extract the following fields (use null if not found):
- bank_name: Name of bank
- account_number: Account number (last 4 digits only for privacy)
- account_holder: Name of account holder
- statement_period_start: Start date of statement period
- statement_period_end: End date of statement period
- beginning_balance: Balance at start of period
- ending_balance: Balance at end of period
- total_deposits: Total deposits during period
- total_withdrawals: Total withdrawals during period

Respond with valid JSON only:
{{
  "bank_name": "string or null",
  "account_number": "string or null",
  "account_holder": "string or null",
  "statement_period_start": "YYYY-MM-DD or null",
  "statement_period_end": "YYYY-MM-DD or null",
  "beginning_balance": number or null,
  "ending_balance": number or null,
  "total_deposits": number or null,
  "total_withdrawals": number or null,
  "validation_errors": ["list any issues found"]
}}
"""

    def _build_generic_prompt(
        self,
        document_type: DocumentType,
        ocr_text: str
    ) -> str:
        """Build generic extraction prompt"""
        return f"""Extract key information from this {document_type.value} document.

Document Text:
{ocr_text}

Extract any relevant information such as:
- Names
- Dates
- Amounts
- Account/reference numbers
- Addresses

Respond with valid JSON containing the extracted fields and any validation errors:
{{
  "field_name": "value or null",
  "validation_errors": ["list any issues found"]
}}
"""

    def _parse_extraction_response(
        self,
        document_type: DocumentType,
        response: str
    ) -> Tuple[Dict[str, Any], List[str]]:
        """Parse LLM response into structured data"""
        try:
            # Extract JSON from response (handle markdown code blocks)
            json_str = response.strip()
            if json_str.startswith("```json"):
                json_str = json_str.split("```json")[1].split("```")[0].strip()
            elif json_str.startswith("```"):
                json_str = json_str.split("```")[1].split("```")[0].strip()

            data = json.loads(json_str)

            # Extract validation errors if present
            validation_errors = data.pop("validation_errors", [])

            return data, validation_errors

        except json.JSONDecodeError as e:
            return {}, [f"Failed to parse extraction response: {str(e)}"]


async def extract_entities(
    document_type: DocumentType,
    ocr_text: str
) -> ExtractionResponse:
    """Extract entities from a document"""
    extractor = EntityExtractor()
    extracted_data, errors = await extractor.extract(document_type, ocr_text)

    return ExtractionResponse(
        extracted_data=extracted_data,
        validation_errors=errors
    )
