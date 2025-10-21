"""
Document workflow management for tax document collection
"""
from typing import List, Dict, Any
from datetime import datetime
import uuid
from .models import (
    DocumentType, DocumentWorkflow, Document,
    DocumentStatus, TaxDocumentRequest
)


class WorkflowManager:
    """Manage document collection workflows for clients"""

    def __init__(self):
        # In production, this would be a database
        self.workflows: Dict[str, DocumentWorkflow] = {}
        self.documents: Dict[str, Document] = {}

    def create_workflow(
        self,
        client_id: str,
        tax_year: int,
        requested_documents: List[DocumentType]
    ) -> DocumentWorkflow:
        """
        Create a new document collection workflow

        Args:
            client_id: Client identifier
            tax_year: Tax year for documents
            requested_documents: List of document types needed

        Returns:
            New workflow instance
        """
        workflow = DocumentWorkflow(
            workflow_id=str(uuid.uuid4()),
            client_id=client_id,
            tax_year=tax_year,
            requested_documents=requested_documents,
            missing_documents=requested_documents.copy(),
            completion_percentage=0.0
        )

        self.workflows[workflow.workflow_id] = workflow
        return workflow

    def add_document_to_workflow(
        self,
        workflow_id: str,
        document: Document
    ) -> DocumentWorkflow:
        """
        Add a processed document to workflow

        Args:
            workflow_id: Workflow identifier
            document: Processed document

        Returns:
            Updated workflow
        """
        workflow = self.workflows.get(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow {workflow_id} not found")

        # Add document to received list
        if document.id not in workflow.received_documents:
            workflow.received_documents.append(document.id)

        # Remove from missing if it matches a requested type
        if document.document_type in workflow.missing_documents:
            workflow.missing_documents.remove(document.document_type)

        # Update completion percentage
        workflow.completion_percentage = self._calculate_completion(workflow)

        # Check if workflow is complete
        if workflow.completion_percentage >= 100.0:
            workflow.status = "completed"
            workflow.completed_at = datetime.utcnow()

        return workflow

    def get_workflow_status(self, workflow_id: str) -> Dict[str, Any]:
        """
        Get detailed status of a workflow

        Args:
            workflow_id: Workflow identifier

        Returns:
            Status dictionary with completion details
        """
        workflow = self.workflows.get(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow {workflow_id} not found")

        # Get document details
        received_docs = [
            self.documents.get(doc_id)
            for doc_id in workflow.received_documents
        ]

        return {
            "workflow_id": workflow.workflow_id,
            "client_id": workflow.client_id,
            "tax_year": workflow.tax_year,
            "status": workflow.status,
            "completion_percentage": workflow.completion_percentage,
            "requested_documents": [dt.value for dt in workflow.requested_documents],
            "missing_documents": [dt.value for dt in workflow.missing_documents],
            "received_documents": [
                {
                    "id": doc.id,
                    "type": doc.document_type.value,
                    "filename": doc.filename,
                    "status": doc.status.value,
                    "uploaded_at": doc.uploaded_at.isoformat()
                }
                for doc in received_docs if doc
            ],
            "created_at": workflow.created_at.isoformat(),
            "completed_at": workflow.completed_at.isoformat() if workflow.completed_at else None
        }

    def _calculate_completion(self, workflow: DocumentWorkflow) -> float:
        """Calculate workflow completion percentage"""
        if not workflow.requested_documents:
            return 100.0

        received_count = len(workflow.received_documents)
        requested_count = len(workflow.requested_documents)

        return (received_count / requested_count) * 100.0

    def get_standard_tax_documents(self, client_type: str = "individual") -> List[DocumentType]:
        """
        Get standard list of required tax documents

        Args:
            client_type: Type of client (individual, business, etc.)

        Returns:
            List of required document types
        """
        if client_type == "individual":
            return [
                DocumentType.W2,
                DocumentType.FORM_1099_MISC,
                DocumentType.BANK_STATEMENT,
                DocumentType.PREVIOUS_TAX_RETURN,
                DocumentType.MORTGAGE_STATEMENT,
                DocumentType.PROPERTY_TAX_STATEMENT,
            ]
        elif client_type == "business":
            return [
                DocumentType.FORM_1099_NEC,
                DocumentType.BANK_STATEMENT,
                DocumentType.BUSINESS_EXPENSE_RECEIPT,
                DocumentType.PREVIOUS_TAX_RETURN,
            ]
        else:
            return []

    def generate_reminder_message(self, workflow_id: str) -> str:
        """
        Generate reminder message for missing documents

        Args:
            workflow_id: Workflow identifier

        Returns:
            Formatted reminder message
        """
        workflow = self.workflows.get(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow {workflow_id} not found")

        if not workflow.missing_documents:
            return "All documents have been received. Thank you!"

        missing_list = "\n".join([
            f"  - {doc.value}"
            for doc in workflow.missing_documents
        ])

        return f"""Hi there,

We're still waiting for the following documents for your {workflow.tax_year} tax return:

{missing_list}

Please upload these documents at your earliest convenience.

Current completion: {workflow.completion_percentage:.0f}%

Thank you!
"""


# Example usage functions
def create_standard_workflow(
    client_id: str,
    tax_year: int,
    client_type: str = "individual"
) -> DocumentWorkflow:
    """Create a workflow with standard document requirements"""
    manager = WorkflowManager()
    required_docs = manager.get_standard_tax_documents(client_type)
    return manager.create_workflow(client_id, tax_year, required_docs)


def check_workflow_completeness(workflow_id: str) -> Dict[str, Any]:
    """Check completeness of a workflow"""
    manager = WorkflowManager()
    return manager.get_workflow_status(workflow_id)
