"""
Data models for natural language property search
"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class Property(BaseModel):
    """Property listing for search"""
    id: str
    address: str
    city: str
    state: str
    zip_code: str

    # Basic info
    bedrooms: int
    bathrooms: float
    square_feet: int
    lot_size: Optional[float] = None
    year_built: Optional[int] = None
    property_type: str

    # Pricing
    price: float
    price_per_sqft: float

    # Features
    features: List[str] = Field(default_factory=list)
    description: str

    # Location details
    neighborhood: Optional[str] = None
    school_district: Optional[str] = None
    nearby_schools: List[Dict[str, Any]] = Field(default_factory=list)

    # Media
    photos: List[str] = Field(default_factory=list)
    virtual_tour_url: Optional[str] = None

    # Embedding for semantic search
    embedding: Optional[List[float]] = None

    # Metadata
    listed_date: datetime
    status: str = "Active"


class SearchQuery(BaseModel):
    """Natural language search query"""
    query: str = Field(description="Natural language search query")
    max_results: int = Field(default=20, ge=1, le=100)
    filters: Optional[Dict[str, Any]] = None

    # Optional structured filters
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    min_bedrooms: Optional[int] = None
    min_bathrooms: Optional[float] = None
    cities: Optional[List[str]] = None
    zip_codes: Optional[List[str]] = None


class SearchResult(BaseModel):
    """Search result with relevance scoring"""
    property: Property
    relevance_score: float = Field(ge=0.0, le=1.0)
    match_explanation: str
    highlighted_features: List[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    """Response from search query"""
    query: str
    results: List[SearchResult]
    total_results: int
    search_time_ms: float
    search_metadata: Dict[str, Any] = Field(default_factory=dict)


class SavedSearch(BaseModel):
    """Saved search for a user"""
    id: str
    user_id: str
    name: str
    query: SearchQuery
    created_at: datetime = Field(default_factory=datetime.utcnow)
    alert_enabled: bool = False
    alert_frequency: str = "daily"  # daily, weekly, immediate


class PropertyRecommendation(BaseModel):
    """AI-generated property recommendation"""
    property: Property
    recommendation_score: float
    reasons: List[str]
    potential_concerns: List[str] = Field(default_factory=list)
    similar_properties: List[str] = Field(default_factory=list)  # Property IDs
