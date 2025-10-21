"""
Data models for agent performance analysis
"""
from datetime import datetime, date
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class PropertyType(str, Enum):
    """Property types"""
    SINGLE_FAMILY = "Single Family"
    CONDO = "Condo"
    TOWNHOUSE = "Townhouse"
    MULTI_FAMILY = "Multi-Family"
    LAND = "Land"
    COMMERCIAL = "Commercial"


class ListingStatus(str, Enum):
    """Listing status"""
    ACTIVE = "Active"
    PENDING = "Pending"
    SOLD = "Sold"
    EXPIRED = "Expired"
    WITHDRAWN = "Withdrawn"


class Listing(BaseModel):
    """Real estate listing data"""
    id: str = Field(description="Unique listing ID")
    mls_number: Optional[str] = None
    address: str
    city: str
    state: str
    zip_code: str

    # Property details
    property_type: PropertyType
    bedrooms: Optional[int] = None
    bathrooms: Optional[float] = None
    square_feet: Optional[int] = None
    lot_size: Optional[float] = None
    year_built: Optional[int] = None

    # Pricing
    list_price: float
    sold_price: Optional[float] = None
    price_per_sqft: Optional[float] = None

    # Dates
    list_date: date
    sold_date: Optional[date] = None
    days_on_market: Optional[int] = None

    # Agent info
    listing_agent_id: str
    listing_agent_name: str
    listing_brokerage: Optional[str] = None

    # Status
    status: ListingStatus

    # Additional
    description: Optional[str] = None
    photos: List[str] = Field(default_factory=list)

    # Metadata
    scraped_at: datetime = Field(default_factory=datetime.utcnow)
    data_source: str = Field(default="public_records")


class AgentProfile(BaseModel):
    """Real estate agent profile"""
    id: str
    name: str
    license_number: Optional[str] = None
    brokerage: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    website: Optional[str] = None
    specialties: List[str] = Field(default_factory=list)
    years_experience: Optional[int] = None

    # Service area
    service_cities: List[str] = Field(default_factory=list)
    service_zip_codes: List[str] = Field(default_factory=list)

    # Social proof
    reviews_count: Optional[int] = None
    average_rating: Optional[float] = None


class AgentMetrics(BaseModel):
    """Performance metrics for an agent"""
    agent_id: str
    agent_name: str

    # Time period
    period_start: date
    period_end: date

    # Volume metrics
    total_listings: int = 0
    total_sales: int = 0
    total_volume: float = 0.0  # Total $ volume of sales

    # Performance metrics
    average_list_price: Optional[float] = None
    average_sold_price: Optional[float] = None
    average_days_on_market: Optional[float] = None
    average_price_per_sqft: Optional[float] = None

    # Efficiency metrics
    closing_rate: Optional[float] = None  # % of listings that sold
    list_to_sale_ratio: Optional[float] = None  # Sold price / list price

    # Market share
    market_share_listings: Optional[float] = None  # % of area listings
    market_share_volume: Optional[float] = None  # % of area sales volume

    # Ranking
    rank_by_volume: Optional[int] = None
    rank_by_transactions: Optional[int] = None

    # Calculated
    calculated_at: datetime = Field(default_factory=datetime.utcnow)


class MarketMetrics(BaseModel):
    """Market-wide metrics for comparison"""
    area: str  # City or ZIP code
    period_start: date
    period_end: date

    total_listings: int = 0
    total_sales: int = 0
    total_volume: float = 0.0

    median_list_price: Optional[float] = None
    median_sold_price: Optional[float] = None
    median_days_on_market: Optional[float] = None
    median_price_per_sqft: Optional[float] = None

    inventory_level: Optional[int] = None  # Active listings
    months_of_supply: Optional[float] = None

    calculated_at: datetime = Field(default_factory=datetime.utcnow)


class CompetitiveAnalysis(BaseModel):
    """Competitive analysis comparing agent to market"""
    agent_metrics: AgentMetrics
    market_metrics: MarketMetrics

    # Comparative metrics (agent vs market)
    volume_vs_market: float  # Agent volume / market volume
    dom_vs_market: float  # Agent DOM / market DOM
    price_vs_market: float  # Agent avg price / market median

    # Percentile rankings
    volume_percentile: Optional[int] = None
    closing_rate_percentile: Optional[int] = None
    dom_percentile: Optional[int] = None

    # Insights
    strengths: List[str] = Field(default_factory=list)
    opportunities: List[str] = Field(default_factory=list)

    # Generated narrative
    summary: Optional[str] = None


class AgentComparison(BaseModel):
    """Head-to-head comparison of multiple agents"""
    agents: List[AgentMetrics]
    market_metrics: MarketMetrics
    comparison_date: datetime = Field(default_factory=datetime.utcnow)

    # Rankings
    top_by_volume: List[str] = Field(default_factory=list)  # Agent IDs
    top_by_transactions: List[str] = Field(default_factory=list)
    top_by_closing_rate: List[str] = Field(default_factory=list)
    fastest_sales: List[str] = Field(default_factory=list)  # Lowest DOM
