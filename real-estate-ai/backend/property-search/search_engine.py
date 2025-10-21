"""
Semantic property search using embeddings and LLMs
"""
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from datetime import datetime
import asyncio

from .models import (
    Property, SearchQuery, SearchResult, SearchResponse
)
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.llm_client import llm_client


class PropertySearchEngine:
    """Semantic search engine for properties using embeddings"""

    def __init__(self):
        self.llm = llm_client
        # In production, this would be a vector database (pgvector, Pinecone, etc.)
        self.properties: Dict[str, Property] = {}

    async def index_property(self, property: Property) -> None:
        """
        Index a property for search by generating embedding

        Args:
            property: Property to index
        """
        # Create searchable text from property
        searchable_text = self._create_searchable_text(property)

        # Generate embedding
        embedding = await self.llm.generate_embedding(searchable_text)
        property.embedding = embedding

        # Store property
        self.properties[property.id] = property

    async def index_properties_batch(self, properties: List[Property]) -> None:
        """Index multiple properties in batch"""
        # Create searchable texts
        searchable_texts = [
            self._create_searchable_text(prop) for prop in properties
        ]

        # Generate embeddings in batch (more efficient)
        embeddings = await self.llm.generate_embeddings_batch(searchable_texts)

        # Assign embeddings and store
        for prop, embedding in zip(properties, embeddings):
            prop.embedding = embedding
            self.properties[prop.id] = prop

    async def search(self, query: SearchQuery) -> SearchResponse:
        """
        Search properties using natural language query

        Args:
            query: Search query with NL text and filters

        Returns:
            Ranked search results
        """
        start_time = datetime.utcnow()

        # Generate embedding for query
        query_embedding = await self.llm.generate_embedding(query.query)

        # Filter properties based on structured filters
        candidate_properties = self._apply_filters(query)

        # Calculate similarity scores
        scored_results = []
        for prop in candidate_properties:
            if prop.embedding:
                similarity = self._cosine_similarity(
                    query_embedding, prop.embedding
                )
                scored_results.append((prop, similarity))

        # Sort by similarity
        scored_results.sort(key=lambda x: x[1], reverse=True)

        # Take top results
        top_results = scored_results[:query.max_results]

        # Generate explanations for top results
        search_results = []
        for prop, score in top_results:
            explanation = await self._generate_match_explanation(
                query.query, prop, score
            )
            highlighted_features = self._extract_highlighted_features(
                query.query, prop
            )

            search_results.append(SearchResult(
                property=prop,
                relevance_score=score,
                match_explanation=explanation,
                highlighted_features=highlighted_features
            ))

        # Calculate search time
        end_time = datetime.utcnow()
        search_time = (end_time - start_time).total_seconds() * 1000

        return SearchResponse(
            query=query.query,
            results=search_results,
            total_results=len(candidate_properties),
            search_time_ms=search_time
        )

    def _create_searchable_text(self, property: Property) -> str:
        """Create searchable text representation of property"""
        parts = [
            f"{property.bedrooms} bedroom, {property.bathrooms} bathroom {property.property_type}",
            f"in {property.city}, {property.state}",
            f"{property.square_feet} square feet",
            f"Listed at ${property.price:,.0f}",
        ]

        if property.neighborhood:
            parts.append(f"Located in {property.neighborhood}")

        if property.year_built:
            parts.append(f"Built in {property.year_built}")

        if property.features:
            parts.append(f"Features: {', '.join(property.features)}")

        if property.school_district:
            parts.append(f"School district: {property.school_district}")

        if property.description:
            parts.append(property.description)

        return " ".join(parts)

    def _apply_filters(self, query: SearchQuery) -> List[Property]:
        """Apply structured filters to property list"""
        candidates = list(self.properties.values())

        # Price filters
        if query.min_price:
            candidates = [p for p in candidates if p.price >= query.min_price]
        if query.max_price:
            candidates = [p for p in candidates if p.price <= query.max_price]

        # Bedroom filter
        if query.min_bedrooms:
            candidates = [p for p in candidates if p.bedrooms >= query.min_bedrooms]

        # Bathroom filter
        if query.min_bathrooms:
            candidates = [p for p in candidates if p.bathrooms >= query.min_bathrooms]

        # Location filters
        if query.cities:
            candidates = [p for p in candidates if p.city in query.cities]
        if query.zip_codes:
            candidates = [p for p in candidates if p.zip_code in query.zip_codes]

        # Custom filters
        if query.filters:
            for key, value in query.filters.items():
                candidates = [
                    p for p in candidates
                    if self._matches_custom_filter(p, key, value)
                ]

        return candidates

    def _matches_custom_filter(
        self,
        property: Property,
        filter_key: str,
        filter_value: Any
    ) -> bool:
        """Check if property matches a custom filter"""
        if filter_key == "has_garage":
            return any("garage" in f.lower() for f in property.features)
        elif filter_key == "has_pool":
            return any("pool" in f.lower() for f in property.features)
        elif filter_key == "new_construction":
            current_year = datetime.now().year
            return property.year_built and property.year_built >= current_year - 2
        # Add more custom filters as needed
        return True

    def _cosine_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """Calculate cosine similarity between two embeddings"""
        arr1 = np.array(embedding1)
        arr2 = np.array(embedding2)

        dot_product = np.dot(arr1, arr2)
        norm1 = np.linalg.norm(arr1)
        norm2 = np.linalg.norm(arr2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))

    async def _generate_match_explanation(
        self,
        query: str,
        property: Property,
        score: float
    ) -> str:
        """Generate natural language explanation for match"""
        prompt = f"""Explain why this property matches the search query.

Search Query: {query}

Property Details:
- {property.bedrooms} bed, {property.bathrooms} bath {property.property_type}
- {property.square_feet} sqft in {property.city}
- ${property.price:,.0f} (${property.price_per_sqft:.0f}/sqft)
- Features: {', '.join(property.features[:5])}
- {property.description[:200]}

Similarity Score: {score:.2f}

Provide a concise 1-2 sentence explanation of why this property matches the query.
Focus on the most relevant matching features."""

        explanation = await self.llm.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful real estate assistant explaining property matches."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            provider="openai",
            temperature=0.3,
            max_tokens=150
        )

        return explanation.strip()

    def _extract_highlighted_features(
        self,
        query: str,
        property: Property
    ) -> List[str]:
        """Extract features that match the query"""
        query_lower = query.lower()
        highlighted = []

        # Check for keyword matches
        keywords = [
            "pool", "garage", "hardwood", "granite", "stainless",
            "updated", "renovated", "fireplace", "deck", "patio",
            "basement", "attic", "laundry", "office", "yard", "garden"
        ]

        for keyword in keywords:
            if keyword in query_lower:
                matching_features = [
                    f for f in property.features
                    if keyword in f.lower()
                ]
                highlighted.extend(matching_features)

        return highlighted[:5]  # Limit to top 5


# Example usage
async def example_search():
    """Example of using the search engine"""
    engine = PropertySearchEngine()

    # Create sample property
    sample_property = Property(
        id="prop_001",
        address="123 Main St",
        city="San Francisco",
        state="CA",
        zip_code="94102",
        bedrooms=3,
        bathrooms=2.0,
        square_feet=1800,
        year_built=2015,
        property_type="Single Family",
        price=950000,
        price_per_sqft=528,
        features=["Updated Kitchen", "Hardwood Floors", "Garage", "Backyard"],
        description="Beautiful modern home in quiet neighborhood near schools",
        listed_date=datetime.utcnow(),
        neighborhood="Sunset District",
        school_district="SFUSD"
    )

    # Index property
    await engine.index_property(sample_property)

    # Search
    query = SearchQuery(
        query="Family home near good schools, 3 bedrooms, under 1M with garage",
        max_price=1000000
    )

    results = await engine.search(query)
    return results
