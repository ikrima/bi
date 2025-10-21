"""
Calculate agent performance metrics from listing data
"""
from typing import List, Dict, Optional
from datetime import date, datetime, timedelta
from collections import defaultdict
import statistics

from .models import (
    Listing, AgentMetrics, MarketMetrics,
    CompetitiveAnalysis, ListingStatus
)


class MetricsCalculator:
    """Calculate performance metrics for agents"""

    def calculate_agent_metrics(
        self,
        agent_id: str,
        agent_name: str,
        listings: List[Listing],
        period_start: date,
        period_end: date
    ) -> AgentMetrics:
        """
        Calculate performance metrics for an agent

        Args:
            agent_id: Agent identifier
            agent_name: Agent name
            listings: List of agent's listings
            period_start: Start of analysis period
            period_end: End of analysis period

        Returns:
            Calculated metrics
        """
        # Filter listings to period
        period_listings = [
            l for l in listings
            if period_start <= l.list_date <= period_end
        ]

        # Separate sold vs all listings
        sold_listings = [
            l for l in period_listings
            if l.status == ListingStatus.SOLD and l.sold_price
        ]

        # Calculate metrics
        metrics = AgentMetrics(
            agent_id=agent_id,
            agent_name=agent_name,
            period_start=period_start,
            period_end=period_end,
            total_listings=len(period_listings),
            total_sales=len(sold_listings)
        )

        if sold_listings:
            # Volume metrics
            metrics.total_volume = sum(l.sold_price for l in sold_listings)
            metrics.average_sold_price = statistics.mean(
                l.sold_price for l in sold_listings
            )

            # Days on market
            dom_values = [
                l.days_on_market for l in sold_listings
                if l.days_on_market is not None
            ]
            if dom_values:
                metrics.average_days_on_market = statistics.mean(dom_values)

            # Price per sqft
            price_per_sqft_values = [
                l.sold_price / l.square_feet
                for l in sold_listings
                if l.square_feet and l.square_feet > 0
            ]
            if price_per_sqft_values:
                metrics.average_price_per_sqft = statistics.mean(price_per_sqft_values)

            # List to sale ratio
            list_to_sale_ratios = [
                l.sold_price / l.list_price
                for l in sold_listings
                if l.list_price > 0
            ]
            if list_to_sale_ratios:
                metrics.list_to_sale_ratio = statistics.mean(list_to_sale_ratios)

        if period_listings:
            # Average list price
            metrics.average_list_price = statistics.mean(
                l.list_price for l in period_listings
            )

            # Closing rate
            metrics.closing_rate = (len(sold_listings) / len(period_listings)) * 100

        return metrics

    def calculate_market_metrics(
        self,
        area: str,
        all_listings: List[Listing],
        period_start: date,
        period_end: date
    ) -> MarketMetrics:
        """
        Calculate market-wide metrics for an area

        Args:
            area: Geographic area (city or ZIP)
            all_listings: All listings in the area
            period_start: Start of analysis period
            period_end: End of analysis period

        Returns:
            Market metrics
        """
        # Filter to period and area
        period_listings = [
            l for l in all_listings
            if period_start <= l.list_date <= period_end
        ]

        sold_listings = [
            l for l in period_listings
            if l.status == ListingStatus.SOLD and l.sold_price
        ]

        active_listings = [
            l for l in all_listings
            if l.status == ListingStatus.ACTIVE
        ]

        metrics = MarketMetrics(
            area=area,
            period_start=period_start,
            period_end=period_end,
            total_listings=len(period_listings),
            total_sales=len(sold_listings),
            inventory_level=len(active_listings)
        )

        if sold_listings:
            metrics.total_volume = sum(l.sold_price for l in sold_listings)

            sold_prices = [l.sold_price for l in sold_listings]
            metrics.median_sold_price = statistics.median(sold_prices)

            dom_values = [
                l.days_on_market for l in sold_listings
                if l.days_on_market is not None
            ]
            if dom_values:
                metrics.median_days_on_market = statistics.median(dom_values)

            price_per_sqft_values = [
                l.sold_price / l.square_feet
                for l in sold_listings
                if l.square_feet and l.square_feet > 0
            ]
            if price_per_sqft_values:
                metrics.median_price_per_sqft = statistics.median(price_per_sqft_values)

        if period_listings:
            list_prices = [l.list_price for l in period_listings]
            metrics.median_list_price = statistics.median(list_prices)

        # Calculate months of supply
        if len(sold_listings) > 0:
            period_days = (period_end - period_start).days
            sales_per_month = (len(sold_listings) / period_days) * 30
            if sales_per_month > 0:
                metrics.months_of_supply = len(active_listings) / sales_per_month

        return metrics

    def create_competitive_analysis(
        self,
        agent_metrics: AgentMetrics,
        market_metrics: MarketMetrics,
        all_agent_metrics: List[AgentMetrics]
    ) -> CompetitiveAnalysis:
        """
        Create competitive analysis comparing agent to market

        Args:
            agent_metrics: Metrics for the target agent
            market_metrics: Market-wide metrics
            all_agent_metrics: Metrics for all agents in market

        Returns:
            Competitive analysis
        """
        analysis = CompetitiveAnalysis(
            agent_metrics=agent_metrics,
            market_metrics=market_metrics,
            volume_vs_market=0.0,
            dom_vs_market=0.0,
            price_vs_market=0.0
        )

        # Calculate comparative ratios
        if market_metrics.total_volume > 0:
            analysis.volume_vs_market = (
                agent_metrics.total_volume / market_metrics.total_volume
            )

        if market_metrics.median_days_on_market:
            if agent_metrics.average_days_on_market:
                analysis.dom_vs_market = (
                    agent_metrics.average_days_on_market /
                    market_metrics.median_days_on_market
                )

        if market_metrics.median_sold_price:
            if agent_metrics.average_sold_price:
                analysis.price_vs_market = (
                    agent_metrics.average_sold_price /
                    market_metrics.median_sold_price
                )

        # Calculate percentiles
        if all_agent_metrics:
            # Volume percentile
            volumes = sorted([a.total_volume for a in all_agent_metrics])
            agent_volume_rank = sum(
                1 for v in volumes if v <= agent_metrics.total_volume
            )
            analysis.volume_percentile = int(
                (agent_volume_rank / len(volumes)) * 100
            )

            # Closing rate percentile
            closing_rates = sorted([
                a.closing_rate for a in all_agent_metrics
                if a.closing_rate is not None
            ])
            if agent_metrics.closing_rate and closing_rates:
                agent_closing_rank = sum(
                    1 for r in closing_rates if r <= agent_metrics.closing_rate
                )
                analysis.closing_rate_percentile = int(
                    (agent_closing_rank / len(closing_rates)) * 100
                )

            # DOM percentile (lower is better, so invert)
            doms = sorted([
                a.average_days_on_market for a in all_agent_metrics
                if a.average_days_on_market is not None
            ])
            if agent_metrics.average_days_on_market and doms:
                agent_dom_rank = sum(
                    1 for d in doms if d >= agent_metrics.average_days_on_market
                )
                analysis.dom_percentile = int(
                    (agent_dom_rank / len(doms)) * 100
                )

        # Identify strengths and opportunities
        analysis.strengths = self._identify_strengths(
            agent_metrics, market_metrics, analysis
        )
        analysis.opportunities = self._identify_opportunities(
            agent_metrics, market_metrics, analysis
        )

        return analysis

    def _identify_strengths(
        self,
        agent: AgentMetrics,
        market: MarketMetrics,
        analysis: CompetitiveAnalysis
    ) -> List[str]:
        """Identify agent's competitive strengths"""
        strengths = []

        # High volume percentile
        if analysis.volume_percentile and analysis.volume_percentile >= 75:
            strengths.append(
                f"Top {100 - analysis.volume_percentile}% sales volume"
            )

        # Fast sales
        if analysis.dom_percentile and analysis.dom_percentile >= 75:
            strengths.append(
                f"Sells {analysis.dom_percentile}% faster than average"
            )

        # High closing rate
        if agent.closing_rate and agent.closing_rate >= 75:
            strengths.append(
                f"Excellent {agent.closing_rate:.0f}% closing rate"
            )

        # Above-market pricing
        if analysis.price_vs_market > 1.1:
            premium = (analysis.price_vs_market - 1) * 100
            strengths.append(
                f"Commands {premium:.0f}% premium over market median"
            )

        return strengths

    def _identify_opportunities(
        self,
        agent: AgentMetrics,
        market: MarketMetrics,
        analysis: CompetitiveAnalysis
    ) -> List[str]:
        """Identify opportunities for improvement"""
        opportunities = []

        # Low closing rate
        if agent.closing_rate and agent.closing_rate < 60:
            opportunities.append(
                "Improve closing rate through better pricing or negotiation"
            )

        # Slow sales
        if analysis.dom_vs_market > 1.2:
            opportunities.append(
                "Reduce days on market through better marketing or pricing strategy"
            )

        # Low volume
        if analysis.volume_percentile and analysis.volume_percentile < 50:
            opportunities.append(
                "Increase market share through expanded marketing reach"
            )

        # Below-market pricing
        if analysis.price_vs_market < 0.95:
            opportunities.append(
                "Target higher-value properties or premium neighborhoods"
            )

        return opportunities
