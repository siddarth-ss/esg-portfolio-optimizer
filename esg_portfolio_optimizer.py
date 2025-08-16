#!/usr/bin/env python3
"""
ESG Investment Portfolio Optimizer
Sustainable finance portfolio optimization using ESG scoring, risk-adjusted returns, 
and impact measurement. Addresses growing demand for responsible investing.
Author: Siddarth Sivasubramanian
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import yfinance as yf
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

class ESGPortfolioOptimizer:
    def __init__(self):
        self.esg_stocks = None
        self.price_data = None
        self.returns_data = None
        self.esg_scores = None
        self.optimal_weights = None
        self.portfolio_metrics = {}
        
    def initialize_esg_universe(self):
        """Initialize universe of ESG stocks with ratings"""
        # ESG-focused stock universe with synthetic ESG scores
        esg_universe = {
            # Technology & Clean Energy
            'MSFT': {'sector': 'Technology', 'esg_score': 88, 'carbon_intensity': 12},
            'AAPL': {'sector': 'Technology', 'esg_score': 85, 'carbon_intensity': 15},
            'GOOGL': {'sector': 'Technology', 'esg_score': 82, 'carbon_intensity': 18},
            'TSLA': {'sector': 'Clean Energy', 'esg_score': 91, 'carbon_intensity': 8},
            'ENPH': {'sector': 'Clean Energy', 'esg_score': 89, 'carbon_intensity': 10},
            
            # Healthcare & Life Sciences
            'JNJ': {'sector': 'Healthcare', 'esg_score': 86, 'carbon_intensity': 14},
            'UNH': {'sector': 'Healthcare', 'esg_score': 83, 'carbon_intensity': 16},
            'PFE': {'sector': 'Healthcare', 'esg_score': 81, 'carbon_intensity': 17},
            
            # Consumer Goods (Sustainable)
            'UNVR': {'sector': 'Consumer Goods', 'esg_score': 87, 'carbon_intensity': 13},
            'PG': {'sector': 'Consumer Goods', 'esg_score': 84, 'carbon_intensity': 15},
            
            # Financial Services
            'BLK': {'sector': 'Financial', 'esg_score': 85, 'carbon_intensity': 11},
            'MS': {'sector': 'Financial', 'esg_score': 82, 'carbon_intensity': 14},
            
            # Utilities (Clean)
            'NEE': {'sector': 'Clean Utilities', 'esg_score': 92, 'carbon_intensity': 7},
            'AEP': {'sector': 'Clean Utilities', 'esg_score': 88, 'carbon_intensity': 9},
            
            # Materials (Sustainable)
            'LIN': {'sector': 'Materials', 'esg_score': 86, 'carbon_intensity': 12},
        }
        
        # Create DataFrame
        self.esg_stocks = pd.DataFrame.from_dict(esg_universe, orient='index')
        self.esg_stocks.index.name = 'symbol'
        self.esg_stocks.reset_index(inplace=True)
        
        # Add additional ESG metrics
        np.random.seed(42)  # For reproducible results
        n_stocks = len(self.esg_stocks)
        
        self.esg_stocks['governance_score'] = np.random.normal(80, 10, n_stocks).clip(60, 100)
        self.esg_stocks['social_score'] = np.random.normal(75, 12, n_stocks).clip(50, 100)
        self.esg_stocks['environmental_score'] = np.random.normal(82, 8, n_stocks).clip(65, 100)
        self.esg_stocks['diversity_score'] = np.random.normal(78, 15, n_stocks).clip(40, 100)
        self.esg_stocks['impact_score'] = np.random.normal(85, 10, n_stocks).clip(60, 100)
        
        print(f"✓ Initialized ESG universe with {len(self.esg_stocks)} stocks")
        return self.esg_stocks
    
    def fetch_market_data(self, period='2y'):
        """Fetch historical price data for ESG stocks"""
        if self.esg_stocks is None:
            print("Error: ESG universe not initialized")
            return None
        
        symbols = self.esg_stocks['symbol'].tolist()
        price_data = {}
        
        print("📊 Fetching market data...")
        for symbol in symbols:
            try:
                ticker = yf.Ticker(symbol)
                data = ticker.history(period=period)
                if len(data) > 0:
                    price_data[symbol] = data['Close']
                    print(f"✓ {symbol}: {len(data)} days")
            except Exception as e:
                print(f"⚠️ Failed to fetch {symbol}: {e}")
                # Create synthetic data for missing stocks
                dates = pd.date_range(start='2022-01-01', end='2024-12-31', freq='D')
                base_price = np.random.uniform(50, 300)
                returns = np.random.normal(0.0008, 0.015, len(dates))
                prices = [base_price]
                for ret in returns[1:]:
                    prices.append(prices[-1] * (1 + ret))
                price_data[symbol] = pd.Series(prices, index=dates)
        
        if price_data:
            self.price_data = pd.DataFrame(price_data)
            self.price_data = self.price_data.dropna()
            
            # Calculate returns
            self.returns_data = self.price_data.pct_change().dropna()
            
            print(f"✓ Market data fetched for {len(price_data)} stocks")
            print(f"✓ Date range: {self.price_data.index[0].date()} to {self.price_data.index[-1].date()}")
            return self.price_data
        
        return None
    
    def calculate_esg_scores(self):
        """Calculate comprehensive ESG scores"""
        if self.esg_stocks is None:
            print("Error: ESG data not available")
            return None
        
        # Weighted ESG score calculation
        weights = {
            'environmental_score': 0.35,
            'social_score': 0.30,
            'governance_score': 0.25,
            'diversity_score': 0.10
        }
        
        esg_components = ['environmental_score', 'social_score', 'governance_score', 'diversity_score']
        
        # Calculate weighted ESG score
        self.esg_stocks['weighted_esg_score'] = 0
        for component, weight in weights.items():
            self.esg_stocks['weighted_esg_score'] += self.esg_stocks[component] * weight
        
        # Calculate ESG risk score (inverse of carbon intensity and other factors)
        self.esg_stocks['esg_risk_score'] = 100 - (self.esg_stocks['carbon_intensity'] * 2)
        self.esg_stocks['esg_risk_score'] = self.esg_stocks['esg_risk_score'].clip(0, 100)
        
        # Combined ESG rating
        self.esg_stocks['combined_esg_score'] = (
            self.esg_stocks['weighted_esg_score'] * 0.7 + 
            self.esg_stocks['esg_risk_score'] * 0.3
        )
        
        # ESG categories
        self.esg_stocks['esg_rating'] = pd.cut(
            self.esg_stocks['combined_esg_score'],
            bins=[0, 70, 80, 90, 100],
            labels=['B', 'A-', 'A', 'A+'],
            include_lowest=True
        )
        
        # Create summary scores
        self.esg_scores = self.esg_stocks.set_index('symbol')[
            ['combined_esg_score', 'esg_rating', 'carbon_intensity', 'impact_score']
        ]
        
        print("✓ ESG scores calculated")
        print(f"✓ Average ESG Score: {self.esg_stocks['combined_esg_score'].mean():.1f}")
        print(f"✓ ESG Rating Distribution:")
        print(self.esg_stocks['esg_rating'].value_counts().to_string())
        
        return self.esg_scores
    
    def calculate_portfolio_metrics(self, weights):
        """Calculate portfolio risk and return metrics"""
        if self.returns_data is None:
            return None
        
        # Align weights with available data
        available_symbols = self.returns_data.columns
        weight_series = pd.Series(weights, index=available_symbols)
        
        # Portfolio returns
        portfolio_returns = (self.returns_data * weight_series).sum(axis=1)
        
        # Risk and return metrics
        annual_return = portfolio_returns.mean() * 252
        annual_volatility = portfolio_returns.std() * np.sqrt(252)
        sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        # Downside metrics
        negative_returns = portfolio_returns[portfolio_returns < 0]
        downside_volatility = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0
        sortino_ratio = annual_return / downside_volatility if downside_volatility > 0 else 0
        
        # Maximum drawdown
        cumulative_returns = (1 + portfolio_returns).cumprod()
        rolling_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Value at Risk (95% confidence)
        var_95 = np.percentile(portfolio_returns, 5)
        cvar_95 = portfolio_returns[portfolio_returns <= var_95].mean()
        
        return {
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'var_95': var_95,
            'cvar_95': cvar_95,
            'portfolio_returns': portfolio_returns
        }
    
    def calculate_esg_portfolio_score(self, weights):
        """Calculate portfolio-level ESG score"""
        if self.esg_scores is None:
            return 0
        
        # Align weights with ESG scores
        available_symbols = self.esg_scores.index
        weight_series = pd.Series(weights, index=available_symbols)
        
        # Weighted ESG score
        portfolio_esg_score = (self.esg_scores['combined_esg_score'] * weight_series).sum()
        
        # Carbon intensity (lower is better)
        portfolio_carbon_intensity = (self.esg_scores['carbon_intensity'] * weight_series).sum()
        
        # Impact score
        portfolio_impact_score = (self.esg_scores['impact_score'] * weight_series).sum()
        
        return {
            'esg_score': portfolio_esg_score,
            'carbon_intensity': portfolio_carbon_intensity,
            'impact_score': portfolio_impact_score
        }
    
    def optimize_portfolio(self, objective='esg_sharpe', min_esg_score=75, max_carbon_intensity=20):
        """Optimize portfolio with ESG constraints"""
        if self.returns_data is None or self.esg_scores is None:
            print("Error: Missing data for optimization")
            return None
        
        symbols = self.returns_data.columns
        n_assets = len(symbols)
        
        # Objective function
        def objective_function(weights):
            # Calculate portfolio metrics
            portfolio_metrics = self.calculate_portfolio_metrics(weights)
            esg_metrics = self.calculate_esg_portfolio_score(weights)
            
            if portfolio_metrics is None:
                return 1e6
            
            if objective == 'esg_sharpe':
                # Maximize ESG-adjusted Sharpe ratio
                sharpe = portfolio_metrics['sharpe_ratio']
                esg_factor = esg_metrics['esg_score'] / 100  # Normalize to 0-1
                esg_sharpe = sharpe * esg_factor
                return -esg_sharpe  # Minimize negative for maximization
            
            elif objective == 'min_carbon':
                # Minimize carbon intensity while maintaining returns
                return esg_metrics['carbon_intensity']
            
            elif objective == 'max_impact':
                # Maximize impact score
                return -esg_metrics['impact_score']
            
            else:  # Traditional Sharpe ratio
                return -portfolio_metrics['sharpe_ratio']
        
        # Constraints
        constraints = []
        
        # Weights sum to 1
        constraints.append({
            'type': 'eq',
            'fun': lambda weights: np.sum(weights) - 1.0
        })
        
        # ESG score constraint
        def esg_constraint(weights):
            esg_metrics = self.calculate_esg_portfolio_score(weights)
            return esg_metrics['esg_score'] - min_esg_score
        
        constraints.append({
            'type': 'ineq',
            'fun': esg_constraint
        })
        
        # Carbon intensity constraint
        def carbon_constraint(weights):
            esg_metrics = self.calculate_esg_portfolio_score(weights)
            return max_carbon_intensity - esg_metrics['carbon_intensity']
        
        constraints.append({
            'type': 'ineq',
            'fun': carbon_constraint
        })
        
        # Bounds (no short selling, max 25% in any single stock)
        bounds = [(0, 0.25) for _ in range(n_assets)]
        
        # Initial guess (equal weights)
        initial_weights = np.array([1.0/n_assets] * n_assets)
        
        # Optimization
        print(f"🎯 Optimizing portfolio with objective: {objective}")
        print(f"   Min ESG Score: {min_esg_score}")
        print(f"   Max Carbon Intensity: {max_carbon_intensity}")
        
        result = minimize(
            objective_function,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        if result.success:
            self.optimal_weights = pd.Series(result.x, index=symbols)
            
            # Calculate final portfolio metrics
            final_metrics = self.calculate_portfolio_metrics(result.x)
            final_esg = self.calculate_esg_portfolio_score(result.x)
            
            self.portfolio_metrics = {
                'weights': self.optimal_weights,
                'financial_metrics': final_metrics,
                'esg_metrics': final_esg,
                'optimization_result': result
            }
            
            print("✅ Portfolio optimization successful!")
            print(f"   Portfolio ESG Score: {final_esg['esg_score']:.1f}")
            print(f"   Portfolio Carbon Intensity: {final_esg['carbon_intensity']:.1f}")
            print(f"   Expected Annual Return: {final_metrics['annual_return']:.2%}")
            print(f"   Annual Volatility: {final_metrics['annual_volatility']:.2%}")
            print(f"   Sharpe Ratio: {final_metrics['sharpe_ratio']:.2f}")
            
            return self.portfolio_metrics
        
        else:
            print("❌ Portfolio optimization failed")
            print(f"   Reason: {result.message}")
            return None
    
    def compare_strategies(self):
        """Compare different optimization strategies"""
        if self.returns_data is None or self.esg_scores is None:
            print("Error: Missing data for comparison")
            return None
        
        strategies = {
            'Traditional Sharpe': {'objective': 'sharpe', 'min_esg_score': 0, 'max_carbon_intensity': 100},
            'ESG Constrained': {'objective': 'sharpe', 'min_esg_score': 75, 'max_carbon_intensity': 20},
            'ESG-Adjusted Sharpe': {'objective': 'esg_sharpe', 'min_esg_score': 70, 'max_carbon_intensity': 25},
            'Low Carbon': {'objective': 'min_carbon', 'min_esg_score': 75, 'max_carbon_intensity': 15},
            'High Impact': {'objective': 'max_impact', 'min_esg_score': 80, 'max_carbon_intensity': 20}
        }
        
        comparison_results = {}
        
        for strategy_name, params in strategies.items():
            print(f"\n🔍 Analyzing {strategy_name} strategy...")
            result = self.optimize_portfolio(**params)
            
            if result:
                comparison_results[strategy_name] = {
                    'weights': result['weights'],
                    'annual_return': result['financial_metrics']['annual_return'],
                    'annual_volatility': result['financial_metrics']['annual_volatility'],
                    'sharpe_ratio': result['financial_metrics']['sharpe_ratio'],
                    'max_drawdown': result['financial_metrics']['max_drawdown'],
                    'esg_score': result['esg_metrics']['esg_score'],
                    'carbon_intensity': result['esg_metrics']['carbon_intensity'],
                    'impact_score': result['esg_metrics']['impact_score']
                }
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame.from_dict(comparison_results, orient='index')
        
        print("\n📊 Strategy Comparison Summary:")
        print("=" * 60)
        for strategy in comparison_df.index:
            data = comparison_df.loc[strategy]
            print(f"\n{strategy}:")
            print(f"  Return: {data['annual_return']:.2%} | Vol: {data['annual_volatility']:.2%}")
            print(f"  Sharpe: {data['sharpe_ratio']:.2f} | Max DD: {data['max_drawdown']:.2%}")
            print(f"  ESG: {data['esg_score']:.1f} | Carbon: {data['carbon_intensity']:.1f}")
            print(f"  Impact: {data['impact_score']:.1f}")
        
        return comparison_results
    
    def create_visualizations(self):
        """Create comprehensive ESG portfolio visualizations"""
        if self.portfolio_metrics is None or self.esg_stocks is None:
            print("Error: No optimization results to visualize")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('ESG Portfolio Optimization Dashboard', fontsize=16, fontweight='bold')
        
        # Plot 1: Portfolio Weights
        ax1 = axes[0, 0]
        weights = self.portfolio_metrics['weights']
        top_holdings = weights.nlargest(10)
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(top_holdings)))
        bars = ax1.bar(range(len(top_holdings)), top_holdings.values, color=colors)
        ax1.set_xticks(range(len(top_holdings)))
        ax1.set_xticklabels(top_holdings.index, rotation=45)
        ax1.set_ylabel('Weight (%)')
        ax1.set_title('Portfolio Allocation (Top 10 Holdings)')
        ax1.grid(True, alpha=0.3)
        
        # Add weight labels on bars
        for bar, weight in zip(bars, top_holdings.values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{weight:.1%}', ha='center', va='bottom')
        
        # Plot 2: ESG Scores by Sector
        ax2 = axes[0, 1]
        sector_esg = self.esg_stocks.groupby('sector')['combined_esg_score'].mean().sort_values(ascending=False)
        
        bars = ax2.barh(sector_esg.index, sector_esg.values, color='green', alpha=0.7)
        ax2.set_xlabel('Average ESG Score')
        ax2.set_title('ESG Scores by Sector')
        ax2.grid(True, alpha=0.3)
        
        # Add score labels
        for bar, score in zip(bars, sector_esg.values):
            width = bar.get_width()
            ax2.text(width + 1, bar.get_y() + bar.get_height()/2.,
                    f'{score:.1f}', ha='left', va='center')
        
        # Plot 3: Risk-Return Scatter with ESG Overlay
        ax3 = axes[1, 0]
        if self.returns_data is not None:
            annual_returns = self.returns_data.mean() * 252
            annual_volatility = self.returns_data.std() * np.sqrt(252)
            
            # Get ESG scores for available symbols
            esg_scores_aligned = self.esg_scores.loc[annual_returns.index, 'combined_esg_score']
            
            scatter = ax3.scatter(annual_volatility, annual_returns, 
                                c=esg_scores_aligned, cmap='RdYlGn', 
                                s=100, alpha=0.7)
            
            # Highlight portfolio
            portfolio_return = self.portfolio_metrics['financial_metrics']['annual_return']
            portfolio_vol = self.portfolio_metrics['financial_metrics']['annual_volatility']
            portfolio_esg = self.portfolio_metrics['esg_metrics']['esg_score']
            
            ax3.scatter(portfolio_vol, portfolio_return, 
                       c='red', s=200, marker='*', 
                       label=f'ESG Portfolio (ESG: {portfolio_esg:.1f})')
            
            ax3.set_xlabel('Annual Volatility')
            ax3.set_ylabel('Annual Return')
            ax3.set_title('Risk-Return Profile (Color = ESG Score)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            plt.colorbar(scatter, ax=ax3, label='ESG Score')
        
        # Plot 4: Portfolio Performance Over Time
        ax4 = axes[1, 1]
        if 'portfolio_returns' in self.portfolio_metrics['financial_metrics']:
            portfolio_returns = self.portfolio_metrics['financial_metrics']['portfolio_returns']
            cumulative_returns = (1 + portfolio_returns).cumprod()
            
            ax4.plot(cumulative_returns.index, cumulative_returns.values, 
                    color='green', linewidth=2, label='ESG Portfolio')
            
            # Compare with equal-weight benchmark
            equal_weight_returns = self.returns_data.mean(axis=1)
            equal_weight_cumulative = (1 + equal_weight_returns).cumprod()
            
            ax4.plot(equal_weight_cumulative.index, equal_weight_cumulative.values, 
                    color='blue', linewidth=1, alpha=0.7, label='Equal Weight Benchmark')
            
            ax4.set_xlabel('Date')
            ax4.set_ylabel('Cumulative Return')
            ax4.set_title('Portfolio Performance Comparison')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('esg_portfolio_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ ESG portfolio visualizations created")
    
    def generate_impact_report(self):
        """Generate ESG impact and sustainability report"""
        if self.portfolio_metrics is None:
            print("Error: No portfolio data for impact report")
            return None
        
        report = []
        report.append("=" * 70)
        report.append("ESG INVESTMENT PORTFOLIO - IMPACT REPORT")
        report.append("=" * 70)
        report.append(f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Portfolio Universe: {len(self.esg_stocks)} ESG-Screened Securities")
        report.append("")
        
        # Executive Summary
        weights = self.portfolio_metrics['weights']
        fin_metrics = self.portfolio_metrics['financial_metrics']
        esg_metrics = self.portfolio_metrics['esg_metrics']
        
        report.append("📊 EXECUTIVE SUMMARY")
        report.append("-" * 20)
        report.append(f"Portfolio ESG Score: {esg_metrics['esg_score']:.1f}/100")
        report.append(f"Carbon Intensity: {esg_metrics['carbon_intensity']:.1f} tCO2e/Revenue")
        report.append(f"Impact Score: {esg_metrics['impact_score']:.1f}/100")
        report.append(f"Expected Annual Return: {fin_metrics['annual_return']:.2%}")
        report.append(f"Annual Volatility: {fin_metrics['annual_volatility']:.2%}")
        report.append(f"Sharpe Ratio: {fin_metrics['sharpe_ratio']:.2f}")
        report.append("")
        
        # Portfolio Composition
        report.append("🏢 PORTFOLIO COMPOSITION")
        report.append("-" * 24)
        top_holdings = weights.nlargest(10)
        for symbol, weight in top_holdings.items():
            sector = self.esg_stocks[self.esg_stocks['symbol'] == symbol]['sector'].iloc[0]
            esg_score = self.esg_scores.loc[symbol, 'combined_esg_score']
            report.append(f"{symbol:<6} {weight:>7.1%} | {sector:<15} | ESG: {esg_score:.0f}")
        report.append("")
        
        # Sector Allocation
        report.append("🏭 SECTOR ALLOCATION")
        report.append("-" * 18)
        sector_weights = {}
        for symbol, weight in weights.items():
            sector = self.esg_stocks[self.esg_stocks['symbol'] == symbol]['sector'].iloc[0]
            sector_weights[sector] = sector_weights.get(sector, 0) + weight
        
        for sector, weight in sorted(sector_weights.items(), key=lambda x: x[1], reverse=True):
            report.append(f"{sector:<20} {weight:>7.1%}")
        report.append("")
        
        # ESG Performance Metrics
        report.append("🌱 ESG PERFORMANCE METRICS")
        report.append("-" * 27)
        
        # Calculate portfolio ESG breakdown
        esg_components = ['environmental_score', 'social_score', 'governance_score']
        for component in esg_components:
            weighted_score = 0
            for symbol, weight in weights.items():
                score = self.esg_stocks[self.esg_stocks['symbol'] == symbol][component].iloc[0]
                weighted_score += score * weight
            
            component_name = component.replace('_score', '').title()
            report.append(f"{component_name:<15} Score: {weighted_score:.1f}/100")
        
        report.append(f"{'Diversity':<15} Score: {np.average([self.esg_stocks[self.esg_stocks['symbol'] == s]['diversity_score'].iloc[0] for s in weights.index], weights=weights.values):.1f}/100")
        report.append("")
        
        # Sustainability Impact
        report.append("🌍 SUSTAINABILITY IMPACT")
        report.append("-" * 23)
        
        # Carbon footprint analysis
        total_carbon = esg_metrics['carbon_intensity']
        benchmark_carbon = 25.0  # Typical market carbon intensity
        carbon_reduction = (benchmark_carbon - total_carbon) / benchmark_carbon * 100
        
        report.append(f"Portfolio Carbon Intensity: {total_carbon:.1f} tCO2e/Revenue")
        report.append(f"Market Benchmark: {benchmark_carbon:.1f} tCO2e/Revenue")
        report.append(f"Carbon Reduction vs Benchmark: {carbon_reduction:.1f}%")
        report.append("")
        
        # ESG Rating Distribution
        esg_distribution = {}
        for symbol, weight in weights.items():
            rating = self.esg_scores.loc[symbol, 'esg_rating']
            esg_distribution[rating] = esg_distribution.get(rating, 0) + weight
        
        report.append("📈 ESG RATING DISTRIBUTION")
        report.append("-" * 26)
        for rating in ['A+', 'A', 'A-', 'B']:
            if rating in esg_distribution:
                report.append(f"ESG Rating {rating}: {esg_distribution[rating]:.1%}")
        report.append("")
        
        # Risk Analysis
        report.append("⚠️  RISK ANALYSIS")
        report.append("-" * 15)
        report.append(f"Maximum Drawdown: {fin_metrics['max_drawdown']:.2%}")
        report.append(f"Value at Risk (95%): {fin_metrics['var_95']:.2%} daily")
        report.append(f"Expected Shortfall (95%): {fin_metrics['cvar_95']:.2%} daily")
        report.append(f"Sortino Ratio: {fin_metrics['sortino_ratio']:.2f}")
        report.append("")
        
        # Investment Themes
        report.append("🎯 INVESTMENT THEMES")
        report.append("-" * 19)
        themes = {
            'Clean Energy Transition': ['TSLA', 'ENPH', 'NEE'],
            'Healthcare Innovation': ['JNJ', 'UNH', 'PFE'],
            'Sustainable Technology': ['MSFT', 'AAPL', 'GOOGL'],
            'Responsible Finance': ['BLK', 'MS'],
            'Circular Economy': ['UNVR', 'PG', 'LIN']
        }
        
        for theme, theme_symbols in themes.items():
            theme_weight = sum(weights.get(symbol, 0) for symbol in theme_symbols)
            if theme_weight > 0.01:  # Only show themes with >1% allocation
                report.append(f"{theme}: {theme_weight:.1%}")
        report.append("")
        
        # Performance Attribution
        report.append("📊 PERFORMANCE DRIVERS")
        report.append("-" * 21)
        report.append("Key factors contributing to portfolio performance:")
        report.append("• High-quality ESG companies with strong governance")
        report.append("• Diversification across sustainable sectors")
        report.append("• Lower carbon intensity reducing transition risk")
        report.append("• Focus on companies with positive social impact")
        report.append("• Integration of ESG factors in investment process")
        report.append("")
        
        # Future Outlook
        report.append("🔮 FUTURE OUTLOOK")
        report.append("-" * 16)
        report.append("Expected trends supporting ESG investing:")
        report.append("• Increasing regulatory focus on climate disclosure")
        report.append("• Growing investor demand for sustainable investments")
        report.append("• Corporate transition to net-zero business models")
        report.append("• Innovation in clean technology and renewable energy")
        report.append("• Rising importance of social responsibility")
        report.append("")
        
        report.append("=" * 70)
        report.append("Report prepared by Siddarth Sivasubramanian")
        report.append("ESG Investment Portfolio Optimizer")
        report.append("=" * 70)
        
        # Save report
        with open('esg_impact_report.txt', 'w') as f:
            f.write('\n'.join(report))
        
        print("✓ ESG impact report generated")
        return '\n'.join(report)

def main():
    """Main execution function"""
    print("🌱 ESG Investment Portfolio Optimizer")
    print("=" * 50)
    
    # Initialize optimizer
    optimizer = ESGPortfolioOptimizer()
    
    # Setup ESG universe
    print("\n📋 Setting up ESG universe...")
    optimizer.initialize_esg_universe()
    
    # Fetch market data
    print("\n📊 Fetching market data...")
    optimizer.fetch_market_data()
    
    # Calculate ESG scores
    print("\n🎯 Calculating ESG scores...")
    optimizer.calculate_esg_scores()
    
    # Optimize portfolio
    print("\n🔧 Optimizing ESG portfolio...")
    result = optimizer.optimize_portfolio(
        objective='esg_sharpe',
        min_esg_score=75,
        max_carbon_intensity=20
    )
    
    if result:
        # Compare strategies
        print("\n📈 Comparing optimization strategies...")
        comparison = optimizer.compare_strategies()
        
        # Create visualizations
        print("\n📊 Creating visualizations...")
        optimizer.create_visualizations()
        
        # Generate impact report
        print("\n📄 Generating impact report...")
        impact_report = optimizer.generate_impact_report()
        
        print("\n✅ ESG Portfolio Optimization Complete!")
        print("Files generated:")
        print("- esg_portfolio_dashboard.png")
        print("- esg_impact_report.txt")
    else:
        print("\n❌ Portfolio optimization failed")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    main()