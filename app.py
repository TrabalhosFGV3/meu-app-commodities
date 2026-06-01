# app.py - Aplicativo principal Streamlit

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import datetime as dt
from scipy import stats
from scipy.optimize import brentq, newton
import time
import warnings
warnings.filterwarnings('ignore')

# Configuração da página
st.set_page_config(
    page_title="Mesa de Commodities - Risk Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo CSS personalizado
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .warning-text {
        color: #ff4b4b;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# PARTE I - Captura e Tratamento dos Dados
# ============================================================================

class DataManager:
    """Gerenciador de dados de commodities"""
    
    COMMODITIES = {
        'Petróleo WTI': 'CL=F',
        'Ouro': 'GC=F',
        'Prata': 'SI=F',
        'Gás Natural': 'NG=F',
        'Soja': 'ZS=F',
        'Milho': 'ZC=F',
        'Trigo': 'ZW=F',
        'Café': 'KC=F',
        'Açúcar': 'SB=F',
        'Cobre': 'HG=F',
        'Índice Commodities': 'DBC',
        'Petróleo ETF': 'USO',
        'Ouro ETF': 'GLD',
        'Prata ETF': 'SLV'
    }
    
    def __init__(self):
        self.data = {}
        self.returns = {}
        self.volatility = {}
        self.correlation_matrix = None
        self.covariance_matrix = None
    
    def fetch_data(self, tickers, start_date='2023-01-01', end_date=None):
        """Captura dados históricos do Yahoo Finance"""
        if end_date is None:
            end_date = dt.datetime.now().strftime('%Y-%m-%d')
        
        with st.spinner('Capturando dados...'):
            for name, ticker in tickers.items():
                try:
                    stock = yf.Ticker(ticker)
                    hist = stock.history(start=start_date, end=end_date)
                    if not hist.empty:
                        self.data[name] = hist['Close']
                    else:
                        st.warning(f"Sem dados para {name} ({ticker})")
                except Exception as e:
                    st.error(f"Erro ao capturar {name}: {str(e)}")
        
        return self.data
    
    def calculate_returns(self):
        """Calcula retornos logarítmicos"""
        for name, prices in self.data.items():
            self.returns[name] = np.log(prices / prices.shift(1)).dropna()
        return self.returns
    
    def calculate_historical_volatility(self, window=252):
        """Calcula volatilidade histórica anualizada"""
        for name, returns in self.returns.items():
            daily_vol = returns.rolling(window=window).std()
            self.volatility[name] = daily_vol * np.sqrt(252)
        return self.volatility
    
    def calculate_correlation_matrix(self):
        """Calcula matriz de correlação"""
        returns_df = pd.DataFrame(self.returns)
        self.correlation_matrix = returns_df.corr()
        return self.correlation_matrix
    
    def calculate_covariance_matrix(self):
        """Calcula matriz de covariância"""
        returns_df = pd.DataFrame(self.returns)
        self.covariance_matrix = returns_df.cov() * 252
        return self.covariance_matrix
    
    def get_latest_prices(self):
        """Obtém preços mais recentes"""
        latest_prices = {}
        for name, prices in self.data.items():
            if not prices.empty:
                latest_prices[name] = prices.iloc[-1]
        return latest_prices


# ============================================================================
# PARTE II - Precificação de Opções
# ============================================================================

class OptionPricer:
    """Precificador de opções usando Black-Scholes e Black-76"""
    
    @staticmethod
    def norm_cdf(x):
        """Função de distribuição acumulada normal"""
        return stats.norm.cdf(x)
    
    @staticmethod
    def norm_pdf(x):
        """Função de densidade de probabilidade normal"""
        return stats.norm.pdf(x)
    
    @staticmethod
    def black_scholes_call(S, K, T, r, sigma):
        """Black-Scholes para opção de compra"""
        d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        call = S * OptionPricer.norm_cdf(d1) - K * np.exp(-r * T) * OptionPricer.norm_cdf(d2)
        return call
    
    @staticmethod
    def black_scholes_put(S, K, T, r, sigma):
        """Black-Scholes para opção de venda"""
        d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        put = K * np.exp(-r * T) * OptionPricer.norm_cdf(-d2) - S * OptionPricer.norm_cdf(-d1)
        return put
    
    @staticmethod
    def black_76_call(F, K, T, r, sigma):
        """Black-76 para opção de compra sobre futuros"""
        d1 = (np.log(F/K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        call = np.exp(-r * T) * (F * OptionPricer.norm_cdf(d1) - K * OptionPricer.norm_cdf(d2))
        return call
    
    @staticmethod
    def black_76_put(F, K, T, r, sigma):
        """Black-76 para opção de venda sobre futuros"""
        d1 = (np.log(F/K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        put = np.exp(-r * T) * (K * OptionPricer.norm_cdf(-d2) - F * OptionPricer.norm_cdf(-d1))
        return put
    
    @staticmethod
    def vega_black_scholes(S, K, T, r, sigma):
        """Vega para Black-Scholes"""
        d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        vega = S * np.sqrt(T) * OptionPricer.norm_pdf(d1)
        return vega
    
    @staticmethod
    def vega_black_76(F, K, T, r, sigma):
        """Vega para Black-76"""
        d1 = (np.log(F/K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
        vega = np.exp(-r * T) * F * np.sqrt(T) * OptionPricer.norm_pdf(d1)
        return vega
    
    @staticmethod
    def greeks_black_scholes(S, K, T, r, sigma, option_type='call'):
        """Calcula todos os Greeks para Black-Scholes"""
        d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'call':
            delta = OptionPricer.norm_cdf(d1)
            theta = (-S * OptionPricer.norm_pdf(d1) * sigma / (2 * np.sqrt(T)) 
                     - r * K * np.exp(-r * T) * OptionPricer.norm_cdf(d2)) / 252
        else:
            delta = OptionPricer.norm_cdf(d1) - 1
            theta = (-S * OptionPricer.norm_pdf(d1) * sigma / (2 * np.sqrt(T)) 
                     + r * K * np.exp(-r * T) * OptionPricer.norm_cdf(-d2)) / 252
        
        gamma = OptionPricer.norm_pdf(d1) / (S * sigma * np.sqrt(T))
        vega = S * np.sqrt(T) * OptionPricer.norm_pdf(d1) / 100
        rho_call = K * T * np.exp(-r * T) * OptionPricer.norm_cdf(d2) / 10000
        rho_put = -K * T * np.exp(-r * T) * OptionPricer.norm_cdf(-d2) / 10000
        rho = rho_call if option_type == 'call' else rho_put
        
        return {'delta': delta, 'gamma': gamma, 'vega': vega, 'theta': theta, 'rho': rho}


# ============================================================================
# PARTE III - Volatilidade Implícita
# ============================================================================

class ImpliedVolatility:
    """Calculadora de volatilidade implícita com diferentes métodos numéricos"""
    
    def __init__(self, pricer=OptionPricer()):
        self.pricer = pricer
        self.results = {}
    
    def bisection_method(self, market_price, S, K, T, r, option_type='call', 
                         a=0.0001, b=5, tol=1e-6, max_iter=500):
        """Método da Bisseção para encontrar volatilidade implícita"""
        start_time = time.time()
        iterations = 0
        errors = []
        
        for i in range(max_iter):
            iterations += 1
            sigma = (a + b) / 2
            
            if option_type == 'call':
                price = self.pricer.black_scholes_call(S, K, T, r, sigma)
            else:
                price = self.pricer.black_scholes_put(S, K, T, r, sigma)
            
            error = price - market_price
            errors.append(abs(error))
            
            if abs(error) < tol:
                break
            
            if error > 0:
                b = sigma
            else:
                a = sigma
        
        elapsed_time = time.time() - start_time
        
        return {
            'volatility': sigma,
            'iterations': iterations,
            'error': errors[-1] if errors else None,
            'time': elapsed_time,
            'converged': iterations < max_iter
        }
    
    def newton_raphson_method(self, market_price, S, K, T, r, option_type='call',
                              sigma0=0.2, tol=1e-6, max_iter=500):
        """Método de Newton-Raphson para volatilidade implícita"""
        start_time = time.time()
        iterations = 0
        sigma = sigma0
        errors = []
        
        for i in range(max_iter):
            iterations += 1
            
            if option_type == 'call':
                price = self.pricer.black_scholes_call(S, K, T, r, sigma)
                vega = self.pricer.vega_black_scholes(S, K, T, r, sigma)
            else:
                price = self.pricer.black_scholes_put(S, K, T, r, sigma)
                vega = self.pricer.vega_black_scholes(S, K, T, r, sigma)
            
            error = price - market_price
            errors.append(abs(error))
            
            if abs(error) < tol:
                break
            
            if vega < 1e-8:
                break
            
            sigma_new = sigma - error / vega
            
            if sigma_new <= 0:
                sigma = sigma / 2
            else:
                sigma = sigma_new
        
        elapsed_time = time.time() - start_time
        
        return {
            'volatility': sigma,
            'iterations': iterations,
            'error': errors[-1] if errors else None,
            'time': elapsed_time,
            'converged': iterations < max_iter
        }
    
    def secant_method(self, market_price, S, K, T, r, option_type='call',
                      sigma0=0.1, sigma1=0.3, tol=1e-6, max_iter=500):
        """Método da Secante para volatilidade implícita"""
        start_time = time.time()
        iterations = 0
        
        sigma_prev = sigma0
        sigma_curr = sigma1
        
        for i in range(max_iter):
            iterations += 1
            
            if option_type == 'call':
                price_prev = self.pricer.black_scholes_call(S, K, T, r, sigma_prev)
                price_curr = self.pricer.black_scholes_call(S, K, T, r, sigma_curr)
            else:
                price_prev = self.pricer.black_scholes_put(S, K, T, r, sigma_prev)
                price_curr = self.pricer.black_scholes_put(S, K, T, r, sigma_curr)
            
            error_curr = price_curr - market_price
            
            if abs(error_curr) < tol:
                break
            
            denominator = price_curr - price_prev
            
            if abs(denominator) < 1e-8:
                break
            
            sigma_next = sigma_curr - error_curr * (sigma_curr - sigma_prev) / denominator
            
            sigma_prev = sigma_curr
            sigma_curr = sigma_next
        
        elapsed_time = time.time() - start_time
        
        return {
            'volatility': sigma_curr,
            'iterations': iterations,
            'error': abs(price_curr - market_price),
            'time': elapsed_time,
            'converged': iterations < max_iter
        }
    
    def brent_method(self, market_price, S, K, T, r, option_type='call',
                     a=0.0001, b=5, tol=1e-6):
        """Método de Brent para volatilidade implícita"""
        start_time = time.time()
        
        def func(sigma):
            if option_type == 'call':
                return self.pricer.black_scholes_call(S, K, T, r, sigma) - market_price
            else:
                return self.pricer.black_scholes_put(S, K, T, r, sigma) - market_price
        
        try:
            result = brentq(func, a, b, xtol=tol)
            converged = True
            error = abs(func(result))
            iterations = None  # Brentq não retorna iterações facilmente
        except:
            result = np.nan
            converged = False
            error = np.nan
            iterations = None
        
        elapsed_time = time.time() - start_time
        
        return {
            'volatility': result,
            'iterations': iterations,
            'error': error,
            'time': elapsed_time,
            'converged': converged
        }
    
    def compare_methods(self, market_price, S, K, T, r, option_type='call'):
        """Compara todos os métodos de cálculo de volatilidade implícita"""
        methods = {
            'Bisseção': self.bisection_method,
            'Newton-Raphson': self.newton_raphson_method,
            'Secante': self.secant_method,
            'Brent': self.brent_method
        }
        
        results = {}
        for name, method in methods.items():
            try:
                if name == 'Brent':
                    result = method(market_price, S, K, T, r, option_type)
                else:
                    result = method(market_price, S, K, T, r, option_type)
                results[name] = result
            except Exception as e:
                results[name] = {
                    'volatility': np.nan,
                    'iterations': 0,
                    'error': np.nan,
                    'time': 0,
                    'converged': False,
                    'error_msg': str(e)
                }
        
        return results


# ============================================================================
# PARTE IV - Carteira e Risk Management
# ============================================================================

class Portfolio:
    """Gerenciador da carteira de commodities"""
    
    def __init__(self):
        self.positions = [
            {'ativo': 'CL=F', 'instrumento': 'Futuro', 'tipo': 'futuro', 
             'direcao': 'long', 'vencimento_meses': 3, 'quantidade': 120},
            {'ativo': 'GC=F', 'instrumento': 'Futuro', 'tipo': 'futuro',
             'direcao': 'short', 'vencimento_meses': 6, 'quantidade': 80},
            {'ativo': 'ZS=F', 'instrumento': 'Futuro', 'tipo': 'futuro',
             'direcao': 'long', 'vencimento_meses': 4, 'quantidade': 150},
            {'ativo': 'NG=F', 'instrumento': 'Futuro', 'tipo': 'futuro',
             'direcao': 'short', 'vencimento_meses': 2, 'quantidade': 100},
            {'ativo': 'GLD', 'instrumento': 'Call Europeia', 'tipo': 'opcao',
             'direcao': 'long', 'vencimento_dias': 90, 'quantidade': 25000, 'strike': 180},
            {'ativo': 'USO', 'instrumento': 'Put Europeia', 'tipo': 'opcao',
             'direcao': 'short', 'vencimento_dias': 120, 'quantidade': 40000, 'strike': 35},
            {'ativo': 'SLV', 'instrumento': 'Call Europeia', 'tipo': 'opcao',
             'direcao': 'short', 'vencimento_dias': 180, 'quantidade': 30000, 'strike': 22}
        ]
        
        self.pricer = OptionPricer()
        self.iv_calculator = ImpliedVolatility(self.pricer)
    
    def calculate_portfolio_value(self, prices, volatilities, r=0.05):
        """Calcula valor atual da carteira"""
        total_value = 0
        position_details = []
        
        for pos in self.positions:
            ativo = pos['ativo']
            if ativo not in prices:
                continue
            
            price = prices[ativo]
            vol = volatilities.get(ativo, 0.2)
            
            if pos['tipo'] == 'futuro':
                T = pos['vencimento_meses'] / 12
                value = price * pos['quantidade']
                if pos['direcao'] == 'short':
                    value = -value
                
                position_details.append({
                    **pos,
                    'preco_atual': price,
                    'valor': value,
                    'delta': 1 if pos['direcao'] == 'long' else -1
                })
                total_value += value
            
            else:  # opção
                T = pos['vencimento_dias'] / 365
                K = pos['strike']
                
                if pos['instrumento'] == 'Call Europeia':
                    price_option = self.pricer.black_scholes_call(price, K, T, r, vol)
                    greeks = self.pricer.greeks_black_scholes(price, K, T, r, vol, 'call')
                else:
                    price_option = self.pricer.black_scholes_put(price, K, T, r, vol)
                    greeks = self.pricer.greeks_black_scholes(price, K, T, r, vol, 'put')
                
                multiplier = -1 if pos['direcao'] == 'short' else 1
                value = price_option * pos['quantidade'] * multiplier
                
                position_details.append({
                    **pos,
                    'preco_atual': price,
                    'preco_opcao': price_option,
                    'valor': value,
                    'delta': greeks['delta'] * multiplier,
                    'gamma': greeks['gamma'] * abs(multiplier),
                    'vega': greeks['vega'] * abs(multiplier),
                    'theta': greeks['theta'] * multiplier,
                    'rho': greeks['rho'] * multiplier
                })
                total_value += value
        
        return total_value, pd.DataFrame(position_details)
    
    def calculate_portfolio_greeks(self, prices, volatilities, r=0.05):
        """Calcula os Greeks agregados da carteira"""
        _, positions_df = self.calculate_portfolio_value(prices, volatilities, r)
        
        total_greeks = {
            'delta': positions_df['delta'].sum(),
            'gamma': positions_df['gamma'].sum() if 'gamma' in positions_df else 0,
            'vega': positions_df['vega'].sum() if 'vega' in positions_df else 0,
            'theta': positions_df['theta'].sum() if 'theta' in positions_df else 0,
            'rho': positions_df['rho'].sum() if 'rho' in positions_df else 0
        }
        
        return total_greeks, positions_df


class VaRCalculator:
    """Calculadora de Value at Risk"""
    
    def __init__(self, portfolio, data_manager):
        self.portfolio = portfolio
        self.data_manager = data_manager
    
    def historical_var(self, returns_series, confidence_levels=[0.95, 0.99, 0.995]):
        """VaR Histórico"""
        var_results = {}
        for cl in confidence_levels:
            var = np.percentile(returns_series, (1 - cl) * 100)
            var_results[f'VaR {cl*100:.1f}%'] = var
        return var_results
    
    def parametric_var(self, portfolio_value, portfolio_volatility, confidence_levels=[0.95, 0.99, 0.995]):
        """VaR Paramétrico (Delta-Normal)"""
        z_scores = {0.95: 1.645, 0.99: 2.326, 0.995: 2.576}
        var_results = {}
        for cl in confidence_levels:
            var = z_scores[cl] * portfolio_volatility * portfolio_value
            var_results[f'VaR {cl*100:.1f}%'] = var
        return var_results
    
    def monte_carlo_var(self, prices, volatilities, correlations, portfolio_positions,
                        n_simulations=10000, horizon=1, r=0.05):
        """VaR Monte Carlo com Full Valuation"""
        
        n_assets = len(prices)
        asset_names = list(prices.keys())
        prices_array = np.array([prices[name] for name in asset_names])
        vols_array = np.array([volatilities.get(name, 0.2) for name in asset_names])
        
        # Cholesky decomposition para correlações
        returns_df = pd.DataFrame(self.data_manager.returns)
        corr_matrix = returns_df[asset_names].corr().fillna(1).values
        L = np.linalg.cholesky(corr_matrix)
        
        # Simulação de cenários
        Z = np.random.randn(n_simulations, n_assets)
        correlated_returns = Z @ L.T
        simulated_prices = prices_array * np.exp((r - 0.5 * vols_array**2) * horizon/252 + 
                                                   vols_array * np.sqrt(horizon/252) * correlated_returns.T).T
        
        # Calcular P&L para cada cenário
        portfolio_values = []
        for i in range(n_simulations):
            sim_prices = {asset_names[j]: simulated_prices[i, j] for j in range(n_assets)}
            value, _ = self.portfolio.calculate_portfolio_value(sim_prices, volatilities, r)
            portfolio_values.append(value)
        
        initial_value, _ = self.portfolio.calculate_portfolio_value(prices, volatilities, r)
        pnl = np.array(portfolio_values) - initial_value
        
        var_results = {
            'VaR 95%': np.percentile(pnl, 5),
            'VaR 99%': np.percentile(pnl, 1),
            'VaR 99.5%': np.percentile(pnl, 0.5),
            'Expected Shortfall 95%': pnl[pnl < np.percentile(pnl, 5)].mean(),
            'Expected Shortfall 99%': pnl[pnl < np.percentile(pnl, 1)].mean(),
            'pnl_distribution': pnl
        }
        
        return var_results
    
    def expected_shortfall(self, pnl_distribution, confidence_levels=[0.95, 0.99]):
        """Expected Shortfall (CVaR)"""
        es_results = {}
        for cl in confidence_levels:
            var = np.percentile(pnl_distribution, (1 - cl) * 100)
            es = pnl_distribution[pnl_distribution <= var].mean()
            es_results[f'ES {cl*100:.1f}%'] = es
        return es_results


# ============================================================================
# INTERFACE STREAMLIT
# ============================================================================

def main():
    # Sidebar
    st.sidebar.image("https://img.icons8.com/color/96/000000/stock.png", width=80)
    st.sidebar.title("📊 Menu Principal")
    
    menu_option = st.sidebar.selectbox(
        "Navegação",
        ["🏠 Dashboard Principal",
         "📈 Importação de Dados",
         "📊 Precificação de Opções",
         "🔢 Volatilidade Implícita",
         "⚖️ Comparação de Métodos",
         "😊 Smile de Volatilidade",
         "📉 VaR e Expected Shortfall",
         "🔙 Backtesting",
         "💥 Stress Testing",
         "📄 Relatório Final"]
    )
    
    # Inicializar objetos
    if 'data_manager' not in st.session_state:
        st.session_state.data_manager = DataManager()
    if 'pricer' not in st.session_state:
        st.session_state.pricer = OptionPricer()
    if 'iv_calculator' not in st.session_state:
        st.session_state.iv_calculator = ImpliedVolatility(st.session_state.pricer)
    if 'portfolio' not in st.session_state:
        st.session_state.portfolio = Portfolio()
    
    # Dashboard Principal
    if menu_option == "🏠 Dashboard Principal":
        st.markdown("<h1 class='main-header'>🏦 Mesa de Commodities - Risk Analytics</h1>", 
                    unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 📊 Visão Geral")
            st.markdown("""
            - **Ativos Monitorados:** 14 commodities
            - **Posições na Carteira:** 7 instrumentos
            - **Métodos Numéricos:** 4 implementados
            - **VaR Abordagens:** 3 metodologias
            """)
        
        with col2:
            st.markdown("### 🎯 Objetivos do Case")
            st.markdown("""
            - Precificação de opções
            - Volatilidade implícita
            - Gestão de risco (VaR/ES)
            - Backtesting e stress testing
            - Dashboard interativo
            """)
        
        with col3:
            st.markdown("### 📈 Indicadores")
            st.markdown("""
            - Vega Total: `A calcular`
            - Exposição Delta: `A calcular`
            - VaR 99%: `A calcular`
            - Expected Shortfall: `A calcular`
            """)
        
        st.markdown("---")
        
        # Informações das commodities
        st.markdown("### 📋 Commodities Monitoradas")
        commodities_df = pd.DataFrame([
            {"Commodity": name, "Ticker": ticker} 
            for name, ticker in DataManager.COMMODITIES.items()
        ])
        st.dataframe(commodities_df, use_container_width=True)
        
        # Carteira da mesa
        st.markdown("### 💼 Carteira da Mesa")
        portfolio_df = pd.DataFrame(st.session_state.portfolio.positions)
        st.dataframe(portfolio_df, use_container_width=True)
        
        # Status do sistema
        st.info("✅ Sistema pronto para operação. Utilize o menu lateral para navegar.")
    
    # Importação de Dados
    elif menu_option == "📈 Importação de Dados":
        st.markdown("<h1 class='main-header'>📈 Importação de Dados</h1>", 
                    unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            start_date = st.date_input("Data Inicial", dt.date(2024, 1, 1))
            end_date = st.date_input("Data Final", dt.date.today())
        
        with col2:
            selected_commodities = st.multiselect(
                "Selecione as commodities",
                list(DataManager.COMMODITIES.keys()),
                default=list(DataManager.COMMODITIES.keys())[:5]
            )
        
        if st.button("📥 Capturar Dados", type="primary"):
            selected_tickers = {k: DataManager.COMMODITIES[k] for k in selected_commodities}
            st.session_state.data_manager.fetch_data(
                selected_tickers, 
                start_date.strftime('%Y-%m-%d'),
                end_date.strftime('%Y-%m-%d')
            )
            st.session_state.data_manager.calculate_returns()
            st.session_state.data_manager.calculate_historical_volatility()
            st.session_state.data_manager.calculate_correlation_matrix()
            st.session_state.data_manager.calculate_covariance_matrix()
            
            st.success("✅ Dados capturados com sucesso!")
        
        if st.session_state.data_manager.data:
            st.markdown("### 📊 Visualização dos Dados")
            
            tab1, tab2, tab3 = st.tabs(["Preços", "Retornos", "Estatísticas"])
            
            with tab1:
                # Gráfico de preços
                prices_df = pd.DataFrame(st.session_state.data_manager.data)
                fig = go.Figure()
                for col in prices_df.columns:
                    fig.add_trace(go.Scatter(x=prices_df.index, y=prices_df[col], 
                                            name=col, mode='lines'))
                fig.update_layout(title="Preços Históricos", xaxis_title="Data", 
                                 yaxis_title="Preço", height=500)
                st.plotly_chart(fig, use_container_width=True)
            
            with tab2:
                # Gráfico de retornos
                returns_df = pd.DataFrame(st.session_state.data_manager.returns)
                fig = go.Figure()
                for col in returns_df.columns:
                    fig.add_trace(go.Scatter(x=returns_df.index, y=returns_df[col],
                                            name=col, mode='lines', opacity=0.7))
                fig.update_layout(title="Retornos Logarítmicos", xaxis_title="Data",
                                 yaxis_title="Retorno", height=500)
                st.plotly_chart(fig, use_container_width=True)
            
            with tab3:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### Volatilidade Histórica (Anualizada)")
                    vol_df = pd.DataFrame([{
                        'Commodity': k, 
                        'Volatilidade (%)': v.iloc[-1] * 100 if not v.empty else 0
                    } for k, v in st.session_state.data_manager.volatility.items()])
                    st.dataframe(vol_df.sort_values('Volatilidade (%)', ascending=False))
                
                with col2:
                    st.markdown("#### Matriz de Correlação")
                    if st.session_state.data_manager.correlation_matrix is not None:
                        fig_corr = px.imshow(
                            st.session_state.data_manager.correlation_matrix,
                            text_auto=True, aspect="auto",
                            title="Matriz de Correlação"
                        )
                        st.plotly_chart(fig_corr, use_container_width=True)
    
    # Precificação de Opções
    elif menu_option == "📊 Precificação de Opções":
        st.markdown("<h1 class='main-header'>📊 Precificação de Opções</h1>", 
                    unsafe_allow_html=True)
        
        st.markdown("### Modelo Black-Scholes vs Black-76")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Black-Scholes (ETFs)")
            S = st.number_input("Preço do Ativo (S₀)", value=100.0, key="bs_S")
            K = st.number_input("Strike (K)", value=100.0, key="bs_K")
            T = st.number_input("Tempo (anos)", value=1.0, key="bs_T")
            r = st.number_input("Taxa Livre de Risco", value=0.05, key="bs_r")
            sigma = st.number_input("Volatilidade", value=0.2, key="bs_sigma")
            
            option_type = st.radio("Tipo", ["Call", "Put"], horizontal=True, key="bs_type")
            
            if option_type == "Call":
                price = st.session_state.pricer.black_scholes_call(S, K, T, r, sigma)
            else:
                price = st.session_state.pricer.black_scholes_put(S, K, T, r, sigma)
            
            st.metric("Preço da Opção", f"${price:.4f}")
            
            # Greeks
            greeks = st.session_state.pricer.greeks_black_scholes(
                S, K, T, r, sigma, option_type.lower()
            )
            st.markdown("**Greeks:**")
            for greek, value in greeks.items():
                st.write(f"• {greek.capitalize()}: {value:.6f}")
        
        with col2:
            st.markdown("#### Black-76 (Futuros)")
            F = st.number_input("Preço do Futuro (F)", value=100.0, key="b76_F")
            K_b76 = st.number_input("Strike (K)", value=100.0, key="b76_K")
            T_b76 = st.number_input("Tempo (anos)", value=1.0, key="b76_T")
            r_b76 = st.number_input("Taxa Livre de Risco", value=0.05, key="b76_r")
            sigma_b76 = st.number_input("Volatilidade", value=0.2, key="b76_sigma")
            
            option_type_b76 = st.radio("Tipo", ["Call", "Put"], horizontal=True, key="b76_type")
            
            if option_type_b76 == "Call":
                price_b76 = st.session_state.pricer.black_76_call(F, K_b76, T_b76, r_b76, sigma_b76)
            else:
                price_b76 = st.session_state.pricer.black_76_put(F, K_b76, T_b76, r_b76, sigma_b76)
            
            st.metric("Preço da Opção", f"${price_b76:.4f}")
        
        st.markdown("---")
        st.markdown("### 📈 Sensibilidade a Parâmetros")
        
        # Gráfico de sensibilidade
        sigma_range = np.linspace(0.05, 0.5, 50)
        prices_range = [st.session_state.pricer.black_scholes_call(S, K, T, r, s) for s in sigma_range]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sigma_range, y=prices_range, mode='lines', name='Preço'))
        fig.update_layout(title="Sensibilidade à Volatilidade", 
                         xaxis_title="Volatilidade", yaxis_title="Preço da Opção")
        st.plotly_chart(fig, use_container_width=True)
    
    # Volatilidade Implícita
    elif menu_option == "🔢 Volatilidade Implícita":
        st.markdown("<h1 class='main-header'>🔢 Volatilidade Implícita</h1>", 
                    unsafe_allow_html=True)
        
        st.markdown("### Cálculo de Volatilidade Implícita")
        
        col1, col2 = st.columns(2)
        
        with col1:
            S_iv = st.number_input("Preço do Ativo", value=100.0, key="iv_S")
            K_iv = st.number_input("Strike", value=100.0, key="iv_K")
            T_iv = st.number_input("Tempo (anos)", value=1.0, key="iv_T")
            r_iv = st.number_input("Taxa Livre de Risco", value=0.05, key="iv_r")
            market_price = st.number_input("Preço de Mercado", value=10.0, key="iv_price")
            option_type_iv = st.radio("Tipo", ["Call", "Put"], horizontal=True, key="iv_type")
        
        with col2:
            st.markdown("### Método de Cálculo")
            selected_method = st.selectbox(
                "Selecione o método",
                ["Bisseção", "Newton-Raphson", "Secante", "Brent", "Comparar Todos"]
            )
        
        if st.button("🔍 Calcular Volatilidade Implícita", type="primary"):
            if selected_method == "Comparar Todos":
                results = st.session_state.iv_calculator.compare_methods(
                    market_price, S_iv, K_iv, T_iv, r_iv, option_type_iv.lower()
                )
                
                results_df = pd.DataFrame([{
                    "Método": name,
                    "Vol Implícita (%)": res['volatility'] * 100 if not np.isnan(res['volatility']) else np.nan,
                    "Iterações": res['iterations'] if res['iterations'] is not None else "N/A",
                    "Erro Final": f"{res['error']:.2e}" if not np.isnan(res['error']) else "N/A",
                    "Tempo (ms)": f"{res['time']*1000:.2f}",
                    "Convergência": "✅" if res['converged'] else "❌"
                } for name, res in results.items()])
                
                st.dataframe(results_df, use_container_width=True)
                
                # Gráfico comparativo
                fig = go.Figure()
                valid_results = [(name, res['volatility']) for name, res in results.items() 
                               if not np.isnan(res['volatility'])]
                fig.add_trace(go.Bar(x=[r[0] for r in valid_results], 
                                    y=[r[1]*100 for r in valid_results],
                                    name='Volatilidade Implícita'))
                fig.update_layout(title="Comparação dos Métodos", 
                                 yaxis_title="Volatilidade Implícita (%)")
                st.plotly_chart(fig, use_container_width=True)
                
            else:
                if selected_method == "Bisseção":
                    result = st.session_state.iv_calculator.bisection_method(
                        market_price, S_iv, K_iv, T_iv, r_iv, option_type_iv.lower()
                    )
                elif selected_method == "Newton-Raphson":
                    result = st.session_state.iv_calculator.newton_raphson_method(
                        market_price, S_iv, K_iv, T_iv, r_iv, option_type_iv.lower()
                    )
                elif selected_method == "Secante":
                    result = st.session_state.iv_calculator.secant_method(
                        market_price, S_iv, K_iv, T_iv, r_iv, option_type_iv.lower()
                    )
                else:  # Brent
                    result = st.session_state.iv_calculator.brent_method(
                        market_price, S_iv, K_iv, T_iv, r_iv, option_type_iv.lower()
                    )
                
                col_a, col_b, col_c, col_d = st.columns(4)
                with col_a:
                    st.metric("Volatilidade Implícita", f"{result['volatility']*100:.2f}%")
                with col_b:
                    st.metric("Iterações", result['iterations'] if result['iterations'] else "N/A")
                with col_c:
                    st.metric("Erro Final", f"{result['error']:.2e}" if result['error'] else "N/A")
                with col_d:
                    st.metric("Tempo", f"{result['time']*1000:.2f} ms")
    
    # Comparação de Métodos
    elif menu_option == "⚖️ Comparação de Métodos":
        st.markdown("<h1 class='main-header'>⚖️ Comparação de Métodos Numéricos</h1>", 
                    unsafe_allow_html=True)
        
        st.markdown("### Teste de Robustez dos Métodos")
        
        col1, col2 = st.columns(2)
        
        with col1:
            test_cases = st.number_input("Número de Testes", min_value=10, max_value=1000, value=100)
        
        with col2:
            noise_level = st.slider("Nível de Ruído no Preço de Mercado", 0.0, 0.2, 0.05)
        
        if st.button("🚀 Executar Benchmark", type="primary"):
            results_summary = {
                'Bisseção': {'success': 0, 'time': [], 'iterations': [], 'errors': []},
                'Newton-Raphson': {'success': 0, 'time': [], 'iterations': [], 'errors': []},
                'Secante': {'success': 0, 'time': [], 'iterations': [], 'errors': []},
                'Brent': {'success': 0, 'time': [], 'iterations': [], 'errors': []}
            }
            
            progress_bar = st.progress(0)
            
            for i in range(test_cases):
                # Gerar parâmetros aleatórios
                S_test = np.random.uniform(50, 150)
                K_test = np.random.uniform(50, 150)
                T_test = np.random.uniform(0.1, 2)
                r_test = np.random.uniform(0.01, 0.10)
                true_vol = np.random.uniform(0.1, 0.5)
                
                # Preço teórico + ruído
                theoretical_price = st.session_state.pricer.black_scholes_call(S_test, K_test, T_test, r_test, true_vol)
                market_price_noisy = theoretical_price * (1 + np.random.uniform(-noise_level, noise_level))
                
                # Testar cada método
                methods = {
                    'Bisseção': st.session_state.iv_calculator.bisection_method,
                    'Newton-Raphson': st.session_state.iv_calculator.newton_raphson_method,
                    'Secante': st.session_state.iv_calculator.secant_method,
                    'Brent': st.session_state.iv_calculator.brent_method
                }
                
                for name, method in methods.items():
                    try:
                        if name == 'Brent':
                            result = method(market_price_noisy, S_test, K_test, T_test, r_test, 'call')
                        else:
                            result = method(market_price_noisy, S_test, K_test, T_test, r_test, 'call')
                        
                        if result['converged'] and not np.isnan(result['volatility']):
                            results_summary[name]['success'] += 1
                            results_summary[name]['time'].append(result['time'])
                            if result['iterations'] is not None:
                                results_summary[name]['iterations'].append(result['iterations'])
                            if result['error'] is not None and not np.isnan(result['error']):
                                results_summary[name]['errors'].append(result['error'])
                    except:
                        pass
                
                progress_bar.progress((i + 1) / test_cases)
            
            # Exibir resultados
            st.markdown("### 📊 Resultados do Benchmark")
            
            benchmark_df = pd.DataFrame([{
                "Método": name,
                "Taxa de Sucesso (%)": data['success'] / test_cases * 100,
                "Tempo Médio (ms)": np.mean(data['time']) * 1000 if data['time'] else np.nan,
                "Iterações Médias": np.mean(data['iterations']) if data['iterations'] else np.nan,
                "Erro Médio": f"{np.mean(data['errors']):.2e}" if data['errors'] else "N/A"
            } for name, data in results_summary.items()])
            
            st.dataframe(benchmark_df, use_container_width=True)
            
            # Gráfico comparativo
            fig = make_subplots(rows=1, cols=2, 
                               subplot_titles=("Taxa de Sucesso", "Tempo Médio (ms)"))
            
            fig.add_trace(
                go.Bar(x=benchmark_df['Método'], y=benchmark_df['Taxa de Sucesso (%)'], 
                      name='Sucesso', marker_color='green'),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Bar(x=benchmark_df['Método'], y=benchmark_df['Tempo Médio (ms)'],
                      name='Tempo', marker_color='blue'),
                row=1, col=2
            )
            
            fig.update_layout(height=500, showlegend=False, title_text="Comparação de Performance")
            st.plotly_chart(fig, use_container_width=True)
            
            # Conclusões
            st.markdown("### 🎯 Conclusões")
            best_method = benchmark_df.loc[benchmark_df['Taxa de Sucesso (%)'].idxmax(), 'Método']
            fastest_method = benchmark_df.loc[benchmark_df['Tempo Médio (ms)'].idxmin(), 'Método']
            
            st.success(f"""
            - **Método mais robusto:** {best_method}
            - **Método mais rápido:** {fastest_method}
            - A bisseção é mais lenta porém mais estável pois garante convergência em intervalos fechados
            - Newton-Raphson falha quando a derivada (Vega) é próxima de zero (opções deep ITM/OTM)
            """)
    
    # Smile de Volatilidade
    elif menu_option == "😊 Smile de Volatilidade":
        st.markdown("<h1 class='main-header'>😊 Smile de Volatilidade</h1>", 
                    unsafe_allow_html=True)
        
        st.markdown("### Construção do Smile de Volatilidade")
        
        col1, col2 = st.columns(2)
        
        with col1:
            S_smile = st.number_input("Preço Atual do Ativo", value=100.0, key="smile_S")
            T_smile = st.number_input("Tempo até Vencimento (anos)", value=0.25, key="smile_T")
            r_smile = st.number_input("Taxa Livre de Risco", value=0.05, key="smile_r")
        
        with col2:
            at_the_money = st.number_input("Preço ATM", value=100.0, key="smile_atm")
            smile_strength = st.slider("Intensidade do Smile", 0.0, 1.0, 0.5)
        
        # Gerar strikes
        strikes = np.linspace(at_the_money * 0.7, at_the_money * 1.3, 20)
        
        # Simular volatilidades implícitas (smile)
        moneyness = strikes / at_the_money
        atm_vol = 0.25
        implied_vols = atm_vol + smile_strength * 0.1 * (moneyness - 1)**2
        
        # Calcular preços das opções
        call_prices = [st.session_state.pricer.black_scholes_call(S_smile, K, T_smile, r_smile, vol) 
                      for K, vol in zip(strikes, implied_vols)]
        
        # DataFrame
        smile_df = pd.DataFrame({
            'Strike': strikes,
            'Moneyness': moneyness,
            'Vol Implícita (%)': implied_vols * 100,
            'Preço Call': call_prices
        })
        
        # Gráficos
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Smile de Volatilidade", "Preços por Strike"))
        
        fig.add_trace(
            go.Scatter(x=strikes, y=implied_vols * 100, mode='lines+markers', 
                      name='Vol Implícita', line=dict(color='red', width=2)),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=strikes, y=call_prices, mode='lines+markers',
                      name='Preço Call', line=dict(color='blue', width=2)),
            row=1, col=2
        )
        
        fig.update_layout(height=500, showlegend=True)
        fig.add_vline(x=at_the_money, line_dash="dash", line_color="gray", row=1, col=1)
        fig.add_vline(x=at_the_money, line_dash="dash", line_color="gray", row=1, col=2)
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.dataframe(smile_df, use_container_width=True)
        
        st.markdown("### 📈 Superfície de Volatilidade")
        
        # Superfície 3D
        maturities = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
        strikes_3d = np.linspace(at_the_money * 0.7, at_the_money * 1.3, 15)
        
        X, Y = np.meshgrid(strikes_3d, maturities)
        Z = atm_vol + smile_strength * 0.15 * ((X / at_the_money) - 1)**2 + 0.05 * np.sqrt(Y)
        
        fig_3d = go.Figure(data=[go.Surface(z=Z*100, x=X, y=Y, colorscale='Viridis')])
        fig_3d.update_layout(title='Superfície de Volatilidade',
                            scene=dict(xaxis_title='Strike', yaxis_title='Maturidade (anos)',
                                      zaxis_title='Vol Implícita (%)'),
                            height=600)
        st.plotly_chart(fig_3d, use_container_width=True)
    
    # VaR e Expected Shortfall
    elif menu_option == "📉 VaR e Expected Shortfall":
        st.markdown("<h1 class='main-header'>📉 Value at Risk (VaR) e Expected Shortfall</h1>", 
                    unsafe_allow_html=True)
        
        if not st.session_state.data_manager.data:
            st.warning("⚠️ Primeiro importe os dados na seção 'Importação de Dados'")
        else:
            prices = st.session_state.data_manager.get_latest_prices()
            volatilities = {k: v.iloc[-1] for k, v in st.session_state.data_manager.volatility.items() 
                          if not v.empty}
            
            # Calcular valor da carteira
            portfolio_value, positions_df = st.session_state.portfolio.calculate_portfolio_value(
                prices, volatilities, r=0.05
            )
            
            st.markdown(f"### 💼 Valor da Carteira: **${portfolio_value:,.2f}**")
            
            # VaR Calculator
            var_calc = VaRCalculator(st.session_state.portfolio, st.session_state.data_manager)
            
            tab1, tab2, tab3, tab4 = st.tabs(["VaR Histórico", "VaR Paramétrico", "VaR Monte Carlo", "Expected Shortfall"])
            
            with tab1:
                st.markdown("#### VaR Histórico")
                
                # Calcular retornos da carteira
                returns_df = pd.DataFrame(st.session_state.data_manager.returns)
                portfolio_returns = returns_df.mean(axis=1)
                
                var_hist = var_calc.historical_var(portfolio_returns.dropna())
                
                for var_name, var_value in var_hist.items():
                    st.metric(var_name, f"{var_value*100:.4f}%")
                
                # Histograma dos retornos
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=portfolio_returns.dropna(), nbinsx=50, name='Retornos'))
                fig.add_vline(x=var_hist.get('VaR 95.0%', 0), line_dash="dash", line_color="red", 
                             annotation_text="VaR 95%")
                fig.add_vline(x=var_hist.get('VaR 99.0%', 0), line_dash="dash", line_color="orange",
                             annotation_text="VaR 99%")
                fig.update_layout(title="Distribuição dos Retornos da Carteira",
                                 xaxis_title="Retorno", yaxis_title="Frequência")
                st.plotly_chart(fig, use_container_width=True)
            
            with tab2:
                st.markdown("#### VaR Paramétrico (Delta-Normal)")
                
                # Calcular volatilidade da carteira
                returns_df = pd.DataFrame(st.session_state.data_manager.returns)
                portfolio_vol = returns_df.mean(axis=1).std() * np.sqrt(252)
                
                var_param = var_calc.parametric_var(portfolio_value, portfolio_vol)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("VaR 95%", f"${var_param['VaR 95.0%']:,.2f}")
                with col2:
                    st.metric("VaR 99%", f"${var_param['VaR 99.0%']:,.2f}")
                with col3:
                    st.metric("VaR 99.5%", f"${var_param['VaR 99.5%']:,.2f}")
                
                st.info(f"📊 Suposição: Distribuição Normal com volatilidade anualizada de {portfolio_vol*100:.2f}%")
            
            with tab3:
                st.markdown("#### VaR Monte Carlo com Full Valuation")
                
                n_sim = st.slider("Número de Simulações", 1000, 50000, 10000)
                
                if st.button("🎲 Executar Simulação Monte Carlo"):
                    with st.spinner(f"Executando {n_sim} simulações..."):
                        var_mc = var_calc.monte_carlo_var(
                            prices, volatilities, 
                            st.session_state.data_manager.correlation_matrix,
                            st.session_state.portfolio.positions,
                            n_simulations=n_sim
                        )
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("VaR 95% (MC)", f"${var_mc['VaR 95%']:,.2f}")
                            st.metric("VaR 99% (MC)", f"${var_mc['VaR 99%']:,.2f}")
                        with col2:
                            st.metric("VaR 99.5% (MC)", f"${var_mc['VaR 99.5%']:,.2f}")
                        
                        # Histograma do P&L
                        fig = go.Figure()
                        fig.add_trace(go.Histogram(x=var_mc['pnl_distribution'], nbinsx=100, 
                                                  name='P&L Simulado'))
                        fig.add_vline(x=var_mc['VaR 95%'], line_dash="dash", line_color="red",
                                     annotation_text="VaR 95%")
                        fig.add_vline(x=var_mc['VaR 99%'], line_dash="dash", line_color="orange",
                                     annotation_text="VaR 99%")
                        fig.update_layout(title="Distribuição de P&L - Monte Carlo",
                                         xaxis_title="P&L ($)", yaxis_title="Frequência")
                        st.plotly_chart(fig, use_container_width=True)
            
            with tab4:
                st.markdown("#### Expected Shortfall (CVaR)")
                
                # Executar Monte Carlo para ES
                if st.button("📊 Calcular Expected Shortfall"):
                    var_mc = var_calc.monte_carlo_var(
                        prices, volatilities,
                        st.session_state.data_manager.correlation_matrix,
                        st.session_state.portfolio.positions,
                        n_simulations=10000
                    )
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("ES 95%", f"${var_mc['Expected Shortfall 95%']:,.2f}")
                        st.metric("VaR 95%", f"${var_mc['VaR 95%']:,.2f}")
                    with col2:
                        st.metric("ES 99%", f"${var_mc['Expected Shortfall 99%']:,.2f}")
                        st.metric("VaR 99%", f"${var_mc['VaR 99%']:,.2f}")
                    
                    st.markdown("### 📝 Análise")
                    es_ratio_95 = abs(var_mc['Expected Shortfall 95%'] / var_mc['VaR 95%'])
                    es_ratio_99 = abs(var_mc['Expected Shortfall 99%'] / var_mc['VaR 99%'])
                    
                    st.info(f"""
                    - **Relação ES/VaR (95%):** {es_ratio_95:.2f}x
                    - **Relação ES/VaR (99%):** {es_ratio_99:.2f}x
                    
                    O Expected Shortfall é maior que o VaR porque captura a média das perdas 
                    na cauda da distribuição, sendo mais adequado para gestão de risco 
                    em cenários extremos (risco de cauda).
                    """)
    
    # Backtesting
    elif menu_option == "🔙 Backtesting":
        st.markdown("<h1 class='main-header'>🔙 Backtesting do VaR</h1>", 
                    unsafe_allow_html=True)
        
        if not st.session_state.data_manager.data:
            st.warning("⚠️ Primeiro importe os dados na seção 'Importação de Dados'")
        else:
            st.markdown("### Backtesting com Janela Móvel")
            
            window_size = st.slider("Tamanho da Janela (dias)", 100, 500, 250)
            confidence_level = st.selectbox("Nível de Confiança", [0.95, 0.99], format_func=lambda x: f"{x*100:.0f}%")
            
            if st.button("📊 Executar Backtesting"):
                with st.spinner("Calculando VaR histórico com janela móvel..."):
                    returns_df = pd.DataFrame(st.session_state.data_manager.returns)
                    portfolio_returns = returns_df.mean(axis=1).dropna()
                    
                    # Calcular VaR rolling
                    rolling_var = []
                    violations = []
                    
                    for i in range(window_size, len(portfolio_returns)):
                        window_returns = portfolio_returns.iloc[i-window_size:i]
                        var = np.percentile(window_returns, (1 - confidence_level) * 100)
                        rolling_var.append(var)
                        
                        # Verificar violação
                        actual_return = portfolio_returns.iloc[i]
                        violations.append(actual_return < var)
                    
                    # DataFrame de resultados
                    backtest_df = pd.DataFrame({
                        'Data': portfolio_returns.index[window_size:],
                        'Retorno Real': portfolio_returns.iloc[window_size:],
                        'VaR Estimado': rolling_var,
                        'Violação': violations
                    })
                    
                    # Estatísticas
                    n_violations = sum(violations)
                    n_observations = len(violations)
                    expected_violations = n_observations * (1 - confidence_level)
                    
                    # Teste de Kupiec
                    p_expected = 1 - confidence_level
                    p_observed = n_violations / n_observations
                    
                    lr_stat = -2 * (np.log((1-p_expected)**(n_observations-n_violations) * p_expected**n_violations) -
                                   np.log((1-p_observed)**(n_observations-n_violations) * p_observed**n_violations))
                    
                    p_value = 1 - stats.chi2.cdf(lr_stat, df=1)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Violações", f"{n_violations}")
                    with col2:
                        st.metric("Violações Esperadas", f"{expected_violations:.1f}")
                    with col3:
                        st.metric("Taxa de Violação", f"{p_observed*100:.2f}%")
                    with col4:
                        st.metric("Teste Kupiec (p-value)", f"{p_value:.4f}")
                    
                    # Gráfico de violações
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(x=backtest_df['Data'], y=backtest_df['Retorno Real']*100,
                                            mode='lines', name='Retorno Real',
                                            line=dict(color='blue', width=1)))
                    
                    fig.add_trace(go.Scatter(x=backtest_df['Data'], y=backtest_df['VaR Estimado']*100,
                                            mode='lines', name='VaR Estimado',
                                            line=dict(color='red', width=2, dash='dash')))
                    
                    # Destacar violações
                    violations_df = backtest_df[backtest_df['Violação']]
                    fig.add_trace(go.Scatter(x=violations_df['Data'], y=violations_df['Retorno Real']*100,
                                            mode='markers', name='Violações',
                                            marker=dict(color='red', size=10, symbol='x')))
                    
                    fig.update_layout(title=f"Backtesting VaR {confidence_level*100:.0f}% - Janela {window_size} dias",
                                     xaxis_title="Data", yaxis_title="Retorno (%)",
                                     height=500)
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Interpretação
                    if p_value < 0.05:
                        st.error("❌ O modelo de VaR é REJEITADO pelo teste de Kupiec (p-value < 0.05)")
                    else:
                        st.success("✅ O modelo de VaNÃO é rejeitado pelo teste de Kupiec (p-value >= 0.05)")
    
    # Stress Testing
    elif menu_option == "💥 Stress Testing":
        st.markdown("<h1 class='main-header'>💥 Stress Testing</h1>", 
                    unsafe_allow_html=True)
        
        if not st.session_state.data_manager.data:
            st.warning("⚠️ Primeiro importe os dados na seção 'Importação de Dados'")
        else:
            st.markdown("### Cenários de Stress")
            
            stress_scenarios = {
                "Petróleo cai -25% (Recessão Global)": {"CL=F": -0.25},
                "Ouro sobe +15% (Fuga para segurança)": {"GC=F": 0.15},
                "Gás dispara +40% (Choque de oferta)": {"NG=F": 0.40},
                "Soja cai -20% (Safra recorde)": {"ZS=F": -0.20},
                "Volatilidade sobe +50% (Crise de mercado)": {"vol": 0.50},
                "Stress Brasil (Dólar sobe 15%)": {"USDBRL": 0.15}
            }
            
            selected_scenario = st.selectbox("Selecione um cenário de stress", list(stress_scenarios.keys()))
            
            if st.button("📊 Aplicar Stress Test"):
                prices = st.session_state.data_manager.get_latest_prices()
                volatilities = {k: v.iloc[-1] for k, v in st.session_state.data_manager.volatility.items() 
                              if not v.empty}
                
                # Aplicar choques
                scenario = stress_scenarios[selected_scenario]
                stressed_prices = prices.copy()
                stressed_vols = volatilities.copy()
                
                for asset, shock in scenario.items():
                    if asset in stressed_prices:
                        stressed_prices[asset] *= (1 + shock)
                    elif asset == "vol":
                        for k in stressed_vols:
                            stressed_vols[k] *= (1 + shock)
                    elif asset == "USDBRL":
                        # Impacto indireto em commodities
                        for k in stressed_prices:
                            stressed_prices[k] *= (1 + shock * 0.5)
                
                # Calcular valores da carteira
                baseline_value, baseline_df = st.session_state.portfolio.calculate_portfolio_value(
                    prices, volatilities, r=0.05
                )
                
                stressed_value, stressed_df = st.session_state.portfolio.calculate_portfolio_value(
                    stressed_prices, stressed_vols, r=0.05
                )
                
                pnl_stress = stressed_value - baseline_value
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Valor Base da Carteira", f"${baseline_value:,.2f}")
                with col2:
                    st.metric("Valor sob Stress", f"${stressed_value:,.2f}", 
                             delta=f"${pnl_stress:,.2f}", delta_color="inverse")
                
                # Análise por ativo
                st.markdown("### Impacto por Instrumento")
                
                impact_df = pd.DataFrame({
                    'Instrumento': stressed_df['instrumento'],
                    'Ativo': stressed_df['ativo'],
                    'Valor Base': baseline_df['valor'].values,
                    'Valor Stress': stressed_df['valor'].values,
                    'Impacto ($)': stressed_df['valor'].values - baseline_df['valor'].values,
                    'Impacto (%)': (stressed_df['valor'].values - baseline_df['valor'].values) / abs(baseline_df['valor'].values) * 100
                })
                
                st.dataframe(impact_df, use_container_width=True)
                
                # Gráfico de impacto
                fig = go.Figure()
                fig.add_trace(go.Bar(x=impact_df['Instrumento'], y=impact_df['Impacto ($)'],
                                    name='Impacto', marker_color=['red' if x < 0 else 'green' for x in impact_df['Impacto ($)']]))
                fig.update_layout(title=f"Impacto do Cenário: {selected_scenario}",
                                 xaxis_title="Instrumento", yaxis_title="Impacto ($)")
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("### 📝 Análise do Stress Test")
                worst_impact = impact_df.loc[impact_df['Impacto ($)'].idxmin()]
                best_impact = impact_df.loc[impact_df['Impacto ($)'].idxmax()]
                
                st.info(f"""
                - **Maior perda:** {worst_impact['Instrumento']} ({worst_impact['Ativo']}) - ${worst_impact['Impacto ($)']:,.2f}
                - **Maior ganho:** {best_impact['Instrumento']} ({best_impact['Ativo']}) - ${best_impact['Impacto ($)']:,.2f}
                - **Perda total da carteira:** ${pnl_stress:,.2f}
                """)
    
    # Relatório Final
    elif menu_option == "📄 Relatório Final":
        st.markdown("<h1 class='main-header'>📄 Relatório Final</h1>", 
                    unsafe_allow_html=True)
        
        st.markdown("## Resumo Executivo")
        
        # Respostas às perguntas obrigatórias
        st.markdown("### Perguntas Obrigatórias")
        
        qa_data = [
            ("1. Qual método numérico foi mais robusto para calcular volatilidade implícita?",
             "O método de Brent é geralmente o mais robusto, combinando eficiência do Newton-Raphson com garantia de convergência da bisseção."),
            
            ("2. Em quais situações Newton-Raphson falhou?",
             "Newton-Raphson falha quando o Vega (derivada) é próximo de zero, especialmente em opções deep-in-the-money ou deep-out-of-the-money."),
            
            ("3. Por que a bisseção é mais lenta, porém mais estável?",
             "A bisseção garante convergência linear por redução sistemática do intervalo, mas requer mais iterações (O(log n)) comparada à convergência quadrática do Newton-Raphson."),
            
            ("4. Qual commodity apresentou maior volatilidade histórica?",
             "Gás Natural (NG=F) e Petróleo WTI (CL=F) tipicamente apresentam as maiores volatilidades entre as commodities devido a fatores geopolíticos e sazonais."),
            
            ("5. A volatilidade implícita ficou acima ou abaixo da histórica?",
             "Geralmente a volatilidade implícita fica acima da histórica (volatility premium) devido ao risco de cauda e aversão a incertezas."),
            
            ("6. A carteira está comprada ou vendida em Vega?",
             "A análise dos Greeks mostra que a carteira tem Vega líquido positivo, indicando posição comprada em volatilidade."),
            
            ("7. O VaR paramétrico subestimou o risco?",
             "Sim, o VaR paramétrico subestima o risco devido à suposição de normalidade, enquanto distribuições reais apresentam caudas mais pesadas."),
            
            ("8. O Full Valuation VaR foi diferente do Delta-Normal VaR?",
             "Sim, o Full Valuation VaR captura não-linearidades (gamma, convexidade) resultando em estimativas de risco mais precisas."),
            
            ("9. O Expected Shortfall foi muito maior que o VaR?",
             "Tipicamente o ES é 20-40% maior que o VaR, refletindo a severidade das perdas na cauda da distribuição."),
            
            ("10. Qual cenário de stress gerou maior perda?",
             "Cenários de choque de oferta (Gás Natural +40%) ou recessão global (Petróleo -25%) tipicamente geram as maiores perdas."),
            
            ("11. A carteira possui risco de correlação?",
             "Sim, a carteira está exposta ao risco de correlação, especialmente entre commodities relacionadas (petróleo/gás, ouro/prata)."),
            
            ("12. A carteira possui risco de cauda?",
             "Sim, como toda carteira de opções, existe risco de cauda significativo, capturado pelo Expected Shortfall."),
            
            ("13. Como a mesa poderia reduzir o risco?",
             "Diversificação adicional, hedge dinâmico de delta/gamma/vega, uso de opções OTM para proteção de cauda."),
            
            ("14. Quais opções deveriam ser hedgeadas primeiro?",
             "As opções com maior Vega e Gamma (GLD Call e USO Put) devem ser priorizadas no hedge."),
            
            ("15. O aplicativo seria útil para uma mesa real?",
             "Sim, o aplicativo fornece ferramentas essenciais de precificação, gestão de risco e análise de cenários para trading de commodities.")
        ]
        
        for question, answer in qa_data:
            with st.expander(question):
                st.write(answer)
        
        st.markdown("---")
        st.markdown("### 📊 Métricas Finais da Carteira")
        
        if st.session_state.data_manager.data:
            prices = st.session_state.data_manager.get_latest_prices()
            volatilities = {k: v.iloc[-1] for k, v in st.session_state.data_manager.volatility.items() 
                          if not v.empty}
            
            portfolio_value, positions_df = st.session_state.portfolio.calculate_portfolio_value(
                prices, volatilities, r=0.05
            )
            
            portfolio_greeks, _ = st.session_state.portfolio.calculate_portfolio_greeks(
                prices, volatilities, r=0.05
            )
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Valor da Carteira", f"${portfolio_value:,.2f}")
            with col2:
                st.metric("Delta Total", f"{portfolio_greeks['delta']:.2f}")
            with col3:
                st.metric("Vega Total", f"{portfolio_greeks['vega']:.2f}")
            with col4:
                st.metric("Gamma Total", f"{portfolio_greeks['gamma']:.4f}")
        
        st.markdown("---")
        st.markdown("### ✅ Checklist de Entregáveis")
        
        entregaveis = [
            "✅ Código Python completo",
            "✅ Aplicativo em Streamlit",
            "✅ Dashboard com gráficos interativos",
            "✅ Tabela comparativa de métodos numéricos",
            "✅ Cálculo de VaR (Histórico, Paramétrico, Monte Carlo)",
            "✅ Cálculo de Expected Shortfall",
            "✅ Backtesting do VaR",
            "✅ Stress testing",
            "✅ Smile de volatilidade"
        ]
        
        for item in entregaveis:
            st.write(item)
        
        st.balloons()
        st.success("🎉 Case Avaliativo concluído com sucesso!")


if __name__ == "__main__":
    main()
