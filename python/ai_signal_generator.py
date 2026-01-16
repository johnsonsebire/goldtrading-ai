"""
AI Trading Signal Generator
Integrates ML models with LLM APIs for confident trading signals
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
import joblib
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# LLM API imports (install with: pip install anthropic openai google-generativeai)
try:
    import anthropic
    CLAUDE_AVAILABLE = True
except ImportError:
    CLAUDE_AVAILABLE = False
    
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


class AISignalGenerator:
    """Generate trading signals using ML models and LLM validation"""
    
    def __init__(self, model_path: str, feature_names_path: Optional[str] = None):
        """
        Initialize signal generator
        
        Args:
            model_path: Path to trained ML model
            feature_names_path: Path to feature names JSON (optional)
        """
        self.model = joblib.load(model_path)
        print(f"Model loaded from: {model_path}")
        
        if feature_names_path and Path(feature_names_path).exists():
            with open(feature_names_path, 'r') as f:
                self.feature_names = json.load(f)
        else:
            self.feature_names = None
        
        # LLM API clients (will be initialized when API keys are provided)
        self.claude_client = None
        self.openai_client = None
        self.gemini_model = None
        
    def setup_claude(self, api_key: str):
        """
        Setup Claude API client
        
        Args:
            api_key: Anthropic API key
        """
        if not CLAUDE_AVAILABLE:
            print("Warning: anthropic package not installed")
            return
        
        self.claude_client = anthropic.Anthropic(api_key=api_key)
        print("Claude API initialized")
    
    def setup_openai(self, api_key: str):
        """
        Setup OpenAI API client
        
        Args:
            api_key: OpenAI API key
        """
        if not OPENAI_AVAILABLE:
            print("Warning: openai package not installed")
            return
        
        openai.api_key = api_key
        self.openai_client = openai
        print("OpenAI API initialized")
    
    def setup_gemini(self, api_key: str):
        """
        Setup Gemini API client
        
        Args:
            api_key: Google Gemini API key
        """
        if not GEMINI_AVAILABLE:
            print("Warning: google-generativeai package not installed")
            return
        
        genai.configure(api_key=api_key)
        self.gemini_model = genai.GenerativeModel('gemini-pro')
        print("Gemini API initialized")
    
    def generate_ml_signal(self, features: np.ndarray) -> Dict:
        """
        Generate trading signal using ML model
        
        Args:
            features: Feature array for prediction
            
        Returns:
            Dictionary with prediction and confidence
        """
        # Get prediction
        prediction = self.model.predict(features.reshape(1, -1))[0]
        
        # Get probabilities
        probabilities = self.model.predict_proba(features.reshape(1, -1))[0]
        confidence = np.max(probabilities) * 100
        
        # Map prediction to action (0=Short, 1=Hold, 2=Long)
        action_map = {0: 'SELL', 1: 'HOLD', 2: 'BUY'}
        action = action_map.get(prediction, 'HOLD')
        
        return {
            'action': action,
            'confidence': confidence,
            'probabilities': {
                'sell': probabilities[0] * 100,
                'hold': probabilities[1] * 100,
                'buy': probabilities[2] * 100
            }
        }
    
    def create_market_context(self, df: pd.DataFrame, signal: Dict) -> str:
        """
        Create market context summary for LLM
        
        Args:
            df: Recent price data
            signal: ML signal dictionary
            
        Returns:
            Context string
        """
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        # Price info
        price_change = ((latest['close'] - prev['close']) / prev['close']) * 100
        
        # Technical indicators (if available)
        rsi = latest.get('rsi_14', 'N/A')
        ema_8 = latest.get('ema_8', 'N/A')
        ema_21 = latest.get('ema_21', 'N/A')
        atr = latest.get('atr_14', 'N/A')
        
        context = f"""XAU/USD Market Analysis Request:

Current Price: ${latest['close']:.2f}
Price Change: {price_change:+.2f}%
High/Low: ${latest['high']:.2f} / ${latest['low']:.2f}

Technical Indicators:
- RSI(14): {rsi}
- EMA(8): {ema_8}
- EMA(21): {ema_21}
- ATR(14): {atr}

ML Model Recommendation: {signal['action']}
ML Confidence: {signal['confidence']:.1f}%

Question: Based on the current market conditions and technical indicators, do you agree with the {signal['action']} signal? 
Provide a brief analysis (2-3 sentences) and rate your confidence level from 0-100."""

        return context
    
    def get_llm_validation(self, context: str, provider: str = 'claude') -> Dict:
        """
        Get LLM validation for trading signal
        
        Args:
            context: Market context string
            provider: LLM provider ('claude', 'openai', 'gemini')
            
        Returns:
            Dictionary with LLM response and parsed confidence
        """
        try:
            if provider == 'claude' and self.claude_client:
                response = self.claude_client.messages.create(
                    model="claude-3-haiku-20240307",  # Fast and cheap
                    max_tokens=200,
                    messages=[{"role": "user", "content": context}]
                )
                llm_response = response.content[0].text
                
            elif provider == 'openai' and self.openai_client:
                response = self.openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",  # Fast and cheap
                    max_tokens=200,
                    messages=[{"role": "user", "content": context}]
                )
                llm_response = response.choices[0].message.content
                
            elif provider == 'gemini' and self.gemini_model:
                response = self.gemini_model.generate_content(context)
                llm_response = response.text
                
            else:
                return {
                    'success': False,
                    'error': f'{provider} not configured or unavailable'
                }
            
            # Try to extract confidence score from response
            llm_confidence = self._extract_confidence(llm_response)
            
            return {
                'success': True,
                'provider': provider,
                'response': llm_response,
                'confidence': llm_confidence
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _extract_confidence(self, text: str) -> Optional[float]:
        """
        Extract confidence score from LLM response
        
        Args:
            text: LLM response text
            
        Returns:
            Confidence score (0-100) or None
        """
        import re
        
        # Look for patterns like "confidence: 75" or "75%" or "7/10"
        patterns = [
            r'confidence[:\s]+(\d+)',
            r'(\d+)%',
            r'(\d+)/10',
            r'score[:\s]+(\d+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                score = int(match.group(1))
                # Normalize to 0-100
                if score <= 10:
                    score *= 10
                return min(score, 100)
        
        return None
    
    def generate_combined_signal(self, df: pd.DataFrame, features: np.ndarray,
                                use_llm: bool = False, llm_provider: str = 'claude') -> Dict:
        """
        Generate final trading signal combining ML and LLM
        
        Args:
            df: Recent price data
            features: Feature array
            use_llm: Whether to use LLM validation
            llm_provider: Which LLM to use
            
        Returns:
            Dictionary with final signal and analysis
        """
        # Get ML signal
        ml_signal = self.generate_ml_signal(features)
        
        # Skip LLM for HOLD signals to save API costs
        if ml_signal['action'] == 'HOLD' or not use_llm:
            return {
                'timestamp': datetime.now(),
                'action': ml_signal['action'],
                'ml_confidence': ml_signal['confidence'],
                'llm_confidence': None,
                'final_confidence': ml_signal['confidence'],
                'llm_analysis': None,
                'recommendation': 'NO_TRADE' if ml_signal['action'] == 'HOLD' else 'EXECUTE'
            }
        
        # Get LLM validation for BUY/SELL signals
        context = self.create_market_context(df, ml_signal)
        llm_result = self.get_llm_validation(context, llm_provider)
        
        if not llm_result['success']:
            # Fall back to ML only if LLM fails
            return {
                'timestamp': datetime.now(),
                'action': ml_signal['action'],
                'ml_confidence': ml_signal['confidence'],
                'llm_confidence': None,
                'final_confidence': ml_signal['confidence'],
                'llm_analysis': f"LLM error: {llm_result.get('error')}",
                'recommendation': 'EXECUTE' if ml_signal['confidence'] > 70 else 'NO_TRADE'
            }
        
        # Combine ML and LLM confidence
        llm_confidence = llm_result.get('confidence', 50)
        final_confidence = (ml_signal['confidence'] + llm_confidence) / 2
        
        # Determine recommendation
        if final_confidence > 70:
            recommendation = 'EXECUTE'
        elif final_confidence > 50:
            recommendation = 'CONSIDER'
        else:
            recommendation = 'NO_TRADE'
        
        return {
            'timestamp': datetime.now(),
            'action': ml_signal['action'],
            'ml_confidence': ml_signal['confidence'],
            'llm_confidence': llm_confidence,
            'final_confidence': final_confidence,
            'llm_analysis': llm_result.get('response'),
            'recommendation': recommendation,
            'llm_provider': llm_provider
        }


def main():
    """Example usage"""
    from data_loader import DataLoader
    from feature_engineering import FeatureEngineer
    
    # Load recent data
    loader = DataLoader()
    df = loader.load_timeframe('15m', start_date='2025-12-01')
    
    # Generate features
    engineer = FeatureEngineer()
    df = engineer.add_all_features(df)
    
    # Initialize signal generator (use your trained model path)
    model_path = "models/xgboost_20260116_120000.joblib"
    
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        print("Please train a model first using ml_trainer.py")
        return
    
    generator = AISignalGenerator(model_path)
    
    # Setup LLM (optional - provide your API keys)
    # generator.setup_claude("your-api-key")
    # generator.setup_openai("your-api-key")
    # generator.setup_gemini("your-api-key")
    
    # Get latest features
    latest_features = df.iloc[-1].drop(['open', 'high', 'low', 'close', 'volume']).values
    
    # Generate signal (ML only)
    signal = generator.generate_combined_signal(df, latest_features, use_llm=False)
    
    print("\n" + "="*60)
    print("Trading Signal Generated")
    print("="*60)
    print(f"Timestamp: {signal['timestamp']}")
    print(f"Action: {signal['action']}")
    print(f"ML Confidence: {signal['ml_confidence']:.1f}%")
    print(f"LLM Confidence: {signal['llm_confidence']}")
    print(f"Final Confidence: {signal['final_confidence']:.1f}%")
    print(f"Recommendation: {signal['recommendation']}")
    
    if signal['llm_analysis']:
        print(f"\nLLM Analysis:")
        print(signal['llm_analysis'])


if __name__ == "__main__":
    main()
