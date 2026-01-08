from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple

class AnaphoraModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
    
    def extract_features(self, pronoun: str, candidate: str, context: str) -> Dict:
        """Extract features for pronoun-candidate pair"""
        features = {
            'pronoun_type': self.get_pronoun_type(pronoun),
            'candidate_pos': self.get_pos_type(candidate),
            'distance': len(context.split()),
            'same_sentence': int('\n' not in context),
            'candidate_length': len(candidate.split()),
            'context_length': len(context.split())
        }
        return features
    
    def get_pronoun_type(self, pronoun: str) -> int:
        """Encode pronoun type"""
        pronoun_map = {
            'he': 1, 'him': 1, 'his': 1,  # Masculine
            'she': 2, 'her': 2, 'hers': 2,  # Feminine
            'it': 3, 'its': 3,  # Neuter
            'they': 4, 'them': 4, 'their': 4, 'theirs': 4  # Plural
        }
        return pronoun_map.get(pronoun.lower(), 0)
    
    def get_pos_type(self, word: str) -> int:
        """Simple POS encoding"""
        if word[0].isupper():
            return 2  # Proper noun
        return 1  # Common noun
    
    def prepare_training_data(self, annotated_data: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare training data from annotations"""
        X, y = [], []
        
        for item in annotated_data:
            features = self.extract_features(
                item['pronoun'], 
                item['antecedent'], 
                item['context']
            )
            X.append(list(features.values()))
            y.append(1 if item['correct'] else 0)
        
        return np.array(X), np.array(y)
    
    def train(self, training_data: List[Dict]):
        """Train the model"""
        X, y = self.prepare_training_data(training_data)
        self.classifier.fit(X, y)
        self.is_trained = True
    
    def predict_confidence(self, pronoun: str, candidate: str, context: str) -> float:
        """Predict confidence score for pronoun-candidate pair"""
        if not self.is_trained:
            return 0.5  # Default confidence
        
        features = self.extract_features(pronoun, candidate, context)
        X = np.array([list(features.values())])
        prob = self.classifier.predict_proba(X)[0][1]  # Probability of positive class
        return prob
