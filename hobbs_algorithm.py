import spacy
from typing import List, Dict, Optional, Tuple
import re

class HobbsAlgorithm:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.pronouns = {
            'he', 'him', 'his', 'she', 'her', 'hers', 'it', 'its',
            'they', 'them', 'their', 'theirs', 'we', 'us', 'our', 'ours'
        }
    
    def resolve_anaphora(self, text: str) -> List[Dict]:
        """Main function to resolve anaphora using Hobbs algorithm"""
        doc = self.nlp(text)
        results = []
        
        # Extract sentences and their parse trees
        sentences = list(doc.sents)
        
        for sent_idx, sentence in enumerate(sentences):
            for token in sentence:
                if token.text.lower() in self.pronouns:
                    antecedent = self.find_antecedent(token, sentences, sent_idx)
                    results.append({
                        'pronoun': token.text,
                        'pronoun_pos': token.idx,
                        'sentence_idx': sent_idx,
                        'antecedent': antecedent['text'] if antecedent else None,
                        'antecedent_pos': antecedent['pos'] if antecedent else None,
                        'confidence': antecedent['confidence'] if antecedent else 0.0
                    })
        
        return results
    
    def find_antecedent(self, pronoun, sentences: List, current_sent_idx: int) -> Optional[Dict]:
        """Implement Hobbs algorithm to find antecedent"""
        candidates = []
        
        # Step 1: Look in current sentence (left-to-right search)
        current_sent = sentences[current_sent_idx]
        for token in current_sent:
            if (token.idx < pronoun.idx and 
                self.is_valid_candidate(token, pronoun)):
                candidates.append({
                    'text': token.text,
                    'pos': token.idx,
                    'distance': pronoun.idx - token.idx,
                    'sentence_distance': 0,
                    'token': token
                })
        
        # Step 2: Look in previous sentences
        for sent_idx in range(current_sent_idx - 1, max(-1, current_sent_idx - 3), -1):
            if sent_idx >= 0:
                prev_sent = sentences[sent_idx]
                for token in reversed(list(prev_sent)):
                    if self.is_valid_candidate(token, pronoun):
                        candidates.append({
                            'text': token.text,
                            'pos': token.idx,
                            'distance': float('inf'),
                            'sentence_distance': current_sent_idx - sent_idx,
                            'token': token
                        })
        
        # Score candidates using enhanced Hobbs criteria
        if candidates:
            best_candidate = self.score_candidates(candidates, pronoun)
            return best_candidate
        
        return None
    
    def is_valid_candidate(self, token, pronoun) -> bool:
        """Check if token is a valid antecedent candidate"""
        # Must be a noun or proper noun
        if token.pos_ not in ['NOUN', 'PROPN', 'PRON']:
            return False
        
        # Skip if it's also a pronoun
        if token.text.lower() in self.pronouns:
            return False
        
        # Gender and number agreement (simplified)
        if not self.check_agreement(token, pronoun):
            return False
        
        return True
    
    def check_agreement(self, candidate, pronoun) -> bool:
        """Check gender and number agreement"""
        pronoun_text = pronoun.text.lower()
        
        # Simplified agreement rules
        masculine = {'he', 'him', 'his'}
        feminine = {'she', 'her', 'hers'}
        neuter = {'it', 'its'}
        plural = {'they', 'them', 'their', 'theirs'}
        
        # For demonstration, we'll use simple heuristics
        # In a real implementation, you'd use more sophisticated methods
        if pronoun_text in masculine:
            # Check if candidate could be masculine
            return not self.likely_feminine(candidate.text)
        elif pronoun_text in feminine:
            return self.likely_feminine(candidate.text)
        elif pronoun_text in neuter:
            return not self.likely_animate(candidate.text)
        elif pronoun_text in plural:
            return candidate.tag_ in ['NNS', 'NNPS'] or self.likely_plural(candidate.text)
        
        return True
    
    def likely_feminine(self, word: str) -> bool:
        """Simple heuristic for feminine words"""
        feminine_names = {'mary', 'sarah', 'jane', 'lisa', 'anna', 'emma'}
        return word.lower() in feminine_names
    
    def likely_animate(self, word: str) -> bool:
        """Simple heuristic for animate entities"""
        animate = {'person', 'man', 'woman', 'child', 'boy', 'girl', 'cat', 'dog'}
        return word.lower() in animate
    
    def likely_plural(self, word: str) -> bool:
        """Simple heuristic for plural entities"""
        return word.endswith('s') and len(word) > 3
    
    def score_candidates(self, candidates: List[Dict], pronoun) -> Dict:
        """Score candidates based on Hobbs criteria"""
        for candidate in candidates:
            score = 0.0
            
            # Recency (closer = better)
            if candidate['sentence_distance'] == 0:
                score += 0.5  # Same sentence
            else:
                score += max(0, 0.3 - (candidate['sentence_distance'] * 0.1))
            
            # Grammatical role (subject > object > other)
            if candidate['token'].dep_ == 'nsubj':
                score += 0.3
            elif candidate['token'].dep_ in ['dobj', 'iobj']:
                score += 0.2
            
            # Proper noun preference
            if candidate['token'].pos_ == 'PROPN':
                score += 0.2
            
            candidate['confidence'] = min(1.0, score)
        
        # Return highest scoring candidate
        return max(candidates, key=lambda x: x['confidence'])
