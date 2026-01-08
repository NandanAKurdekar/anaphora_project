import pandas as pd
import re
from typing import List, Dict, Tuple
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

class DatasetHandler:
    def __init__(self):
        nltk.download('punkt')
    
    def load_conll_data(self, file_path: str) -> List[Dict]:
        """Load and parse CoNLL-2012 format data"""
        documents = []
        current_doc = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith('#begin document'):
                    current_doc = []
                elif line.startswith('#end document'):
                    if current_doc:
                        documents.append(self.parse_document(current_doc))
                elif line and not line.startswith('#'):
                    current_doc.append(line.split())
        
        return documents
    
    def parse_document(self, doc_lines: List[List[str]]) -> Dict:
        """Parse document lines into structured format"""
        sentences = []
        current_sentence = []
        
        for line in doc_lines:
            if len(line) >= 12:  # CoNLL format has 12+ columns
                word = line[3]  # Word column
                pos = line[4]   # POS tag
                coref = line[-1]  # Coreference column
                
                current_sentence.append({
                    'word': word,
                    'pos': pos,
                    'coref': coref
                })
                
                # Sentence boundary detection
                if word in ['.', '!', '?']:
                    sentences.append(current_sentence)
                    current_sentence = []
        
        if current_sentence:
            sentences.append(current_sentence)
        
        return {'sentences': sentences}
    
    def create_sample_data(self) -> List[str]:
        """Create sample texts for demonstration"""
        return [
            "John went to the store. He bought some milk and bread.",
            "Mary called her friend Sarah. She was excited about the party.",
            "The cat sat on the mat. It was very comfortable there.",
            "Tom and Jerry were playing. They were having a great time.",
            "The company announced new policies. They will be effective next month."
        ]
