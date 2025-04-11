import unittest
import time
import os
import sys
import gc
import memory_profiler
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Optional, Union, Literal
from pathlib import Path
from datasets import load_dataset, Dataset
import pandas as pd


from tokenizer import BaseTokenizer

class TokenizerTestBase(unittest.TestCase):
    """Base class for tokenizer tests with utility methods"""
    
    @classmethod
    def setUpClass(cls):
        """Initialize tokenizers once for all tests"""
        # Update these paths with your actual tokenizer model paths
        # Get the absolute path to the tokenizer model
        cls.hf_tokenizer_path =  os.path.join(os.path.dirname(__file__), "tokenizer.model")
        cls.tiktoken_path  = cls.hf_tokenizer_path
        
        # Initialize both tokenizers
        cls.hf_tokenizer = BaseTokenizer("huggingface", cls.hf_tokenizer_path)
        cls.tiktoken_tokenizer = BaseTokenizer("tiktoken", cls.tiktoken_path)
        
        # Load test datasets
        cls.load_test_datasets()
    
    @classmethod
    def load_test_datasets(cls):
        """Load diverse datasets for testing"""
        # Short texts (social media)
        cls.short_texts = load_dataset("tweet_eval", "sentiment", split="test")["text"][:100]
        
        # Longer texts (articles)
        cls.long_texts = load_dataset("cnn_dailymail", "3.0.0", split="test")["article"][:50]
        
        # Code snippets
        cls.code_texts = load_dataset("codeparrot/github-jupyter-code", split="train")["content"][:100]
        
        # Multi-language texts
        cls.multilingual = load_dataset("Helsinki-NLP/tatoeba", "fra-eng", split="test")["translation"][:100]
        
        # Scientific/technical text
        cls.scientific = load_dataset("scientific_papers", "arxiv", split="test")["abstract"][:50]
        
        # Text with special characters and emoji
        emoji_data = {"text": ["Hello 👋 World! 🌍 This is a test 🧪 with emojis 😊",
                              "Numbers and symbols: 123!@#$%^&*()",
                              "Unicode characters: 你好, こんにちは, مرحبا, привет"]}
        cls.special_chars = Dataset.from_dict(emoji_data)["text"]
        
        # Generate extremely long text for edge case testing
        cls.very_long_text = " ".join(cls.long_texts[:10])
        
        # Create empty string test
        cls.empty_text = ""
        
        # Create whitespace-heavy text
        cls.whitespace_text = "This    has    lots    of    spaces    and\n\n\n\nnewlines"
    
    def measure_encoding_time(self, tokenizer, text):
        """Measure time taken to encode text"""
        gc.collect()  # Clear memory before test
        start_time = time.time()
        tokens = tokenizer.encode(text)
        end_time = time.time()
        return end_time - start_time, tokens
    
    def measure_decoding_time(self, tokenizer, tokens):
        """Measure time taken to decode tokens"""
        gc.collect()  # Clear memory before test
        start_time = time.time()
        text = tokenizer.decode(tokens)
        end_time = time.time()
        return end_time - start_time, text
    
    def measure_memory_usage(self, func, *args, **kwargs):
        """Measure memory usage of a function call"""
        gc.collect()  # Clear memory before test
        memory_before = memory_profiler.memory_usage()[0]
        result = func(*args, **kwargs)
        memory_after = memory_profiler.memory_usage()[0]
        return memory_after - memory_before, result


class TokenizerFunctionalityTests(TokenizerTestBase):
    """Test basic functionality of both tokenizers"""
    
    def test_roundtrip_consistency(self):
        """Test that encoding and then decoding preserves the text"""
        for text in self.short_texts[:10]:
            # Test HuggingFace tokenizer
            hf_tokens = self.hf_tokenizer.encode(text)
            hf_decoded = self.hf_tokenizer.decode(hf_tokens)
            self.assertEqual(text, hf_decoded)
            
            # Test Tiktoken tokenizer
            tiktoken_tokens = self.tiktoken_tokenizer.encode(text)
            tiktoken_decoded = self.tiktoken_tokenizer.decode(tiktoken_tokens)
            self.assertEqual(text, tiktoken_decoded)
    
    def test_special_tokens(self):
        """Test handling of special tokens"""
        text = "This is a test."
        
        # Test with BOS/EOS flags
        hf_tokens_special = self.hf_tokenizer.encode(text, bos=True, eos=True)
        tiktoken_tokens_special = self.tiktoken_tokenizer.encode(text, bos=True, eos=True)
        
        # Verify BOS/EOS tokens were added
        self.assertGreater(len(hf_tokens_special), len(self.hf_tokenizer.encode(text)))
        self.assertGreater(len(tiktoken_tokens_special), len(self.tiktoken_tokenizer.encode(text)))
    
    def test_empty_string(self):
        """Test handling of empty strings"""
        hf_tokens = self.hf_tokenizer.encode(self.empty_text)
        tiktoken_tokens = self.tiktoken_tokenizer.encode(self.empty_text)
        
        self.assertEqual(len(hf_tokens), 0)
        self.assertEqual(len(tiktoken_tokens), 0)
    
    def test_whitespace_handling(self):
        """Test handling of texts with unusual whitespace patterns"""
        hf_tokens = self.hf_tokenizer.encode(self.whitespace_text)
        tiktoken_tokens = self.tiktoken_tokenizer.encode(self.whitespace_text)
        
        hf_decoded = self.hf_tokenizer.decode(hf_tokens)
        tiktoken_decoded = self.tiktoken_tokenizer.decode(tiktoken_tokens)
        
        self.assertEqual(self.whitespace_text, hf_decoded)
        self.assertEqual(self.whitespace_text, tiktoken_decoded)
    
    def test_unicode_and_emoji(self):
        """Test handling of Unicode characters and emoji"""
        for text in self.special_chars:
            # Test HuggingFace tokenizer
            hf_tokens = self.hf_tokenizer.encode(text)
            hf_decoded = self.hf_tokenizer.decode(hf_tokens)
            self.assertEqual(text, hf_decoded)
            
            # Test Tiktoken tokenizer
            tiktoken_tokens = self.tiktoken_tokenizer.encode(text)
            tiktoken_decoded = self.tiktoken_tokenizer.decode(tiktoken_tokens)
            self.assertEqual(text, tiktoken_decoded)
    
    def test_very_long_text(self):
        """Test handling of very long texts"""
        # Test HuggingFace tokenizer
        hf_tokens = self.hf_tokenizer.encode(self.very_long_text)
        hf_decoded = self.hf_tokenizer.decode(hf_tokens)
        self.assertEqual(self.very_long_text, hf_decoded)
        
        # Test Tiktoken tokenizer
        tiktoken_tokens = self.tiktoken_tokenizer.encode(self.very_long_text)
        tiktoken_decoded = self.tiktoken_tokenizer.decode(tiktoken_tokens)
        self.assertEqual(self.very_long_text, tiktoken_decoded)


class TokenizerPerformanceBenchmarks(TokenizerTestBase):
    """Benchmark performance of both tokenizers"""
    
    def test_encoding_speed_comparison(self):
        """Compare encoding speed between tokenizers for texts of different lengths"""
        results = {
            'text_length': [],
            'hf_time': [],
            'tiktoken_time': [],
            'hf_tokens_count': [],
            'tiktoken_tokens_count': []
        }
        
        # Test with different text lengths
        for length_multiplier in [1, 2, 5, 10, 20]:
            test_text = " ".join(self.short_texts[:length_multiplier])
            
            # Measure HuggingFace performance
            hf_time, hf_tokens = self.measure_encoding_time(self.hf_tokenizer, test_text)
            
            # Measure Tiktoken performance
            tiktoken_time, tiktoken_tokens = self.measure_encoding_time(self.tiktoken_tokenizer, test_text)
            
            # Record results
            results['text_length'].append(len(test_text))
            results['hf_time'].append(hf_time)
            results['tiktoken_time'].append(tiktoken_time)
            results['hf_tokens_count'].append(len(hf_tokens))
            results['tiktoken_tokens_count'].append(len(tiktoken_tokens))
        
        # Save benchmark results
        self.save_benchmark_results(results, 'encoding_speed_comparison')
    
    def test_decoding_speed_comparison(self):
        """Compare decoding speed between tokenizers for different token sequences"""
        results = {
            'tokens_count': [],
            'hf_time': [],
            'tiktoken_time': []
        }
        
        # Test with different text lengths
        for length_multiplier in [1, 2, 5, 10, 20]:
            test_text = " ".join(self.short_texts[:length_multiplier])
            
            # Get tokens
            hf_tokens = self.hf_tokenizer.encode(test_text)
            tiktoken_tokens = self.tiktoken_tokenizer.encode(test_text)
            
            # Measure HuggingFace performance
            hf_time, _ = self.measure_decoding_time(self.hf_tokenizer, hf_tokens)
            
            # Measure Tiktoken performance
            tiktoken_time, _ = self.measure_decoding_time(self.tiktoken_tokenizer, tiktoken_tokens)
            
            # Record results
            results['tokens_count'].append(len(hf_tokens))
            results['hf_time'].append(hf_time)
            results['tiktoken_time'].append(tiktoken_time)
        
        # Save benchmark results
        self.save_benchmark_results(results, 'decoding_speed_comparison')
    
    def test_memory_usage_comparison(self):
        """Compare memory usage between tokenizers"""
        results = {
            'text_length': [],
            'hf_memory': [],
            'tiktoken_memory': []
        }
        
        # Test with different text lengths
        for length_multiplier in [1, 2, 5, 10, 20]:
            test_text = " ".join(self.short_texts[:length_multiplier])
            
            # Measure HuggingFace memory usage
            hf_memory, _ = self.measure_memory_usage(self.hf_tokenizer.encode, test_text)
            
            # Measure Tiktoken memory usage
            tiktoken_memory, _ = self.measure_memory_usage(self.tiktoken_tokenizer.encode, test_text)
            
            # Record results
            results['text_length'].append(len(test_text))
            results['hf_memory'].append(hf_memory)
            results['tiktoken_memory'].append(tiktoken_memory)
        
        # Save benchmark results
        self.save_benchmark_results(results, 'memory_usage_comparison')
    
    def test_scaling_with_text_length(self):
        """Test how performance scales with increasing text length"""
        # Create texts of increasing length
        lengths = [100, 500, 1000, 5000, 10000, 50000, 100000]
        results = {
            'length': lengths,
            'hf_encode_time': [],
            'tiktoken_encode_time': []
        }
        
        for length in lengths:
            # Create text of approximately the specified length
            text = self.very_long_text
            while len(text) < length:
                text += text
            text = text[:length]
            
            # Measure encoding time
            hf_time, _ = self.measure_encoding_time(self.hf_tokenizer, text)
            tiktoken_time, _ = self.measure_encoding_time(self.tiktoken_tokenizer, text)
            
            results['hf_encode_time'].append(hf_time)
            results['tiktoken_encode_time'].append(tiktoken_time)
        
        # Save benchmark results
        self.save_benchmark_results(results, 'scaling_with_text_length')
    
    def save_benchmark_results(self, results, test_name):
        """Save benchmark results as CSV and generate plots"""
        # Create results directory if it doesn't exist
        results_dir = Path('benchmark_results')
        results_dir.mkdir(exist_ok=True)
        
        # Save as CSV
        df = pd.DataFrame(results)
        df.to_csv(results_dir / f"{test_name}.csv", index=False)
        
        # Generate plots
        self.generate_benchmark_plots(results, test_name, results_dir)
    
    def generate_benchmark_plots(self, results, test_name, results_dir):
        """Generate plots for benchmark results"""
        plt.figure(figsize=(12, 6))
        
        if 'text_length' in results:
            x = results['text_length']
            x_label = 'Text Length (characters)'
        elif 'tokens_count' in results:
            x = results['tokens_count']
            x_label = 'Number of Tokens'
        else:
            x = results['length']
            x_label = 'Text Length (characters)'
        
        # Plot times
        if 'hf_time' in results and 'tiktoken_time' in results:
            plt.plot(x, results['hf_time'], 'b-', label='HuggingFace')
            plt.plot(x, results['tiktoken_time'], 'r-', label='Tiktoken')
            plt.ylabel('Time (seconds)')
            plt.title(f'{test_name.replace("_", " ").title()}')
            plt.xlabel(x_label)
            plt.legend()
            plt.grid(True)
            plt.savefig(results_dir / f"{test_name}_time.png")
        
        # Plot memory if available
        if 'hf_memory' in results and 'tiktoken_memory' in results:
            plt.figure(figsize=(12, 6))
            plt.plot(x, results['hf_memory'], 'b-', label='HuggingFace')
            plt.plot(x, results['tiktoken_memory'], 'r-', label='Tiktoken')
            plt.ylabel('Memory Usage (MB)')
            plt.title(f'{test_name.replace("_", " ").title()} - Memory Usage')
            plt.xlabel(x_label)
            plt.legend()
            plt.grid(True)
            plt.savefig(results_dir / f"{test_name}_memory.png")
        
        # Plot token counts if available
        if 'hf_tokens_count' in results and 'tiktoken_tokens_count' in results:
            plt.figure(figsize=(12, 6))
            plt.plot(x, results['hf_tokens_count'], 'b-', label='HuggingFace')
            plt.plot(x, results['tiktoken_tokens_count'], 'r-', label='Tiktoken')
            plt.ylabel('Number of Tokens')
            plt.title(f'{test_name.replace("_", " ").title()} - Token Counts')
            plt.xlabel(x_label)
            plt.legend()
            plt.grid(True)
            plt.savefig(results_dir / f"{test_name}_tokens.png")


class TokenizerMultilingualTests(TokenizerTestBase):
    """Test tokenizer performance on multilingual content"""
    
    def test_multilingual_support(self):
        """Test tokenization of multilingual content"""
        results = {
            'language': [],
            'hf_token_count': [],
            'tiktoken_token_count': [],
            'roundtrip_success_hf': [],
            'roundtrip_success_tiktoken': []
        }
        
        # Test with multilingual dataset
        for item in self.multilingual:
            for lang, text in item.items():
                # Skip if text is empty
                if not text.strip():
                    continue
                
                # Test HuggingFace tokenizer
                hf_tokens = self.hf_tokenizer.encode(text)
                hf_decoded = self.hf_tokenizer.decode(hf_tokens)
                
                # Test Tiktoken tokenizer
                tiktoken_tokens = self.tiktoken_tokenizer.encode(text)
                tiktoken_decoded = self.tiktoken_tokenizer.decode(tiktoken_tokens)
                
                # Record results
                results['language'].append(lang)
                results['hf_token_count'].append(len(hf_tokens))
                results['tiktoken_token_count'].append(len(tiktoken_tokens))
                results['roundtrip_success_hf'].append(text == hf_decoded)
                results['roundtrip_success_tiktoken'].append(text == tiktoken_decoded)
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(results)
        
        # Check if any roundtrip failures
        hf_failures = df[~df['roundtrip_success_hf']]
        tiktoken_failures = df[~df['roundtrip_success_tiktoken']]
        
        # Make assertions
        self.assertTrue(df['roundtrip_success_hf'].all(), 
                        f"HuggingFace failed roundtrip tests for {len(hf_failures)} languages")
        self.assertTrue(df['roundtrip_success_tiktoken'].all(), 
                       f"Tiktoken failed roundtrip tests for {len(tiktoken_failures)} languages")


class TokenizerCodeTests(TokenizerTestBase):
    """Test tokenizer performance on code snippets"""
    
    def test_code_tokenization(self):
        """Test tokenization of code snippets"""
        results = {
            'code_length': [],
            'hf_token_count': [],
            'tiktoken_token_count': [],
            'roundtrip_success_hf': [],
            'roundtrip_success_tiktoken': []
        }
        
        # Test with code dataset
        for code in self.code_texts[:20]:  # Limit to 20 samples
            # Skip if code is empty
            if not code.strip():
                continue
            
            # Test HuggingFace tokenizer
            hf_tokens = self.hf_tokenizer.encode(code)
            hf_decoded = self.hf_tokenizer.decode(hf_tokens)
            
            # Test Tiktoken tokenizer
            tiktoken_tokens = self.tiktoken_tokenizer.encode(code)
            tiktoken_decoded = self.tiktoken_tokenizer.decode(tiktoken_tokens)
            
            # Record results
            results['code_length'].append(len(code))
            results['hf_token_count'].append(len(hf_tokens))
            results['tiktoken_token_count'].append(len(tiktoken_tokens))
            results['roundtrip_success_hf'].append(code == hf_decoded)
            results['roundtrip_success_tiktoken'].append(code == tiktoken_decoded)
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(results)
        
        # Check if any roundtrip failures
        hf_failures = df[~df['roundtrip_success_hf']]
        tiktoken_failures = df[~df['roundtrip_success_tiktoken']]
        
        # Make assertions
        self.assertTrue(df['roundtrip_success_hf'].all(), 
                        f"HuggingFace failed roundtrip tests for {len(hf_failures)} code snippets")
        self.assertTrue(df['roundtrip_success_tiktoken'].all(), 
                       f"Tiktoken failed roundtrip tests for {len(tiktoken_failures)} code snippets")
        
        # Analyze token efficiency
        df['token_ratio'] = df['tiktoken_token_count'] / df['hf_token_count']
        avg_ratio = df['token_ratio'].mean()
        self.assertLess(abs(avg_ratio - 1.0), 0.5, 
                       f"Token count ratio between tokenizers ({avg_ratio}) differs by more than 50%")


if __name__ == '__main__':
    unittest.main()