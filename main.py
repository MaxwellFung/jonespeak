import re
import warnings
import heapq
import pickle
from collections import defaultdict
import base64
import string
from generate_huffman_tree import huffman_codes
from next_word_prediction_custom import GPT2
import firebase_admin
from firebase_admin import credentials
from firebase_admin import firestore
import asyncio
from concurrent.futures import ThreadPoolExecutor

cred = credentials.Certificate('jonespeak-c82345a68a72.json')
firebase_admin.initialize_app(cred)

db = firestore.client()

warnings.filterwarnings("ignore", category=FutureWarning)

class HuffmanEncoderDecoder:
    def __init__(self, precomputed_codes_path="huffman_codes.pkl"):
        self.gpt2 = GPT2()
        self.precomputed_codes = self._load_precomputed_codes(precomputed_codes_path)
        self.base_chars = "abcdefghijklmnopqrstuvwxyz"
    
    _PRED_PREFIX = "0"
    _BASE_PREFIX = "10"
    _FALLBACK_PREFIX = "11"
    _FALLBACK_LEN_BITS = 16

    class HuffmanNode:
        def __init__(self, char, freq, left=None, right=None):
            self.char = char
            self.freq = freq
            self.left = left
            self.right = right

        def __lt__(self, other):
            return self.freq < other.freq

    def _load_precomputed_codes(self, path):
        with open(path, "rb") as codes_file:
            huffman_codes = pickle.load(codes_file)
        return huffman_codes

    def _create_huffman_tree_from_predictions(self, words, probs):
        heap = [self.HuffmanNode(char=w, freq=p) for w, p in zip(words, probs)]
        heapq.heapify(heap)

        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)

            merged = self.HuffmanNode(char=None, freq=left.freq + right.freq, left=left, right=right)
            heapq.heappush(heap, merged)

        return heap[0]

    def _combine_codes_with_prefix(self, priority_codes, secondary_codes, priority_prefix="0", secondary_prefix="1"):
        combined_codes = {}
        for word, code in priority_codes.items():
            combined_codes[word] = priority_prefix + code
        for word, code in secondary_codes.items():
            if word not in combined_codes:
                combined_codes[word] = secondary_prefix + code
        return combined_codes

    def _encode_word(self, word, combined_codes):
        if word in combined_codes:
            return combined_codes[word]
        else:
            fallback_code = "11111"
            print("Unrecognized word:", word)
            word_bytes = ''.join(format(ord(char), '08b') for char in word)
            return fallback_code + word_bytes

    def _decode_word(self, encoded_word, combined_codes):
        for word, code in combined_codes.items():
            if encoded_word.startswith(code):
                return word, len(code)
        return None, 0

    def encode_sentence(self, sentence):
        words = sentence.split()
        encoded_sentence = ""
        context = ""
        count_prediction_trees = 0
        
        for i, word in enumerate(words):
            if i == 0:
                encoded_sentence += self._encode_word(word, self._combine_codes_with_prefix({}, self.precomputed_codes, "", "1"))
            else:
                top_words, top_probs = self.gpt2.predict_next(context, k=100)
                clean_words, clean_probs = self._process_words(top_words, top_probs)
                top_prediction_tree = self._create_huffman_tree_from_predictions(clean_words, clean_probs)
                top_prediction_codes = huffman_codes(top_prediction_tree)
                combined_codes = self._combine_codes_with_prefix(top_prediction_codes, self.precomputed_codes)
                encoded_word = self._encode_word(word, combined_codes)
                encoded_sentence += encoded_word
                if encoded_word[0] == "0":
                    count_prediction_trees += 1
            
            context += word + " "
        
        # print("NWP prediction rate " + str(round(count_prediction_trees/len(words) * 10000)/100) +"%")

        return encoded_sentence

    def _process_words(self, words, probs):
        processed_words = []
        processed_probs = []
        
        for word, prob in zip(words, probs):
            processed_word = ''.join([char for char in word if char.isalpha()]).lower()
            
            if processed_word:
                processed_words.append(processed_word)
                processed_probs.append(prob)
        
        return processed_words, processed_probs

    def decode_sentence(self, encoded_sentence):
        decoded_sentence = []
        context = ""
        i = 0
        
        while i < len(encoded_sentence):
            if len(decoded_sentence) == 0:
                combined_codes = self._combine_codes_with_prefix({}, self.precomputed_codes, "", "1")
            else:
                top_words, top_probs = self.gpt2.predict_next(context.strip(), k=100)
                clean_words, clean_probs  = self._process_words(top_words, top_probs)
                top_prediction_tree = self._create_huffman_tree_from_predictions(clean_words, clean_probs)
                top_prediction_codes = huffman_codes(top_prediction_tree)
                combined_codes = self._combine_codes_with_prefix(top_prediction_codes, self.precomputed_codes)
            
            word, length = self._decode_word(encoded_sentence[i:], combined_codes)
            if word is None:
                raise ValueError("Decoding failed")
            decoded_sentence.append(word)
            context += word + " "
            i += length

        return " ".join(decoded_sentence)

    def calculate_compression_rate(self, original_text, encoded_text):
        original_size_bits = len(original_text) * 8
        compressed_size_bits = len(encoded_text)
        compression_ratio = original_size_bits / compressed_size_bits
        compression_percentage = (1 - (compressed_size_bits / original_size_bits)) * 100

        return compression_ratio, compression_percentage

    def encode_binary_to_base(self, binary_string):
        if binary_string[0] != '1':
            binary_string = '1' + binary_string
        
        base = len(self.base_chars)
        decimal_value = int(binary_string, 2)
        base_n_string = ''
        while decimal_value > 0:
            remainder = decimal_value % base
            base_n_string = self.base_chars[remainder] + base_n_string
            decimal_value //= base
        
        return base_n_string

    def decode_base_to_binary(self, encoded_string):
        base = len(self.base_chars)
        decimal_value = 0
        for char in encoded_string:
            decimal_value = decimal_value * base + self.base_chars.index(char)
        
        binary_string = bin(decimal_value)[2:]
        binary_string = binary_string.lstrip('0')
        
        return binary_string

    def clean_sentence(self, sentence):
        sentence = sentence.lower()
        cleaned_sentence = re.sub(r'[^a-z\s]', '', sentence)
        return cleaned_sentence
    
    def encode(self, sentence):
        cleaned_sentence = self.clean_sentence(sentence)
        encoded_sentence = self.encode_sentence(cleaned_sentence)
        encoded_sentence_base = self.encode_binary_to_base(encoded_sentence)
        compression_ratio, compression_percentage = self.calculate_compression_rate(sentence, encoded_sentence)
        ratio = f"Compression Ratio: {compression_ratio:.2f}"
        percent = f"Compression Percentage: {compression_percentage:.2f}%"
        
        return encoded_sentence_base, ratio, percent
    
    def decode(self, encoded_sentence_base):
        decoded_sentence = self.decode_sentence(self.decode_base_to_binary(encoded_sentence_base))
        return decoded_sentence

    def main(self, sentence):
        cleaned_sentence = self.clean_sentence(sentence)
        encoded_sentence = self.encode_sentence(cleaned_sentence)
        encoded_sentence_base = self.encode_binary_to_base(encoded_sentence)
        decoded_sentence = self.decode_sentence(self.decode_base_to_binary(encoded_sentence_base))
        compression_ratio, compression_percentage = self.calculate_compression_rate(sentence, encoded_sentence)

        return [encoded_sentence_base, compression_percentage]


def listener(snapshot, changes, read_time):
    for change in changes:
        if change.type.name == 'ADDED':
            doc = change.document
            input_sentence = doc.to_dict().get('input', '')

            try:
                hed = HuffmanEncoderDecoder()
                if doc.to_dict().get('compress', ''):
                    coded_sentence = hed.main(input_sentence)
                else:
                    coded_sentence = hed.decode(input_sentence)
                
                doc.reference.update({'answer': coded_sentence})
            except Exception as e:
                # Log the error if needed
                print(f"Error processing document {doc.id}: {e}")
                # Update the document with "ERROR" in case of any exception
                if doc.to_dict().get('compress', ''):
                    doc.reference.update({'answer': ['ERROR']})
                else:
                    doc.reference.update({'answer': "ERROR"})

def clear_queue_collection():
    docs = db.collection('queue').stream()
    for doc in docs:
        doc.reference.delete()
    print("Cleared the queue collection.")

clear_queue_collection()

hed = HuffmanEncoderDecoder()
print('initialized')

def process_document(change, hed):
    try:
        doc = change.document
        doc.reference.update({'processing': True})

        input_sentence = doc.to_dict().get('input', '')

        print('prompt: ' + input_sentence)

        if doc.to_dict().get('compress', ''):
            coded_sentence = hed.main(input_sentence)
        else:
            coded_sentence = hed.decode(input_sentence)

        doc.reference.update({'answer': coded_sentence})
    except Exception as e:
        # Log the error if needed
        print(f"Error processing document {change.document.id}: {e}")
        if change.document.to_dict().get('compress', ''):
            change.document.reference.update({'answer': ['<span style="color: red; font-weight: bold;">Error</span>']})
        else:
            change.document.reference.update({'answer': '<span style="color: red; font-weight: bold;">Error</span>'})

def listener(snapshot, changes, read_time):
    with ThreadPoolExecutor() as executor:
        for change in changes:
            if change.type.name == 'ADDED' and not change.document.to_dict().get('answer', ''):
                executor.submit(process_document, change, hed)

async def beginListener():
    queueListener = db.collection('queue').on_snapshot(listener)

    while True:
        await asyncio.sleep(1)

# Start the listener
asyncio.run(beginListener())