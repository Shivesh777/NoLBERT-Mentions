"""A tiny random BERT with a word-level tokenizer, saved like the real encoders, to test the kit without GPUs.

    NM_MODELS=/tmp/nm_fake/models python kit/tests/make_fake_encoder.py
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
from transformers import BertConfig, BertForMaskedLM

d = os.path.join(MODELS, "fake_encoder")
os.makedirs(d, exist_ok=True)
tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
words = "revenue grew margins outlook demand costs customers tariff inflation AI Artificial Intelligence China headwind pricing Optimus robotaxi drive-thru Fleet cloud GLP-1 loyalty recession dividend buyback What can you tell us about or ?".split()
tok.train_from_iterator([" ".join(words)] * 10, trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
tok.save(os.path.join(d, "tokenizer.json"))
json.dump({"pad_token": "[PAD]", "unk_token": "[UNK]", "cls_token": "[CLS]", "sep_token": "[SEP]", "mask_token": "[MASK]", "tokenizer_class": "TokenizersBackend"},
          open(os.path.join(d, "tokenizer_config.json"), "w"))
cfg = BertConfig(vocab_size=tok.get_vocab_size(), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=512)
BertForMaskedLM(cfg).save_pretrained(d)
print("fake encoder in", d)
