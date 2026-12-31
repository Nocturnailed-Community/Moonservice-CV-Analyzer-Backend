import os
import string
import tempfile

tmp = tempfile.mkdtemp()


def tiny_model() -> str:
    """SentenceTransformer sungguhan tapi mini dan berbobot acak, untuk menguji jalur kode."""
    import torch
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    torch.manual_seed(0)
    chars = list(string.ascii_lowercase + string.digits + string.punctuation)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *chars, *[f"##{c}" for c in chars]]
    raw = os.path.join(tmp, "bert")
    os.makedirs(raw)
    with open(os.path.join(raw, "vocab.txt"), "w") as f:
        f.write("\n".join(vocab))
    BertTokenizerFast(os.path.join(raw, "vocab.txt")).save_pretrained(raw)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
                         intermediate_size=128)).save_pretrained(raw)
    word = models.Transformer(raw, max_seq_length=128)
    out = os.path.join(tmp, "st")
    SentenceTransformer(modules=[word, models.Pooling(64)]).save(out)
    return out


os.environ.update(DATA_DIR=os.path.join(tmp, "data"), API_KEY="test", LLM_API_KEY="sk-test",
                  EMBED_MODEL=os.getenv("TEST_EMBED_MODEL") or tiny_model())
