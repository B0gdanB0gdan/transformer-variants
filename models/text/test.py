from lit import LitTransformer
from data import BOS_IDX, EOS_IDX, encode, decode, get_test_corpus
from torchmetrics.text import BLEUScore


def evaluate_transformer(lit, corpus):
    bleu_score = BLEUScore()
    srcs, targs = corpus
    size = 100
    for i, sample in enumerate(zip(srcs[:size], targs[:size])):
        src, targ = sample
        pred = lit.translate(src)
        bleu_score([pred], [[targ]])
        print(f"Example {i+1} / {size}:")
    print(f"BLEU score: {bleu_score.compute()}")


if __name__ == "__main__":
    # Load the model
    model = LitTransformer.load_from_checkpoint("saved_models/tf_epoch=22-val_loss=2.00.ckpt", d_model=512, d_ff=512, n_layers=3, n_heads=8)
    # print(model.translate("Eine Gruppe von Menschen steht vor einem Iglu ."))
    test_corpus = get_test_corpus()
    evaluate_transformer(model, test_corpus)