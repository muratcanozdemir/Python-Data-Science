"""Speech recognition on a budget: a small network trained on a few labelled clips, against a model that never saw them.

The task is chapter 24's: a one-second clip of someone saying a word, to be named as one of ten command words,
any other word, or silence (Speech Commands v0.02, Warden 2018, CC BY 4.0). The trained side is that chapter's
cepstral summary with logistic regression, and its small convolutional network on log mel spectrograms, given more or
fewer labelled clips.
The other side is Whisper-tiny (Radford and others, 2023; 39 million weights, Apache-2.0 on its model card), used as it
comes: it is never trained on these clips and is told nothing but that the language is English.

Whisper is asked in two ways. Left to write down what it hears, its text is turned into a class and into a word error
rate. Made to choose, the probability it gives to each of the ten command words as the first word it would write is read
off, and the likeliest one is taken.
"""

import re
import time

import numpy as np
import torch

from pyds.signals import sound as s

WHISPER = "openai/whisper-tiny"
WHISPER_REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
SNRS = (None, 20, 10, 0)  # test conditions: as recorded, then this much louder than white noise added to it, in dB


def add_noise(waves, snr_db, seed=0):
    """White noise added to each clip (int16) so that clip power over noise power is `snr_db`; None leaves it alone."""
    if snr_db is None:
        return waves
    x = s.to_float(waves)
    power = (x**2).mean(axis=1, keepdims=True)
    noise = np.random.default_rng(seed).normal(size=x.shape).astype(np.float32)
    noise *= np.sqrt(power / 10 ** (snr_db / 10))
    return s.to_int16(x + noise)


def subset(clips, labels, n, seed=0):
    """The first `n` clips for training, the same number from each of the twelve classes (as near as `n` allows)."""
    rng = np.random.default_rng(seed)
    per, extra = divmod(n, len(s.CLASSES))
    chosen = []
    for c in range(len(s.CLASSES)):
        of_class = rng.permutation(np.flatnonzero(labels == c))
        chosen.append(of_class[: per + (c < extra)])
    chosen = np.sort(np.concatenate(chosen))
    return clips[chosen], labels[chosen]


def words_of(text):
    """The lower-case words of a transcript, punctuation gone."""
    return re.sub(r"[^a-z' ]+", " ", text.lower()).split()


def class_of(text):
    """A transcript as one of the twelve classes: a command word if that is all it says, silence if it says nothing."""
    words = words_of(text)
    if not words:
        return s.SILENCE
    if len(words) == 1 and words[0] in s.WORDS:
        return s.WORDS.index(words[0])
    return s.UNKNOWN


def word_error_rate(references, hypotheses):
    """Word errors (substitutions, insertions, deletions) over the words in the references, as a fraction."""
    errors = total = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        r, h = words_of(ref), words_of(hyp)
        row = list(range(len(h) + 1))
        for i, a in enumerate(r, 1):
            new = [i]
            for j, b in enumerate(h, 1):
                new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (a != b)))
            row = new
        errors += row[-1]
        total += len(r)
    return errors / max(total, 1)


def load_whisper():
    """(processor, model): the pinned Whisper-tiny, ready to listen."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(WHISPER, revision=WHISPER_REVISION)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER, revision=WHISPER_REVISION).eval()
    return processor, model


def command_tokens(processor):
    """For each command word, the first-token ids of the ways Whisper may begin to write it (' Down', ' down', ...)."""
    tokenizer = processor.tokenizer
    out = []
    for word in s.WORDS:
        variants = {" " + word, " " + word.capitalize(), word, word.capitalize()}
        out.append(sorted({tokenizer.encode(v, add_special_tokens=False)[0] for v in variants}))
    return out


@torch.no_grad()
def listen(processor, model, waves, batch=16, log_every=10, tag=""):
    """Whisper's transcript of each clip and its log-probability for each of the ten command words as the first word.

    Returns (texts, chances (clips, 10)). The encoder runs once per clip and serves both.
    """
    tokens = command_tokens(processor)
    prefix = torch.tensor([[t for _, t in processor.get_decoder_prompt_ids(language="en", task="transcribe")]])
    start_id = model.generation_config.decoder_start_token_id
    texts, chances = [], []
    started = time.time()
    for k, i in enumerate(range(0, len(waves), batch), 1):
        features = processor(list(s.to_float(waves[i : i + batch])), sampling_rate=s.RATE, return_tensors="pt")
        encoded = model.model.encoder(features.input_features)
        ids = torch.cat(
            [torch.full((len(features.input_features), 1), start_id), prefix.repeat(len(features.input_features), 1)], 1
        )
        logits = model(encoder_outputs=encoded, decoder_input_ids=ids).logits[:, -1].log_softmax(-1)
        chances.append(torch.stack([logits[:, t].logsumexp(-1) for t in tokens], 1))
        out = model.generate(encoder_outputs=encoded, language="en", task="transcribe", max_new_tokens=8)
        texts += processor.batch_decode(out, skip_special_tokens=True)
        if log_every and k % log_every == 0:
            spent = time.time() - started
            done = min(i + batch, len(waves))
            each = spent / done
            left = each * (len(waves) - done) / 60
            print(f"whisper {tag}: {done}/{len(waves)} clips, {each:.2f} s each, {left:.0f} min left", flush=True)
    return texts, torch.cat(chances).numpy()


def whisper_conditions(clips, cache, snrs=SNRS, batch=16):
    """For each noise level, Whisper's texts and chances for the clips, kept in `cache` (a folder) so a rerun resumes.

    Returns {snr: (texts, chances)}. `snr` is None for the clips as recorded.
    """
    from pathlib import Path

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    out, loaded = {}, None
    for snr in snrs:
        path = cache / f"whisper-{'clean' if snr is None else f'snr{snr}'}.npz"
        if not path.exists():
            loaded = loaded or load_whisper()
            texts, chances = listen(*loaded, add_noise(clips, snr), batch=batch, tag=f"snr {snr}")
            np.savez(path, texts=np.array(texts), chances=chances)
        saved = np.load(path)
        out[snr] = (list(saved["texts"]), saved["chances"])
    return out


@torch.no_grad()
def predict_among(net, waves, classes=10, batch=512):
    """The network's choice among the first `classes` classes only: told that the clip is one of the command words."""
    return np.concatenate(
        [
            net(s.logmel(s.to_float(waves[i : i + batch])))[:, :classes].argmax(1).numpy()
            for i in range(0, len(waves), batch)
        ]
    )
