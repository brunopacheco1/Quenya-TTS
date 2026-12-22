# Quenya-TTS model card

A text-to-speech model that reads Quenya, Tolkien's High-elven, with Third Age pronunciation (*The Lord of the
Rings*, Appendix E). It is IMS-Toucan's multilingual ToucanTTS model, fine-tuned on recordings of volunteers.
`python -m quenya_tts.publish` prepares every release and copies this card into it, together with
[MODEL_LICENSE.md](MODEL_LICENSE.md) and `voice.json`.

## Voice

The model speaks with an **artificial voice**: a speaker embedding made by Toucan's voice generator, for a voice
that does not exist. Before each release `quenya_tts.publish` checks twice that the model does not sound like
any volunteer whose recordings were used:

1. The artificial voice's speaker embedding must be less similar to each volunteer's than SpeechBrain's own
   same-speaker threshold (cosine 0.25).
2. The model then reads a few fixed Quenya sentences with that voice, and the speaker embedding of this audio,
   what the model really sounds like, must also stay below the threshold for each volunteer. Otherwise the model
   is not released.

A release also needs enough volunteers, with no one making most of the speech, unless every volunteer agreed
separately to a release with so few voices. `voice.json` in the release records the voice, the highest
similarity found by each check, how many sentences were read, how many volunteers were compared and the largest
share of the speech. These checks lower the risk that the model sounds like a volunteer; they do not prove that
it cannot.

A model still learns from every voice it hears. Given a sample of someone's voice (`--speaker`), it can imitate
that person, as the pretrained Toucan model already can. The licence forbids doing so without their consent.

## Training data

- **Volunteer recordings** made on the [Quenya Voices](https://github.com/brunopacheco1/quenya-voices) site.
  Volunteers are invited, are 18 or older, record only their own voice, and consent to their recordings being
  used to train a public model that anyone can use. (On the site's terms of 2026-12-19 and before, the
  publication of a model file was a separate consent.) A reviewer accepts each recording before it is used. The
  recordings themselves are never published.
- **When a model is published.** The model and audio made with it are published together, and nothing made with
  it before. Every volunteer in it must have agreed (`voice.json` says whether this is so), and the model must
  have passed the whole release test: the two checks above, and a third, still to be built, of how well it
  imitates a volunteer from a short sample. Three more things are needed before it is published: a data
  protection review of the results, with a qualified opinion (the CNPD, Luxembourg's data protection authority, is
  consulted first if the risk is still judged high); an e-mail to every volunteer in the model who still has an account, at least 30
  days ahead, with the results, the date and how to withdraw; and a new decision to publish.
- **When a volunteer deletes their account**, their recordings are left out of every later training, and a
  published model that learned from them is taken off the project's pages within one month. Copies that other
  people already hold cannot be recalled. If you hold one, and the project's page says the model was withdrawn at
  a volunteer's request, please delete it and use the current one.
- **Nothing else.** `quenya_tts.publish` refuses a checkpoint whose `training.json` lists other corpora. The thesis
  recordings (Atanquesta, Glǽmscrafu) are for experiments only, and are never trained together with the
  volunteers' recordings.

Training starts only once the accepted recordings of all volunteers reach the minimum set on the site, and the
first training waits 30 days after that. Recordings accepted in the 30 days before a training are left out of it.

## Intended use

Reading Quenya aloud: audio for the book *Ma Quetelyë Quenya?*, learners' pronunciation practice, and other
Quenya projects.

## Uses that are not allowed

See the use restrictions in [MODEL_LICENSE.md](MODEL_LICENSE.md). In short: no imitating real people without
their consent, no deceiving anyone about whether speech is real or who is speaking, no removing or hiding the
watermark, and nothing unlawful.

## Marking: the EU AI Act

Every file the tools produce (`quenya_tts.read`, `record`, `compare`, `volunteers references`) carries an
inaudible [AudioSeal](https://github.com/facebookresearch/audioseal) watermark with the 16-bit message `QT` (0x5154).
WAV files also say in their metadata that they are AI-generated. This is the machine-readable marking that
Article 50(2) of the EU AI Act (Regulation (EU) 2024/1689) asks of providers of systems that generate synthetic
audio. The model file itself does not mark what other software makes with it: the marking is added by the
project's tools after the model has spoken. To check a file:

```
python -m quenya_tts.watermark check file.wav
```

Whoever publishes audio made with this model should also say, where people hear it, that it is AI-generated.

## Limitations

- The model learns from a few hours of speech at most: expect wrong rhythms, slips between similar sounds (r and
  l, d), and a melody that is sometimes too high or flat.
- Quenya borrows Toucan's Finnish language embedding, and the pronunciation comes from the rules in `quenya_g2p`.
  Where those rules differ from your reading of Tolkien, the model follows the rules.
- It reads Quenya only. Text in other languages comes out with Quenya rules.

## Licence and credits

The model weights are released under the licence in [MODEL_LICENSE.md](MODEL_LICENSE.md). The code is Apache-2.0
([LICENSE](LICENSE)). The volunteers who wish to be credited are listed in the release's credits, by the name
they gave on the site; a release that is already published keeps those names. IMS-Toucan is by the Institute for
Natural Language Processing (IMS), University of Stuttgart. The original Quenya-TTS is by Annie Zhou (University of Groningen, 2024).
