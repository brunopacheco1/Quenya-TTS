# Quenya-TTS model card

A text-to-speech model that reads Quenya, Tolkien's High-elven, with Third Age pronunciation (*The Lord of the
Rings*, Appendix E). It is IMS-Toucan's multilingual ToucanTTS model, fine-tuned on crowdsourced speech: recordings
that invited volunteers made for this purpose. The recordings are private and are not part of the release.
`python -m quenya_tts.publish` prepares every release and copies this card into it, together with
[MODEL_LICENSE.md](MODEL_LICENSE.md) and `voice.json`.

## Voice

The model speaks with an **artificial voice**: a speaker embedding made by Toucan's voice generator, for a voice
that does not exist. Before each release `quenya_tts.publish` does two automatic checks. The first is the **voice
comparison**. It checks twice that the model does not sound like any volunteer whose recordings were used:

1. The artificial voice's speaker embedding must be less similar to each volunteer's than SpeechBrain's own
   same-speaker threshold (cosine 0.25).
2. The model then reads a few fixed Quenya sentences with that voice, and the speaker embedding of this audio,
   what the model really sounds like, must also stay below the threshold for each volunteer. Otherwise the model
   is not released.

The second is the **imitation check**. This model and the pretrained Toucan model it started from both imitate each
volunteer from samples of their recordings. If this model comes much closer to anybody's voice than the pretrained one,
or if the check cannot be done, the model is not released. "Much closer" is a gain of more than 0.15 in cosine
similarity. This limit comes from one small measurement with synthetic voices, and it will be looked at again with the
first real model. Each volunteer is compared only with their own voice.

A release also needs at least 5 volunteers, with no one making more than 50% of the speech. There is no exception to
this. `voice.json` in the release records the voice, the numbers of both checks, how many volunteers were compared, the
largest share of the speech, and the SHA-256 of the model file. It names no volunteer.

Someone who has a sample of a person's voice (`--speaker`) may be able to imitate that person with this model, as with
the pretrained Toucan model and other tools. The licence forbids doing so without that person's consent. The checks
cannot rule it out, for volunteers either.

## Training data

- **Volunteer recordings** made on the [Quenya Voices](https://github.com/brunopacheco1/quenya-voices) site.
  Volunteers are invited, are 18 or older and record only their own voice. A reviewer accepts each recording before
  it is used. The recordings themselves are never published.
- **Two steps, two consents.** Step 1, before recording, is consent to training and testing, and no yes to publishing.
  Step 2 is about one exact model file: everyone whose recordings trained it hears it read sentences they type, and
  then says yes or no. All must say yes. One no, or no answer within 30 days, and that model is not published. A yes
  never carries over to another model.
- **Who is in a training.** About 14 days before the first training of each new series, the volunteers get a notice by
  e-mail. They do not have to do anything, and they can leave their recordings out of that series. Recordings are also
  not used when their volunteer got no notice in time, or did not answer in an earlier model test and since then has
  not said that they can be used again.
- **When a model is published.** The model and audio made with it are published together, and nothing made with
  it before. Before any volunteer listens, the model must pass the two automatic checks above. After step 2, two
  more things are needed: a data protection review of the results, with a qualified opinion and a consultation of the
  CNPD, Luxembourg's data protection authority, and a new decision to publish. The imitation check and step 2 are
  built, but not in use yet. Until then no model is published.
- **When a volunteer takes their yes back**, a model that is not published yet is not published, and a published one
  is taken off the project's pages within one month. Audio already published with it stays.
- **When a volunteer deletes their account**, their recordings are left out of every later training. A model that
  learned from them and is not published yet is never published, and a published one is taken off the project's
  pages within one month. Copies that other people already hold cannot be recalled. If you hold one, and the
  project's page says the model was withdrawn at a volunteer's request, please delete it and use the current one.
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
