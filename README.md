# Quenya-TTS

Text-to-speech for Quenya, built on [IMS-Toucan](https://github.com/DigitalPhonetics/IMS-Toucan). It started as Annie Zhou's master's thesis at the University of Groningen (described below) and is being continued to produce audio for the community book [Ma Quetelyë Quenya?](https://ma-quetelye-quenya.tolkien.lu/).

Its public model will learn from crowdsourced speech: invited volunteers record Quenya on [Quenya Voices](https://github.com/brunopacheco1/quenya-voices), and their recordings together train one voice. The recordings themselves stay private: they are not an open data set. There are two steps and two consents. Step 1, before recording, is the consent to training and testing. Step 2, before a model is published, is each volunteer's own yes to that exact model, once they can hear it.

## How it fits together

Toucan is used as it is, without changes. Quenya text is turned into IPA by our own rules and handed to Toucan as phonemes, which Toucan accepts for reading and for training. Toucan has no Quenya language embedding, so Quenya borrows the Finnish one.

- **[quenya_g2p/](quenya_g2p)** turns Quenya text into IPA. It follows Third Age Quenya as described in Appendix E of The Lord of the Rings; the rules, and the choices made where sources disagree, are documented in [quenya_g2p/rules.py](quenya_g2p/rules.py). It is a small Python package with no dependencies, so other projects can use it too. Tests are in [tests/](tests).
- **[quenya_tts/](quenya_tts)** connects it to Toucan: a reader that turns Quenya text into a WAV file, a training script, and the corpus loaders.
- **[toucan/](toucan)** is IMS-Toucan as a git submodule, pinned to a commit of its `MassiveScaleToucan` branch. Updating Toucan means moving the submodule to a newer commit. [toucan.reviewed](toucan.reviewed) names the commit whose code was read for this project, and a test fails when the submodule points elsewhere: read what changed before you move it.

There is no trained Quenya checkpoint yet. The 2024 thesis code, which was a modified copy of an older Toucan, is in this repository's git history before the move to this layout.

## Quick start

Quenya to IPA needs only Python:

```
pip install .            # or: pip install git+https://github.com/brunopacheco1/Quenya-TTS
python -m quenya_g2p "Elen síla lúmenn' omentielvo"
python -m unittest discover tests
```

The tests also run on GitHub, for every pull request and every push to `ToucanTTS` ([.github/workflows/test.yml](.github/workflows/test.yml)). Without numpy and cryptography a part of them cannot run; [requirements-test.txt](requirements-test.txt) and [requirements-fetch.txt](requirements-fetch.txt) name the versions the workflow installs. One test needs the Toucan submodule and is skipped without it.

To hear it, get Toucan and its requirements. Use Python 3.10 or 3.11, because some of Toucan's pinned packages do not install on newer versions. Toucan also needs espeak-ng (`brew install espeak-ng` on macOS, `apt install espeak-ng libportaudio2` on Debian or Ubuntu).

```
git submodule update --init
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m quenya_tts.read "Elen síla lúmenn' omentielvo" -o audios/elen_sila.wav
```

Add `--play` to hear it; with `--play` and no `-o` it only plays and saves no file: `python -m quenya_tts.read "sinyë" --play`.

On macOS, if phonemizer cannot find espeak-ng, set `PHONEMIZER_ESPEAK_LIBRARY=/opt/homebrew/lib/libespeak-ng.dylib`.

The reader uses the pretrained multilingual Toucan model, downloaded from Hugging Face on first use. That model has never heard Quenya, so the pronunciation follows our rules but the voice and rhythm are generic.

## Comparing with a recording

`quenya_tts.compare` checks our output against a reference recording of the same text, such as a reading of Namárië. For each line it lists what a phone recogniser hears in both recordings next to the IPA from our rules, plots both pitch contours aligned in time, and saves both versions of the line as WAV files. It needs one more package:

```
pip install "transformers>=4.46,<4.50"
python -m quenya_tts.compare path/to/recording.mp3 --text namarie.txt -o comparisons/namarie
```

The text file has one line per spoken line. The recording is cut into lines where the recogniser hears each line's sounds, so lines the reader runs together are still found. Check the cuts with `--segments_only`; if one is wrong, fix the times in `segments.csv` and run again with `--segments comparisons/namarie/segments.csv`. Keep recordings you have no rights to outside the repository.

## Training

Each corpus is a folder with `transcript.txt` (one `file_name|Quenya text` per line) next to its audio files, under `Corpora/Quenya/<name>` (or `$QUENYA_CORPORA_DIR/<name>`):

- `Volunteers`: recordings made by community volunteers on the [recording site](https://github.com/brunopacheco1/quenya-voices), accepted by a reviewer, with each volunteer's consent to training and testing (step 1; their recordings stay private). The public model is trained only on these. `python -m quenya_tts.volunteers download` fetches them.
- `Atanquesta`, `Glaemscrafu`: the recordings used in the thesis. Atanquesta is CC BY-NC-SA 4.0, so models trained on these are for experiments only. Pass `--experimental` to train on these instead of `Volunteers`. A training refuses `Volunteers` together with any other corpus, also through a checkpoint or a model folder that heard one: the volunteers consented to training so that a model can be published later, and such a mix never can be.

Recordings of whole texts (a poem, a prayer) can be turned into a corpus with `quenya_tts.prepare_corpus`. It pairs `<name>.mp3` with `<name>.txt` (one line of Quenya per line), cuts each recording into one clip per line with the comparison tool's phone recogniser, leaves out lines it hears too differently from the text, and writes the clips and `transcript.txt`:

```
python -m quenya_tts.prepare_corpus --audio recordings/ --texts texts/ --name Glaemscrafu
```

To record a new voice, [recording/](recording) has a 2,499-line script (about 90 minutes of speech), a recorder that saves one file per line (`python -m quenya_tts.record`), and a guide on how to read. `prepare_corpus --script recording/script.tsv --speaker <name>` turns those files into a corpus. Volunteers record in their browser on the [recording site](https://github.com/brunopacheco1/quenya-voices) instead.

Training needs a CUDA GPU:

```
python -m quenya_tts.train --gpu_id 0
python -m quenya_tts.train --gpu_id 0 --corpora Glaemscrafu --steps 500   # a short test run on one corpus
python -m quenya_tts.read "Namárië" --model Models/ToucanTTS_Quenya/best.pt -o audios/namarie.wav
```

### Training on volunteer recordings: Gcore

**No training starts before the volunteers got a notice.** They are promised an e-mail about 14 days before the first training of each new series. They do not have to do anything, and they can leave their recordings out. The notice is information, not a consent: training rests on step 1. This is built, here and on the site, and not released yet: no notice leaves before the site that runs has it too. The tools enforce it: the download, `gcore train` and `quenya_tts.train` refuse the volunteers' recordings without a series that was announced and whose first day has come, also for a test with `--no-release`. We train on no volunteer's recordings and publish no model before the notice, the two automatic checks and step 2 work as described here.

A series is one training and, if its model is not published, the trainings that repeat it with fewer people. **There is only one series at a time: the one announced last.** Give each series a new name:

```
python -m quenya_tts.model_tests announce --series 2027-a     # the site e-mails the notice
python -m quenya_tts.model_tests announced --series 2027-a    # how many got it, left or are paused: numbers, never who
```

The first training can start `training_notice_days` (14) after the announcement; the site sets that number. A notice does not hold for ever: the tools refuse a first training more than 60 days after that day, and a repeated one more than 60 days after the last model test of the series was closed. Then announce a new series. `announced` says until when.

Once a model of the series was published, the series is over and you can announce the next one. Otherwise `announce` refuses:

- while a model test is open. People are asked about one thing at a time, and whoever stays silent is known before the next notice leaves. If the outcome is a no, the site ends the test, at most 60 days after its opening. If everyone said yes, the site does not end it: publish the model and note that (`published`), or close the test, and then this model can never be published. While answers are missing, the test waits for them. Something stored about a test that cannot be read counts as open too: bring it back, or end the test (`close --early`);
- while the last series has no published model, because its training could still be repeated. If you do not want to repeat it, `announce --series 2027-b --replace` ends it. Then nothing is fetched for a training of it any more, and a model that it trained and that had no test yet can never be published. First stop a training of it that runs, and delete a download for it: that one could still be trained on for a day. Whoever had left it gets the new notice and must leave the new series too;
- when the record of a series in the storage is damaged: it could be the last one. The trainings are refused then too. Look at that record, and if it is really damaged, delete it and announce a new series.

Announcing a series writes the end of the one before into its record (`ended_at`). So that one never comes back, also when the record of the newer one is lost.

After the site's storage was restored from its copy, a series without a published model is gone and needs a new announcement, under a new name: a choice to leave it may be lost.

The notice goes to everyone with accepted recordings who can sign in and whose recordings are not paused. Not used in the series is:

- whoever left their recordings out. They can do that from the notice on and at any time afterwards, and undo it until the first day of the series. It counts for this series only, for every training prepared after it. Every download reads this again, before and after it fetches the recordings. A model that is trained already is then handled by the model test;
- whoever got the notice less than 7 days before the first day, or not at all;
- anyone whose recordings are paused when they are fetched: they let their own time run out in a model test without an answer, and since then have not said that the recordings can be used again. They say it with the button "Use my recordings again" on the site, or by choosing to keep their recordings for later models after a no or a yes taken back in another model test. An answer about a model does not end the pause by itself, whatever it is. The site has the same rule, and both test suites run the same cases ([tests/pause-cases.json](tests/pause-cases.json), the same file as in the site's repository: change both together).

After a no to a model, a person's recordings are used in the next series, after its notice, unless they leave that series or delete their account. Announce a series when a training is really near: the rules on the minimum of speech and on the waiting time still apply on the day of the download.

The public model is trained on a Gcore GPU machine in the EU, which `quenya_tts.gcore` creates for one run and deletes afterwards, with its disk and IP, whether training worked, failed or was stopped. The volunteer recordings go straight from the recording site's storage to that machine, so they are deleted with it and fetched again for every run: volunteers whose account was deleted are left out automatically. What comes back is the release (artificial voice, if it passes the checks under [Releasing a model](#releasing-a-model)), watermarked samples, logs and `training.json`, which lists the recordings the model heard and the full ids of the volunteers who made them. The logs and `training.json` hold volunteers' ids: keep them private.

Before the first run:

1. Add the licence's full text to [MODEL_LICENSE.md](MODEL_LICENSE.md). Every run ends with a release (unless you pass `--no-release`), and `gcore train` creates no machine while that text is missing.
2. Add your SSH key in Gcore (Cloud > SSH keys).
3. Check that the default security group allows SSH (port 22).
4. Keep a dated copy of Gcore's data processing agreement. It is part of Gcore's terms, so there is nothing to sign.

Before every run, push your commit to GitHub: the machine trains with exactly that commit, not with changes you have not committed.

```
pip install gcore boto3 cryptography
export GCORE_API_KEY=...  GCORE_CLOUD_PROJECT_ID=...  GCORE_CLOUD_REGION_ID=...   # an EU region
export STORAGE_ENDPOINT=...  STORAGE_REGION=...  STORAGE_ACCESS_KEY_ID=...  STORAGE_SECRET_ACCESS_KEY=...  STORAGE_KEY=...
                                                         # the recording site's storage settings
python -m quenya_tts.gcore flavors                                                # GPU machines and prices
python -m quenya_tts.gcore train --series 2027-a --ssh-key-name my-mac -o ~/quenya-runs --max-hours 6
python -m quenya_tts.gcore cleanup                                                # anything left behind?
```

Before it pays for a machine, the script checks from the site's records that the first day of the series has come, that its notice is not too old, that a training is allowed now, and that enough volunteers are in. It fetches no recording for that. The download on the machine checks all of it again, and the shares of the speech.

The script refuses regions outside the EU, as the volunteers were promised. Every run has a hard time limit (`--max-hours`, 6 by default; about €17 at most on one H100):

- at the limit the script stops the run and deletes the machine;
- the machine also powers itself off at the limit, even if your computer sleeps or loses its connection;
- with `--watchdog` the machine deletes itself too, using a second API key (`GCORE_WATCHDOG_API_KEY`, give it an expiry date) that is kept only on the machine;
- `cleanup` lists any Quenya-TTS machine still there, and deletes it with `--yes`.

A run that ends with a release keeps 60 minutes of the limit for other work than training: 30 for the setup, 10 for the imitation check and 20 for the results. With the default of 6 hours it trains for about 300 minutes at most.

On the GPU machine:

- Everything the run writes, recordings and checkpoints included, goes to a disk encrypted with a key that exists only in memory. A machine that is only powered off, and not yet deleted, holds nothing readable.
- The run is two SSH sessions, and only the first gets the storage keys. It installs a few Ubuntu packages and the few Python packages pinned with their checksums in `requirements-fetch.txt`, downloads the recordings, and ends by taking away the user's right to become root.
- The second session installs the large Python packages, which are not pinned, and trains. It never gets the keys, and it first checks that nothing of the user can still become root. If Gcore lets you make a read-only key pair for the storage, use that one: the download only reads.
- What the large packages can still reach is the recordings and the names volunteers gave to be credited by, which the release needs. The download does not write e-mail addresses.
- Toucan's pretrained model and its voice generator are fetched at a fixed version and checked against their checksums (`quenya_tts/toucan.py`). In a run that ends with a release, Toucan's speaker encoder is too (`quenya_tts/imitation.py`): the run puts it in its place, checked, before the training. The other files Toucan fetches by itself and the phone recogniser are not pinned yet.
- Right after the download, and before any training, the run checks whether a model trained on these recordings could be released at all (the licence text, the size of the group, and enough speech from everyone for the imitation check), so that hours on a GPU are not spent for nothing.
- A model file that has not passed its checks yet stays on the encrypted disk, outside the folder that is copied back. The one exception is the checkpoint you ask for with `--keep-checkpoint`: it comes back also when the release is refused, it holds a volunteer's voice, and it is never to be published.
- Your computer sets the machine's SSH host key. It is not trusted at first contact.

**A test without a release.** A release needs at least 5 volunteers, and no option lifts that. To try a training with your own voice only, pass `--no-release` to `gcore train` (or to `quenya_tts.train`). It is for the maintainer's own voice and nobody else's: volunteers agreed only to the training of models that can be published later, and this one never can be. So it is refused when the data holds more than one volunteer, and so is every later training from its checkpoint or in its folder. The tools count the volunteers; they cannot tell whose voice the one is. On Gcore the count comes right after the download, before any training: once other volunteers have recordings that a training may use, such a run stops there. The rules about when a training may start stay the same, the notice included (`--series`): the site's texts make no exception for this test. The run makes no release and no samples; the logs and `training.json` come back, and the checkpoint if you add `--keep-checkpoint`. The model is marked as never publishable (`never_publish` in `training.json`). `publish` refuses it, and also every model trained from its checkpoint or in its folder, for good.

**A training that is repeated.** If someone said no in the model test, took their yes back or did not answer in their time, that model is not published. The training can be repeated without them. It needs no new notice:

```
python -m quenya_tts.gcore train --series 2027-a --without-test 2027-a-1a2b3c4d --ssh-key-name my-mac -o ~/quenya-runs
```

It takes the same recordings as the model of that test, without everyone who said no, took a yes back, is gone, left the series, or let their own time run out without an answer. No new people and no new recordings come in. It starts only once the test is closed, and it is refused when fewer than 5 volunteers are left, or one has more than half of the speech. The site closes a test at its daily step, once the outcome is no and nobody in it has time left. A deleted account or an ended invitation closes it sooner; whoever still had time then did not fail to answer: they stay in. The new model gets a test of its own, and everyone in it is asked again. Once a model of the series was published, or a newer series was announced, it cannot be repeated.

Each repeat costs up to about €17 for the machine and about 32 days. Silent people are only found in the model test, so expect repeats. For 10 volunteers, our estimate is that the first test ends with everyone's yes in about 35% of cases if each says yes with a chance of 90%, and in about 11% at 80%. On average that makes about 1.8 and 2.2 tests, counting only the cases that end in a publication, and only if people say yes more often after the first test: 97% and 95%. If 80% say yes in every test, about half of the projects with 10 volunteers never publish, and the others need about 2.5 tests. All these chances are assumed, not measured.

Training on volunteer recordings works only after a gated download. `python -m quenya_tts.volunteers download`:

- leaves out volunteers whose account was deleted, volunteers whose consent is older than the version the site requires now, and volunteers who did not tick the consent to training and testing (`train_and_test`). Consents under other names, from earlier terms, do not count. It also leaves out people whose invitation to the site was ended while their data was kept;
- with `--for-training --series <name>`, also leaves out recordings accepted fewer than `recording_wait_days` (30) days ago, and everyone who left that series, got no notice in time or is paused. It refuses before the first day of the series, and when the notice is too old. `--without-test <test>` repeats an earlier training of the series, as above. How many people are left out for each of these reasons is printed, never who;
- with `--for-training`, checks the size of the group right after the download, and then writes `training-allowed.json`, with the series, the list of the recordings it may train on and the full ids of their volunteers (private). Without that file nothing can be trained on the download. A single volunteer is let through, for a test with `--no-release`;
- with `--runs <folder>`, cleans what earlier Gcore runs brought back: kept checkpoints that may hold the voice of someone whose account was deleted since, kept checkpoints older than `--checkpoint-days` (90) in any case, and the released model file of runs that learned from someone who has since withdrawn their consent, or who has since taken back a consent to the publication of models under the terms of 2026-12-19 and before. It also deletes the released model file whose model test ended without a yes from everyone. While the test is open it stays, also after a no or a yes taken back, because that person can still change it;
- writes `rules.json`, the site's rules in force, and `volunteers.tsv`, one row per recording, with the name to credit the volunteer by. Neither says anything about publishing a model;
- deletes the prepared `Volunteers` corpus and its cache every time, so that a training never uses what an earlier download left behind;
- deletes the local copies it does not use any more (volunteers who are left out now, recordings in their waiting time), so that the folder holds exactly what may be trained on;
- deletes every model in `Models/` that learned from someone whose account was deleted since, the experimental one included: it goes by each model's `training.json` and the site's records, not by what the download folder happens to hold. A model you keep anywhere else is yours to delete.

`python -m quenya_tts.volunteers check [-o <folder>] [--runs <folder>]` does the looking and the deleting without the download: it reads the site's records and consents, fetches no recording, prints the same lines that start with `!!!`, and deletes what is local and may no longer be kept (copies, models, kept checkpoints and released model files, as above). Without `--runs` or `--release` it looks at no released model file, and says so. It leaves the prepared corpus alone unless it holds a clip of someone whose account was deleted since its recordings were fetched, and it does not touch the mark of an earlier download. It also names every released model file that did not pass both automatic checks, and deletes none for that. Use it right before you publish anything, and whenever the site e-mails you about a deletion.

`quenya_tts.train` writes a `training.json` into the model folder: which recordings the model was trained on, the full ids of the volunteers who made them (they are the ones to ask in step 2), and how much speech of each volunteer was really in the corpus. Keep it with the model, and private. A model folder that was trained in more than once counts as having heard everything any of its runs heard, so start a model you mean to release in a folder of its own.

A training refuses:

- the `Volunteers` corpus without a `training-allowed.json` younger than 24 hours: the site tells volunteers that a training fetches its recordings at most a day before it starts;
- a `training-allowed.json` that names no series, or one from before the first day of its series;
- a checkpoint or a model folder that heard recordings which are not in the download: whoever is left out now must not come back through an earlier model;
- `Volunteers` together with any other corpus, also through a checkpoint or a model folder that heard one;
- `--wandb` with the `Volunteers` corpus: it would send training logs of volunteers' voices to an outside service;
- a checkpoint (`--resume_checkpoint`) without a `training.json`, or with one from before recordings were noted. With one, the new model takes it over: the release must see everything the weights heard;
- a model folder that holds checkpoints without a `training.json`, or whose `training.json` cannot be read or is from before recordings were noted. Train in another folder (`--model_dir`), or delete that one.

`prepare_corpus` puts recordings from the site into the `Volunteers` corpus and no other, and puts nothing else into it.

#### When a volunteer withdraws

Volunteers can delete their account at any time, and the site's Privacy Notice promises them three things about what was already trained: the next model is trained without their recordings; a model that learned from them and is not published yet is not published (the first point of the list below deletes its file); and a published model that learned from them leaves the project's pages within one month. Copies other people already have cannot be recalled, and the notice says so.

You learn of it twice. The site e-mails its admins when an account with accepted recordings is deleted, with the date by which a published model must be gone. And every `volunteers download` or `volunteers check` in the two months after prints a line starting with `!!!` for each such withdrawal, with the same date. Then:

1. Run `python -m quenya_tts.volunteers check -o <folder> --runs <your runs folder>` (or the download, if you are about to train), with `--release <folder>` for each release you keep outside the runs folder: it deletes the local copies, the prepared corpus, the local models and the kept checkpoints that hold that voice, and the released model file (`release/quenya_tts.pt`) of every run or release that learned from it.
2. If a published model learned from those recordings (it was trained before the withdrawal), take it down from where you published it, by the date given, and say on that page that it was withdrawn at a volunteer's request.
3. Train and release again when you are ready: the new model has never heard that voice.

Under the site's terms of 2026-12-19 and before, a volunteer could also take back only their consent to the **publication of the models**. Those consents train nothing any more, and none of them is a yes to publishing a model now. If one was taken back, the tools still act on it: the `!!!` lines say so for two months, with the date by which a published model file that learned from them must be gone (audio already published with it may stay), and the next `check` or `download` with `--runs` deletes a model file prepared before that, however long ago it was (the samples made with it stay).

An account that the site deleted by itself is not a withdrawal of consent: because nobody used it for years, because its recordings stayed unused for 12 months, or because you ended the invitation. The first point of the list above applies, with one difference: the released model file is not deleted, because the tools do not know whether you published it. A line that starts with `!!!` names it instead:

- if that model is **not published yet, it never will be**: nobody is left to say yes to it. Delete the file, and train a new model without that person;
- if it is published, it may stay, unless the person had taken back their yes to it before: then the `!!!` lines go on saying by when it must be down. The person can still ask you to take it down. If they do, erase them once more on the server with the site's `admin.js erase`: that records the withdrawal, and both notices follow.

### Development: Kaggle

[notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb) trains on Kaggle's free GPU, for development and experiments on recordings you may use yourself (a Kaggle dataset). Volunteer recordings never go to Kaggle.

Training checkpoints are private: Toucan stores the voice of a training clip in them as the default voice. Never share `best.pt` or any other checkpoint; release models only with `quenya_tts.publish`.

## Releasing a model

Volunteers are promised that a released model does not speak with their voice. A release is prepared on the GPU machine as part of each run, from the run's own download. A release is not a publication: it is a model file that passed the checks below, and it still needs the yes of everyone in it ([the model test](#the-model-test)). To prepare one on another computer you need the checkpoint and a gated download of the same recordings the model was trained on. Both are copies of the volunteers' voices: delete them as soon as the release is written.

```
python -m quenya_tts.volunteers download -o ~/volunteers --for-training --series 2027-a
python -m quenya_tts.publish Models/ToucanTTS_Quenya/best.pt --voices ~/volunteers -o release/
```

The first command needs the storage settings; the second loads Toucan. Run them in two shells: Toucan, its packages and its model files are not loaded in a process that has the storage's keys, and `read`, `train` and `publish` stop and say so if `STORAGE_KEY` or `STORAGE_SECRET_ACCESS_KEY` is set. The same holds for the readings behind the site's *Listen* button: `volunteers references` makes them without the storage settings, and `volunteers references --upload` sends them afterwards, without loading a speech model. These readings, and the line the recorder reads when you press `l`, are made only with a published model: the pretrained Toucan model, never a model this project trained, so neither command takes `--model`.

`publish` compares the model with the volunteers in `--voices`, so that folder must be the download the model was trained on. To run only the checks that need no model, before any training: `python -m quenya_tts.publish --precheck --voices ~/volunteers`. They are 3 and 4 below, and whether the imitation check could be done: each volunteer needs a little more than 60 seconds of speech, in clips of 1.5 to 15 seconds.

`publish`:

1. refuses a model from a training with `--no-release`: it can never be published;
2. refuses a model trained on anything but the volunteer recordings, or on other recordings than the download in `--voices` (`training.json` lists them): otherwise the checks below would be about other people. It also refuses a `training.json` that does not name every volunteer behind those recordings: then nobody knows who must be asked;
3. refuses while [MODEL_LICENSE.md](MODEL_LICENSE.md) does not hold the licence's full text;
4. refuses a group that is too small: fewer than 5 volunteers, or one volunteer with more than 50% of the speech. These are hard limits, without exception. The site's rules (`minimum_volunteers` and `maximum_share_percent` in the download's `rules.json`) count only where they are stricter. The seconds of speech come from what the model was really trained on (`training.json` notes them, because `prepare_corpus` leaves out lines it cannot match to their text), or from the download's WAV files before any training (`--precheck`);
5. starts the voice comparison: it gives the model an artificial voice from Toucan's voice generator, and checks that this voice's speaker embedding is below SpeechBrain's same-speaker threshold (0.25) for every volunteer. `--threshold` can only make this stricter;
6. lets the model read six fixed Quenya sentences with that voice (the audio is not kept), and checks the speaker embedding of that audio in the same way. The random seed is fixed for each sentence, so that repeating the check on the same machine does not give another chance. If it is at or above the threshold for any volunteer, it deletes the model file and stops. A similarity that is not a number is never a pass, and neither is having nobody to compare with. Until this check and the next one are passed, the model file is in the system's temporary folder, never in the output folder;
7. does the imitation check ([quenya_tts/imitation.py](quenya_tts/imitation.py) says how): this model and the pretrained one it started from both read the same six sentences with three samples of each volunteer's voice, and the speaker encoder says how close each comes to other recordings of that volunteer. If this model comes more than 0.15 closer to anybody than the pretrained one, or if anything is missing, silent or not a number, the model file is deleted, and only the numbers and the reason are written next to the output folder (`release/` gives `release-test.json`). They name nobody. A refused model stays refused: do not check it again, on this machine or another, to get another result. Training again until one passes would make the check worthless. No option changes the limit. It comes from one small measurement with synthetic voices: look at it again with the first real model. In both checks a volunteer's voice is never compared with another volunteer's;
8. writes the model with the [model card](MODEL_CARD.md), the model licence (Open RAIL-M with use restrictions: no imitating real people), the volunteers' credits, and `voice.json`.

`voice.json` goes out with the model, so it holds a fixed list of fields and nothing else (`VOICE_FIELDS` in `quenya_tts/publish.py`): the voice, the numbers of both automatic checks, the number of volunteers, the largest share, the rules used, when the recordings were fetched, which corpora and how many recordings the model heard, and the SHA-256 of the model file. That hash names the exact file that step 2 is about. No volunteer's id is in it. Who is in the model is only in `training.json`, which stays private.

The last thing `publish` prints is always that the model is **not publishable yet**, and what is missing. `python -m quenya_tts.publish --check release/` prints the same for a finished release, read again from the disk, and ends with an error as long as anything it can see is missing, or is in the folder and does not belong to a release (a checkpoint, a recording, `training.json`): a release goes out whole. It cannot see the model test.

### The model test

Step 2 of the consent. Everyone whose recordings trained the model hears it on the site, and says yes or no to that exact file. `quenya_tts.model_tests` opens the test and works out its outcome. It needs the storage settings, loads no speech model, and prints numbers only, never who answered what. The model itself runs on a second private machine, which is started from the infrastructure repository ([quenya_tts/serve.py](quenya_tts/serve.py) is the program on it).

```
python -m quenya_tts.model_tests open --release ~/quenya-runs/<run>/release --series 2027-a
python -m quenya_tts.model_tests list
python -m quenya_tts.model_tests status --test 2027-a-1a2b3c4d
python -m quenya_tts.model_tests may-publish --release ~/quenya-runs/<run>/release
python -m quenya_tts.model_tests published --test 2027-a-1a2b3c4d
python -m quenya_tts.model_tests close --test 2027-a-1a2b3c4d       # --early: see below
```

- `open` refuses a release that did not pass both automatic checks as the file is now, and one whose private `training.json` is not in the folder above it. That file says whom to ask. It also refuses when somebody in the model can no longer sign in, or when somebody's recordings could not be used for the series at the time they were fetched. Whoever left the series after that is asked about the model like everyone else. It names the test after the series and the start of the model file's SHA-256. The site then e-mails everyone at its next daily step, once the test voice is ready. Each person has 30 days from that e-mail.
- `list` names the tests that are open now, with their dates and numbers. It changes nothing.
- `status` says how many were asked, heard the model, and said yes or no, and the verdict: `yes`, `no` or `open`. It is `yes` only when everybody said yes to this file, can still sign in, and has no days left. One no, one yes taken back, one account gone or one person silent to the end makes it `no`. A no does not end the test: everyone can go on listening and answering until their own days are over, and whoever said no or took back a yes can change it to yes until then.
- `may-publish` is the question to ask right before a publication. It reads everything again, from the storage and from the disk, and ends with an error unless all of it holds. It also refuses a `voice.json` that is not the one the test was opened with, and a yes from someone who never heard the model as far as the storage shows.
- `published` notes a publication, right after it, so that the site tells people. It is refused without a `yes`.
- `close` ends a test for good: its model is never published. It refuses while anybody in an open test still has time (never later than 60 days after the opening), and says how many they are and until when. `--early` closes it all the same: only for a model that must go for another reason, such as a breach or the end of the project. After a publication `close` notes that the model was taken down, without waiting.

The verdict is never stored. The site works it out too, and both test suites run the same cases ([tests/model-test-cases.json](tests/model-test-cases.json), the same file as in the site's repository: change both together).

**Right before you publish anything**, the model file or audio made with it, look again. A volunteer may have left since the recordings were fetched (`recordings_fetched_at` in `voice.json`):

1. On your computer, run `python -m quenya_tts.volunteers check --runs <your runs folder>`. Add `--release <its folder>` for each release you keep anywhere else. It fetches no recording.
2. Read the lines that start with `!!!`: each is something left to do. Lines about a withdrawal stop after two months, but a model file is judged whatever its age.
3. See if the model file is still there. If `check` deleted it, someone it learned from has withdrawn (or it is not known whom it learned from, see below), or its model test ended without everyone's yes: do not publish it. If a `!!!` line says that an account in it was deleted, do not publish it either.
4. Run `python -m quenya_tts.model_tests may-publish --release <the folder of the release>`. Publish only if it ends without an error. It also sees an invitation that was ended while the data was kept.
5. Right after the publication, run the `published` command that it prints.

When somebody takes back their yes to a **published** model, the site e-mails its admins, and every `check` and `download` prints a `!!!` line with the date by which the model must be gone from the project's pages: one month after. The model file on your computer is not deleted yet. Take the model down, then run `model_tests close`; the next `check` deletes the file.

For a release you keep outside the runs folder, put the run's `training.json` one folder above it, never inside it: it is private. Without that file nobody can be asked about the model, and `check` cannot know whom the model learned from. It then counts everyone, and deletes the model file after any withdrawal since the recordings were fetched.

### What is published, and when

**Today nothing can be published.** The notice, the imitation check and the model test are built, but not released: the licence text is missing, and no volunteer ever got a notice or a question through these tools.

The model file and audio made with it are published together, and nothing made with the model before. All of this is needed first:

1. Both automatic checks are passed, for that exact file: the voice comparison (5 and 6 above) and the imitation check (7). No volunteer listens to a model before.
2. Step 2, [the model test](#the-model-test). Everyone whose recordings trained the model hears it read sentences they type, and says yes or no to that exact file. **All must say yes.** One no, or no answer within 30 days, and the model is not published. Nothing is published before day 30, even if all said yes sooner. A yes never carries over to another model: after a new training everyone in it is asked again. If the account of someone in the model is gone, or their invitation was ended so that they can no longer sign in, it is not published, even if they had said yes before.
3. The project's data protection impact assessment (DPIA) is updated with the results.
4. There is a qualified data protection view on which test results let the model count as anonymous, what a withdrawal must do to a published model, and the risk that is left for the volunteers. The imitation check is too simple to lower the risk of imitation in the DPIA, which stays high. So the CNPD (Luxembourg's data protection authority) is consulted before the first publication.
5. There is a new decision to publish it.

A volunteer can take their yes back. Before the publication that stops the model. After it, the model leaves the project's pages within one month; audio already published stays, and copies that other people have cannot be recalled.

Audio made for the tests is never published. What volunteers type in the model test, and what they hear, is not stored.

Someone who has a sample of a volunteer's voice may be able to imitate it with a published model, as with other tools. The licence forbids it, and the checks cannot rule it out.

Everything the reader produces carries an inaudible AudioSeal watermark and an "AI-generated" label in the WAV metadata, as Article 50 of the EU AI Act requires for synthetic audio. Check a file with `python -m quenya_tts.watermark check file.wav`. `--no-watermark` exists only for audio that never leaves your computer.

## Master's thesis (2024)

This project is a Quenya Text-to-Speech (TTS) system created using [IMS-Toucan](https://github.com/DigitalPhonetics/IMS-Toucan). It is part of a master's thesis project for the MSc in Voice Technology at the [University of Groningen](https://www.rug.nl/). The demo audio can be found [here](https://annie-zhou1997.github.io/QuenyaTTS.github.io/).

This study evaluates the use of articulatory features as inputs for speech synthesis and examines the outcomes after applying transfer learning from models based on more resourced languages. The project utilizes the ToucanTTS system from the University of Stuttgart, which is based on the FastSpeech2 architecture and converts text into articulatory features for speech synthesis. A TTS system for Quenya was developed by fine-tuning three models using a 34-minute Quenya dataset: one for Finnish, one for English, and a multilingual model provided by ToucanTTS. The results showed that the Finnish fine-tuned model produced better speech quality than the English fine-tuned model, while the multilingual fine-tuned model produced the most natural and accurate speech.


### Acknowledgements
I would like to express my deepest gratitude to my supervisor, Ph.D. Candidate Phat Do, and Associate Professor Dr. Matt Coler, for their invaluable guidance throughout this project. My thanks also go to the original creators of the [IMS-Toucan](https://github.com/DigitalPhonetics/IMS-Toucan) system for providing such a convenient tool. Special thanks to the author of the book [Atanquesta](https://middangeard.org.uk/aglardh/atanquesta), whose open-source recordings were crucial to this project. I am also deeply grateful to [Glaemscrafu](https://glaemscrafu.jrrvf.com/english/index.html), a website rich with resources, particularly the recordings by Benjamin Babut and Bertrand Bellet. Additionally, I extend my gratitude to all the participants in the questionnaire survey and the Quenya enthusiasts who were willing to write detailed listening reports. Finally, I am deeply grateful to the volunteer speaker, Igor Marchenko. Despite your busy schedule leading up to graduation, you provided exceptionally high-quality recordings. You are the best classmate I have ever had.

### Experiment

_The thesis worked in a modified copy of an older Toucan, so the paths below refer to that copy, which is in the git history._

Based on the tutorial from the original repository, I have added Quenya language (qya) support in the `Preprocessing/TextFrontend.py` file and created the Quenya language G2P script, which is also located in the `Preprocessing` directory. The specific steps are as follows:

1. **Adding Quenya Language Support**:
    - Added support for the Quenya language in the `Preprocessing/TextFrontend.py` file.
    - Ensured the new language code (qya) correctly handles the special characters and phonetic rules of the Quenya language.

2. **Creating Quenya G2P Script**:
    - Developed a dedicated Quenya G2P script in the `Preprocessing` directory.
    - The script utilizes knowledge of Quenya phonology to convert text into phonemes and annotate stress.
    - It also considers some obsolete letters from early Quenya variants.

3. **Data Preprocessing**:
    - Manually segmented audio files using Audacity, ensuring each file is between 2 to 13 seconds long with accurate transcription texts.
    - Performed noise reduction on public recordings from Glæmscrafu using voicefixer.

4. **Model Training**:
    - Trained Finnish and English TTS models from scratch using the ToucanTTS system.
    - Used identical training configurations: batch size of 12, learning rate of 1e-3, and 80,000 training steps.
    - After training, generated 10 sentences not present in the training set and tested the word error rate (WER) using OpenAI’s Whisper.

5. **Fine-Tuning**:
    - Integrated the Quenya G2P script into the text front end of ToucanTTS and performed fine-tuning.
    - Fine-tuned the Finnish and English models using a learning rate of 1e-5, batch size of 6, and 6000 training steps.
    - Further fine-tuned using a multilingual pre-trained checkpoint developed with data from 12 languages: English, German, Spanish, Greek, Finnish, French, Russian, Hungarian, Dutch, Polish, Portuguese, and Italian, totaling 389 hours.
    - Averaged and consolidated the final three checkpoints into a single optimized checkpoint for inference.

6. **Evaluation**:
    - Assessed the quality of the synthesized speech using traditional Mean Opinion Score (MOS) evaluations and detailed listening reports.
    - Distributed surveys to Quenya enthusiasts and linguists, and invited two proficient Quenya speakers to identify specific errors in the generated sentences and provide detailed listening reports.
    - In the MOS evaluation, participants were provided with 9 sentences in 4 different versions: real human voice recordings, sentences fine-tuned from a multilingual model, sentences fine-tuned from Finnish, and sentences fine-tuned from English. Participants were not informed which voices were produced by humans and rated each sample on a scale from 1 to 5.
