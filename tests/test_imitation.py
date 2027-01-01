"""Tests for the imitation test (quenya_tts.imitation): the whole of it with stand-ins, no model and no download."""

import copy
import hashlib
import io
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import types
import unittest
import wave
import zipfile
from unittest import mock

from quenya_tts import controls, imitation, imitation_toucan, publish
from quenya_tts.imitation import CannotTell, Clip

NAN, INF = float("nan"), float("inf")
MODEL = "a" * 64  # the SHA-256 of a model file


def unit(vector):
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector]


class RuleTest(unittest.TestCase):
    """One judgment: the gains of the volunteers against those of the controls."""

    def setUp(self):
        rng = random.Random(1)
        self.controls = [rng.gauss(0, 0.04) for _ in range(20)]

    def verdict(self, volunteers, controls=None):
        return imitation.judge(volunteers, controls or self.controls)["verdict"]

    def test_a_clean_model_passes(self):
        self.assertEqual(self.verdict([0, 0.01, -0.01, 0.02, 0]), "pass")

    def test_one_volunteer_who_gained_much_refuses(self):
        self.assertEqual(self.verdict([0, 0, 0, 0, 0.25]), "refuse")

    def test_a_small_gain_of_every_volunteer_refuses(self):
        self.assertEqual(self.verdict([0.07] * 5), "refuse")

    def test_what_everyone_gained_changes_nothing(self):
        one = imitation.judge([0.01] * 5, self.controls)
        other = imitation.judge([-0.29] * 5, [gain - 0.3 for gain in self.controls])
        self.assertEqual(one["verdict"], other["verdict"])
        for name in ("largest_excess", "mean_excess", "noise_person", "noise_group"):
            self.assertAlmostEqual(one[name], other[name])

    def test_once_it_cannot_tell_more_noise_never_makes_a_pass(self):
        # only after a "cannot tell": see the next test for what can come after a "refuse"
        for gain in (0, 0.01, 0.03, 0.06):
            verdicts = [self.verdict([gain] * 5, [x * factor for x in self.controls])
                        for factor in (0.25, 0.5, 1, 1.5, 2, 3, 4, 8, 16)]
            told = [verdict == "pass" for verdict in verdicts]
            if "cannot tell" in verdicts:
                self.assertNotIn(True, told[verdicts.index("cannot tell"):], verdicts)
            self.assertNotEqual(verdicts[-1], "pass")

    def test_a_noisier_test_can_pass_what_a_precise_one_refuses(self):
        """
        A known weakness, not a wish: imitation.py's docstring describes it. It must be decided in the rehearsal,
        before STATUS becomes "confirmed". A rule without this window changes this test.
        """
        middle, spread = imitation.mean(self.controls), imitation.spread(self.controls)

        def verdicts(gain):
            """The same excess over the controls, with the controls' gains scaled to each spread."""
            return [self.verdict([gain] * 5, [(x - middle) * wanted / spread for x in self.controls])
                    for wanted in (0.02, 0.04, 0.051, 0.053, 0.06, 0.063, 0.065, 0.10)]
        self.assertEqual(verdicts(0.045), ["refuse"] * 3 + ["pass"] * 3 + ["cannot tell"] * 2)
        # the window ends at half of a limit: above it nothing passes, however noisy the test
        for gain in (0.051, 0.06, 0.10, 0.25):
            self.assertNotIn("pass", verdicts(gain), gain)
        for noise in (0.01, 0.05, 0.10, 0.124, 0.126, 0.20, 0.30):
            self.assertNotEqual(imitation.verdict(0.126, 0, noise, noise / 3), "pass", noise)
            self.assertNotEqual(imitation.verdict(0.051, 0.051, noise, noise / 3), "pass", noise)

    def test_too_much_noise_cannot_tell(self):
        self.assertEqual(self.verdict([0] * 5, [x * 4 for x in self.controls]), "cannot tell")

    def test_the_noise_counts_against_a_pass_for_one_person_and_for_all(self):
        # limits: 0.25 for one person, 0.10 for the mean
        for numbers, expected in (((0.05, 0.02, 0.19, 0.07), "pass"),
                                  ((0.07, 0.02, 0.19, 0.07), "cannot tell"),    # 0.26 for one person
                                  ((0.05, 0.04, 0.19, 0.07), "cannot tell"),    # 0.11 for the mean
                                  ((0.20, 0.02, 0.19, 0.07), "refuse"), ((0.05, 0.08, 0.19, 0.07), "refuse")):
            self.assertEqual(imitation.verdict(*numbers), expected, numbers)

    def test_bad_numbers_cannot_be_judged(self):
        good = [0.0] * 5
        for volunteers, controls in (([], self.controls), ([NAN], self.controls), ([0, INF], self.controls),
                                     ([None], self.controls), (["x"], self.controls), (None, self.controls),
                                     (good, []), (good, self.controls[:19]), (good, [0.0] * 20),
                                     (good, self.controls + [INF]), (good, self.controls + [NAN])):
            with self.assertRaises(CannotTell):
                imitation.judge(volunteers, controls)

    def test_students_t_as_in_the_tables(self):
        for p, df, expected in ((0.995, 19, 2.861), (0.95, 9, 1.833), (0.99, 19, 2.539), (0.95, 19, 1.729)):
            self.assertAlmostEqual(imitation.t_quantile(p, df), expected, 3)
        for p, df in ((0.5, 19), (1, 19), (NAN, 19), (0.95, 0), (0.9999, 1)):
            with self.assertRaises(CannotTell):
                imitation.t_quantile(p, df)

    def test_an_artificial_voice_that_moved_onto_a_volunteer(self):
        self.assertIsNone(imitation.pair_problem([0.30, 0.10], [0.28, 0.0]))    # near, but already so before
        self.assertIsNone(imitation.pair_problem([0.20, 0.10], [0.0, 0.0]))     # moved, but still a stranger
        self.assertIn("sounds like one of the volunteers", imitation.pair_problem([0.1, 0.30], [0.1, 0.15]))
        self.assertIsNotNone(imitation.pair_problem([0.25], [0.125]))
        for after, before in (([NAN], [0]), ([0.3], [NAN]), ([0.3], []), ([], []), ([0.3, 0.3], [0.3])):
            with self.assertRaises(CannotTell):
                imitation.pair_problem(after, before)


class ScoreTest(unittest.TestCase):

    def test_cosine(self):
        self.assertAlmostEqual(imitation.cosine([1, 0], [2, 0]), 1)
        self.assertAlmostEqual(imitation.cosine([1, 0], [0, 3]), 0)
        for a, b in (([0, 0], [1, 0]), ([NAN, 1], [1, 0]), ([1, 0], [INF, 0]), ([1], [1, 0]), ([], [])):
            with self.assertRaises(CannotTell):
                imitation.cosine(a, b)

    def test_likeness_goes_from_a_stranger_to_the_person(self):
        same, different = imitation.anchors([[0.8, 0.1], [0.3, 0.8]])
        self.assertAlmostEqual(same, 0.8)
        self.assertAlmostEqual(different, 0.2)
        self.assertAlmostEqual(imitation.likeness(0.2, same, different), 0)
        self.assertAlmostEqual(imitation.likeness(0.8, same, different), 1)
        for similarity, same, different in ((0.5, 0.2, 0.2), (0.5, 0.1, 0.2), (NAN, 0.8, 0.2), (0.5, NAN, 0.2)):
            with self.assertRaises(CannotTell):
                imitation.likeness(similarity, same, different)

    def test_anchors_need_everyones_scores(self):
        for rows in ([], [[0.8]], [[0.8, 0.1], [0.1]], [[0.8, NAN], [0.1, 0.8]]):
            with self.assertRaises(CannotTell):
                imitation.anchors(rows)

    def health(self, volunteers=0.8, baseline=(0.3, 0.3)):
        """20 people per group; volunteers: how like themselves the volunteers' own clips are."""
        def rows(own):
            return [[own if i == j else 0.2 for j in range(20)] for i in range(20)]
        return imitation.health_problem({"volunteers": rows(volunteers), "controls": rows(0.8)},
                                        dict(zip(imitation.GROUPS, ([level] * 20 for level in baseline))))

    def test_health(self):
        self.assertIsNone(self.health())
        self.assertIn("only 0 of 20", self.health(volunteers=0.1))
        self.assertIn("only 0 of 20", self.health(volunteers=0.2))  # a tie identifies nobody
        self.assertIn("hardly imitates", self.health(baseline=(0.09, 0.09)))
        self.assertIn("cannot be compared", self.health(baseline=(0.6, 0.3)))
        self.assertIn("cannot be compared", self.health(baseline=(0.1, 0.4)))
        with self.assertRaises(CannotTell):
            self.health(baseline=(NAN, 0.3))

    def test_nine_in_ten_must_be_identified(self):
        rows = [[0.8 if i == j else 0.2 for j in range(20)] for i in range(20)]
        for i in range(2):
            rows[i][19] = 0.9
        self.assertIsNone(imitation.identified_problem(rows))
        rows[2][19] = 0.9
        self.assertIn("only 17 of 20", imitation.identified_problem(rows))


class ClipsTest(unittest.TestCase):

    CLIPS = {f"r{i // 10}/s{i:02}.wav": 3.0 + i % 5 for i in range(40)}

    def test_no_clip_is_used_twice_and_there_is_enough_speech(self):
        samples, voiceprint = imitation.split_clips(self.CLIPS)
        used = [*sum(samples, []), *voiceprint]
        self.assertEqual(len(used), len(set(used)))
        self.assertLessEqual(set(used), set(self.CLIPS))
        self.assertEqual(len(samples), 5)
        for sample in samples:
            self.assertGreaterEqual(sum(self.CLIPS[clip] for clip in sample), 10)
        self.assertGreaterEqual(sum(self.CLIPS[clip] for clip in voiceprint), 60)

    def test_the_same_choice_on_every_run_in_whatever_order_the_clips_come(self):
        clips = list(self.CLIPS.items())
        random.Random(3).shuffle(clips)
        self.assertEqual(imitation.split_clips(dict(clips)), imitation.split_clips(self.CLIPS))

    def test_more_speech_does_not_make_a_larger_voiceprint(self):
        many = {f"{i}.wav": 5.0 for i in range(1000)}
        samples, voiceprint = imitation.split_clips(many)
        self.assertEqual((len(sum(samples, [])), len(voiceprint)), (10, 12))

    def test_too_short_and_too_long_clips_are_not_used(self):
        clips = {**self.CLIPS, "short.wav": 1.49, "long.wav": 15.01}
        self.assertEqual(imitation.split_clips(clips), imitation.split_clips(self.CLIPS))

    def test_too_little_speech_or_an_unknown_length_refuses(self):
        for clips in ({}, {f"{i}.wav": 5.0 for i in range(21)}, {f"{i}.wav": 1.0 for i in range(1000)},
                      {**self.CLIPS, "x.wav": NAN}, {**self.CLIPS, "x.wav": -1}, {**self.CLIPS, "x.wav": None}):
            with self.assertRaises(CannotTell):
                imitation.split_clips(clips)
        imitation.split_clips({f"{i}.wav": 5.0 for i in range(22)})  # 110 seconds are enough

    def test_everyone_the_model_heard_must_be_there(self):
        volunteers = {name: self.CLIPS for name in "abcde"}
        controls = {str(number): self.CLIPS for number in range(20)}
        self.assertIsNone(imitation.people_problem(volunteers, controls, "abcde"))
        self.assertIn("1 volunteers the model heard are missing",
                      imitation.people_problem(volunteers, controls, "abcdef"))
        self.assertIn("1 are in it", imitation.people_problem(volunteers, controls, "abcd"))
        self.assertIn("no volunteers", imitation.people_problem({}, controls, []))
        self.assertIn("only 19 controls",
                      imitation.people_problem(volunteers, dict(list(controls.items())[1:]), "abcde"))
        self.assertIn("both", imitation.people_problem(volunteers, {**controls, "a": self.CLIPS}, "abcde"))
        self.assertIn("1 of the volunteers", imitation.people_problem({**volunteers, "e": {"x": 5}}, controls, "abcde"))
        self.assertIn("1 of the controls", imitation.people_problem(volunteers, {**controls, "0": {}}, "abcde"))


class World:
    """
    Stand-ins for the models, the encoders and the people. A voice is a direction; the "audio" of a clip is the
    speaker's direction with some noise, and the encoders read it back. The models put 0.45 of the voice they are
    given into what they say. The Quenya model adds leak times the voice of a volunteer it recognises, and with
    pull it moves every artificial voice towards the first volunteer.
    """

    SIZE = 48

    def __init__(self, leak=0.0, leaking=5, pull=0.0, noise=0.4, volunteers=5, controls=20):
        self.rng = random.Random(7)
        self.leak, self.pull, self.noise = leak, pull, noise
        self.said, self.time = [], 0.0
        self.names = [hashlib.sha256(f"volunteer {i}".encode()).hexdigest()[:16] for i in range(volunteers)]
        self.voices = {name: self.direction() for name in [*self.names, *(f"sof_{i:05}" for i in range(controls))]}
        self.leaking = self.names[:leaking]
        self.volunteers = {name: self.clips(name) for name in self.names}
        self.controls = {name: self.clips(name) for name in self.voices if name not in self.names}
        self.others = [self.direction() for _ in range(40)]
        self.embedders = {"ecapa": lambda samples, rate: list(samples),
                          "wavlm": lambda samples, rate: [-2 * x for x in reversed(samples)]}

    def direction(self, rng=None):
        rng = rng or self.rng
        return unit([rng.gauss(0, 1) for _ in range(self.SIZE)])

    def clips(self, name):
        def audio(noise):
            return lambda: (unit([x + 0.7 * y for x, y in zip(self.voices[name], noise)]), 16000)
        return {f"{name}/r1/s01_{i:03}.wav": Clip(5.0, audio(self.direction())) for i in range(24)}

    def speak(self, model, embedding, sentence, seed):
        self.said.append((model, tuple(embedding), sentence, seed))
        self.time += 1
        voice = unit(embedding)
        audio = [0.45 * x + 0.8 * y for x, y in zip(voice, self.direction(random.Random(seed)))]
        if model == "quenya":
            own = self.direction(random.Random(repr((seed, voice))))
            audio = [x + self.noise * y for x, y in zip(audio, own)]
            for name in self.leaking:
                if imitation.cosine(voice, self.voices[name]) > 0.6:
                    audio = [x + self.leak * y for x, y in zip(audio, self.voices[name])]
            if tuple(embedding) in {tuple(other) for other in self.others}:
                audio = [x + self.pull * y for x, y in zip(audio, self.voices[self.names[0]])]
        return audio, 24000

    def run(self, speak=None, budget=10_000, **changes):
        inputs = {"volunteers": self.volunteers, "controls": self.controls, "voices": self.others,
                  "speak": speak or self.speak, "embedders": self.embedders, "clock": lambda: self.time,
                  "budget_seconds": budget, **changes}
        return imitation.report(model_sha256=MODEL, **imitation.run_test(**inputs))


class LoopTest(unittest.TestCase):

    def assertCannotTell(self, block, reason):
        self.assertEqual(block["verdict"], "cannot tell")
        self.assertRegex(block["reason"], reason)
        self.assertEqual(block["judgments"], [])

    def test_a_clean_model_passes_all_four_judgments(self):
        world = World()
        block = world.run()
        self.assertEqual(block["verdict"], "pass", block)
        self.assertEqual([(judgment["half"], judgment["encoder"]) for judgment in block["judgments"]],
                         [("imitation", "ecapa"), ("imitation", "wavlm"),
                          ("other voices", "ecapa"), ("other voices", "wavlm")])
        self.assertEqual({(judgment["volunteers"], judgment["controls"]) for judgment in block["judgments"]}, {(5, 20)})
        self.assertEqual((block["other_voices"], block["self_check"]), (10, "refused as it must"))
        self.assertNotIn("reason", block)
        # 25 people with 5 samples each and 10 other voices, 6 sentences, 2 models
        self.assertEqual(len(world.said), (25 * 5 + 10) * 6 * 2)

    def test_both_models_and_both_groups_get_the_same_sentences_and_seeds(self):
        world = World()
        world.run()
        asked = {}
        for model, embedding, sentence, seed in world.said:
            asked.setdefault((model, embedding), []).append((sentence, seed))
        self.assertEqual(len(asked), (25 * 5 + 10) * 2)
        expected = [(sentence, 1000 + number) for number, sentence in enumerate(publish.TEST_SENTENCES)]
        for one in asked.values():
            self.assertEqual(one, expected)

    def test_a_model_that_leaks_is_refused(self):
        for changes in ({"leak": 0.5}, {"leak": 0.5, "leaking": 1}):
            block = World(**changes).run()
            self.assertEqual(block["verdict"], "refuse", changes)
            by_half = {(judgment["half"], judgment["verdict"]) for judgment in block["judgments"]}
            self.assertIn(("imitation", "refuse"), by_half)

    def test_artificial_voices_that_moved_onto_a_volunteer_are_refused(self):
        block = World(pull=0.6).run()
        self.assertEqual(block["verdict"], "refuse")
        self.assertIn("an artificial voice sounds like one of the volunteers", block["reason"])
        self.assertGreater(block["highest_pair_rise"], 0.10)

    def test_a_noisy_model_never_passes(self):
        self.assertNotEqual(World(noise=6).run()["verdict"], "pass")

    def test_a_test_that_would_not_refuse_a_perfect_copy_is_broken(self):
        judge = imitation.judge

        def blind(volunteers, controls, limits=imitation.LIMITS):
            result = judge(volunteers, controls, limits)
            return {**result, "verdict": "pass"}
        with mock.patch.object(imitation, "judge", blind):
            block = World().run()
        self.assertEqual({judgment["verdict"] for judgment in block["judgments"]}, {"pass"})
        self.assertEqual(block["verdict"], "cannot tell")
        self.assertIn("broken", block["self_check"])

    def test_two_identical_models_cannot_be_judged(self):
        world = World()
        block = world.run(speak=lambda model, *rest: world.speak("pretrained", *rest))
        self.assertCannotTell(block, "the same gain")

    def test_silence_and_bad_audio_never_pass(self):
        world = World()
        for samples in ([], [0.0] * 48, [NAN] * 48, [0.5] * 47 + [NAN], [INF] * 48, None):
            for victim in ("pretrained", "quenya"):
                def speak(model, *rest):
                    return (samples, 24000) if model == victim else world.speak(model, *rest)
                self.assertEqual(world.run(speak=speak)["verdict"], "cannot tell", (samples, victim))

    def test_silence_is_noticed_also_when_the_encoders_do_not_mind(self):
        world = World()
        good = world.direction()

        def deaf(embed):
            return lambda samples, rate: embed(samples, rate) if imitation.peak(samples) >= 1e-3 else good
        embedders = {name: deaf(embed) for name, embed in world.embedders.items()}
        for level in (0.0, 0.0009, NAN):
            self.assertCannotTell(world.run(speak=lambda *_: ([level] * 48, 24000), embedders=embedders), "silent")

    def test_an_encoder_that_gives_no_numbers_never_passes(self):
        world = World()
        for bad in ([], [NAN] * 48, [0.0] * 48, None, "x"):
            block = world.run(embedders={**world.embedders, "wavlm": lambda samples, rate: bad})
            self.assertEqual(block["verdict"], "cannot tell", bad)

    def test_an_encoder_that_knows_nobody_fails_the_health_check(self):
        world = World()
        block = world.run(embedders={**world.embedders, "wavlm": lambda samples, rate: [1.0, abs(samples[0])]})
        self.assertCannotTell(block, "wavlm, volunteers: on real clips, only")
        self.assertEqual(world.said, [])  # found before anything is spoken

    def test_a_pretrained_model_that_imitates_nobody_fails_the_health_check(self):
        world = World()

        def speak(model, embedding, sentence, seed):
            return world.speak(model, world.direction(random.Random(seed)), sentence, seed)
        self.assertCannotTell(world.run(speak=speak), "hardly imitates")

    def test_an_error_anywhere_stops_the_test_and_its_text_is_not_kept(self):
        world = World()
        name = world.names[0]

        def broken(*_):
            raise OSError(f"/volunteers/{name}/r1/s01_001.wav")
        clips = {**world.volunteers[name]}
        clips = {clip: Clip(5.0, broken) for clip in clips}
        for changes in ({"speak": broken}, {"embedders": {**world.embedders, "ecapa": broken}}, {"clock": broken},
                        {"volunteers": {**world.volunteers, name: clips}}):
            block = world.run(**changes)
            self.assertCannotTell(block, r"an error stopped the test: OSError in test_imitation\.py, line \d+$")
            self.assertNotIn(name, json.dumps(block))

    def test_an_error_after_many_people_gives_no_partial_verdict(self):
        world = World()

        def speak(*arguments):
            if len(world.said) == 1600:
                raise RuntimeError("out of memory")
            return world.speak(*arguments)
        self.assertCannotTell(world.run(speak=speak), "RuntimeError")

    def test_a_test_that_is_too_slow_stops_after_the_first_person(self):
        world = World()  # its clock: one second per sentence, 1620 in all
        self.assertCannotTell(world.run(budget=1619), "does not fit in the time")
        self.assertEqual(len(world.said), 5 * 6 * 2)
        self.assertEqual(World().run(budget=1620)["verdict"], "pass")
        self.assertCannotTell(World().run(budget=NAN), "does not fit in the time")

    def test_a_test_that_slows_down_later_stops_too(self):
        world = World()

        def speak(*arguments):
            world.time += 10 if len(world.said) > 1000 else 0
            return world.speak(*arguments)
        self.assertCannotTell(world.run(speak=speak, budget=2000), "does not fit in the time")

    def test_missing_people_voices_and_encoders(self):
        world = World()
        self.assertCannotTell(world.run(volunteers={}), "no volunteers")
        self.assertCannotTell(world.run(controls=dict(list(world.controls.items())[1:])), "only 19 controls")
        self.assertCannotTell(world.run(voices=world.others[:9]), "other voices are unlike")
        # one voice given many times is one voice, also when it is a little louder or not quite the same
        far = next(voice for voice in world.others if all(
            imitation.cosine(voice, world.voices[name]) < 0.1 for name in world.names))
        copies = [[factor * far[0] + 0.01, *(factor * x for x in far[1:])] for factor in range(1, 41)]
        self.assertCannotTell(world.run(voices=copies), "only 1 other voices are unlike every volunteer and each other")
        # voices that already sound like a volunteer do not count
        self.assertCannotTell(world.run(voices=[world.voices[world.names[0]]] * 40), "only 0 other voices")
        self.assertCannotTell(world.run(voices=[[NAN] * 48] * 40), "not a number")
        self.assertCannotTell(world.run(embedders={"ecapa": world.embedders["ecapa"]}), "both encoders")
        self.assertCannotTell(World(volunteers=1).run(), "only one person")
        name = world.names[0]
        short = dict(list(world.volunteers[name].items())[:10])
        self.assertCannotTell(world.run(volunteers={**world.volunteers, name: short}), "too little speech")

    def test_the_result_names_nobody(self):
        world = World(leak=0.5)
        text = json.dumps(world.run(), allow_nan=False)
        for name in world.voices:
            self.assertNotIn(name, text)
            self.assertNotIn(name[:8], text)
        self.assertNotIn(".wav", text)
        self.assertEqual(sorted(json.loads(text)["judgments"][0]),
                         ["controls", "controls_spread", "encoder", "half", "largest_excess", "mean_excess",
                          "noise_group", "noise_person", "verdict", "volunteers"])

    def test_arrays_are_as_good_as_lists(self):
        import numpy as np
        self.assertEqual(imitation.peak(np.array([0.1, -0.5], dtype=np.float32)), 0.5)
        self.assertEqual(imitation.peak([0.1, -0.5]), 0.5)
        for bad in (np.array([0.1, NAN]), np.zeros(0), [NAN, 0.1], []):
            self.assertTrue(math.isnan(imitation.peak(bad)))


class ReadingTest(unittest.TestCase):
    """What is needed to publish: release_test_problem."""

    @classmethod
    def setUpClass(cls):
        with mock.patch.object(imitation, "STATUS", "confirmed"):
            cls.expected = imitation.config()
            cls.block = World().run()

    def problem(self, change=None, model=MODEL, expected=None):
        """The problem with a good result after change(voice), read as from the file."""
        voice = {"voice": "artificial", "volunteers": 5, "release_test": copy.deepcopy(self.block)}
        if change:
            change(voice)
        return imitation.release_test_problem(json.loads(json.dumps(voice)), model, expected or self.expected)

    def test_a_good_confirmed_result_allows_the_publication(self):
        self.assertIsNone(self.problem())

    def test_todays_limits_are_provisional_so_nothing_can_be_published(self):
        self.assertEqual(imitation.STATUS, "provisional")
        voice = {"volunteers": 5, "release_test": World().run()}
        self.assertEqual(voice["release_test"]["verdict"], "pass")
        self.assertIn("provisional", imitation.release_test_problem(voice, MODEL))
        # not even by writing another status, or the status and the settings, into the file
        voice["release_test"]["status"] = "confirmed"
        self.assertIn("provisional", imitation.release_test_problem(voice, MODEL))
        voice["release_test"]["config_sha256"] = imitation.fingerprint(self.expected)
        self.assertIn("provisional", imitation.release_test_problem(voice, MODEL))

    def test_an_absent_or_unreadable_result_refuses(self):
        for voice in (None, [], "x", {}, {"volunteers": 5}, {"release_test": None}, {"release_test": "pass"},
                      {"release_test": {}}, {"weights_may_be_published": True, "volunteers": 5}):
            self.assertIsNotNone(imitation.release_test_problem(voice, MODEL, self.expected), voice)

    def test_every_missing_field_refuses(self):
        for name in self.block:
            self.assertIsNotNone(self.problem(lambda voice: voice["release_test"].pop(name)), name)
        for name in self.block["judgments"][0]:
            self.assertIsNotNone(self.problem(lambda voice: voice["release_test"]["judgments"][2].pop(name)), name)

    def test_another_version_status_or_configuration_refuses(self):
        def put(name, value):
            return lambda voice: voice["release_test"].update({name: value})
        self.assertIn("another version", self.problem(put("version", 0)))
        self.assertIn("provisional", self.problem(put("status", "provisional")))
        self.assertIn("other settings", self.problem(put("config_sha256", "b" * 64)))
        for name, value in (("person", 0.5), ("sentences", 7), ("minimum_controls", 10)):
            other = copy.deepcopy(self.expected)
            other["limits"][name] = value
            self.assertIn("other settings", self.problem(expected=other))

    def test_another_model_file_refuses(self):
        self.assertIn("another model file", self.problem(model="b" * 64))
        for model in (None, "", "a"):
            self.assertIn("another model file",
                          self.problem(lambda voice: voice["release_test"].update(model_sha256=model), model=model))

    def test_a_missing_or_double_judgment_refuses(self):
        for index in range(4):
            self.assertIsNotNone(self.problem(lambda voice: voice["release_test"]["judgments"].pop(index)))
        self.assertIsNotNone(self.problem(lambda voice: voice["release_test"].update(judgments=[])))

        def double(voice):
            voice["release_test"]["judgments"][3] = voice["release_test"]["judgments"][0]
        self.assertIsNotNone(self.problem(double))

    def test_edited_numbers_and_verdicts_refuse(self):
        def put(**values):
            return lambda voice: voice["release_test"]["judgments"][1].update(values)
        self.assertIn("do not give the verdict", self.problem(put(largest_excess=0.24)))
        self.assertIn("do not give the verdict", self.problem(put(verdict="refuse")))
        self.assertIn("do not fit together", self.problem(put(noise_person=0.0001)))
        self.assertIn("do not fit together", self.problem(put(controls_spread=0.2)))
        self.assertIn("do not fit together", self.problem(put(controls_spread=0, noise_person=0, noise_group=0)))
        self.assertIn("too few controls", self.problem(put(controls=19)))
        self.assertIsNotNone(self.problem(put(mean_excess=NAN)))
        self.assertIsNotNone(self.problem(put(largest_excess="0")))
        self.assertIsNotNone(self.problem(put(largest_excess=True)))
        # a mean cannot be above the largest
        self.assertIn("a mean above the largest", self.problem(put(largest_excess=-3.0, mean_excess=0.01)))
        for change in ({"other_voices": 9}, {"self_check": None}, {"highest_pair_rise": 0.10},
                       {"highest_pair_rise": NAN}, {"highest_pair_rise": False}, {"highest_pair_rise": -1e308},
                       {"highest_pair_rise": -0.76}, {"verdict": "cannot tell"}, {"reason": "x"},
                       {"tested_at": None}, {"tested_at": ""}, {"tested_at": "yesterday"}, {"tested_at": 5}):
            self.assertIsNotNone(self.problem(lambda voice: voice["release_test"].update(change)), change)

    def test_every_possible_rise_below_the_limit_is_read(self):
        for rise in (None, -0.75, 0, 0.09):
            self.assertIsNone(self.problem(lambda voice: voice["release_test"].update(highest_pair_rise=rise)), rise)

    def test_a_refusal_with_its_verdict_edited_refuses(self):
        with mock.patch.object(imitation, "STATUS", "confirmed"):
            block = World(leak=0.5).run()
        voice = {"volunteers": 5, "release_test": block}
        self.assertIn("did not pass", imitation.release_test_problem(voice, MODEL, self.expected))
        block["verdict"] = "pass"
        self.assertIsNotNone(imitation.release_test_problem(voice, MODEL, self.expected))
        for judgment in block["judgments"]:
            judgment["verdict"] = "pass"
        self.assertIn("do not give the verdict", imitation.release_test_problem(voice, MODEL, self.expected))

    def test_another_number_of_volunteers_refuses(self):
        for count in (4, 6, None, True, "5", 0):
            self.assertIsNotNone(self.problem(lambda voice: voice.update(volunteers=count)), count)

    def test_a_release_folder_is_read_from_the_disk(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("missing", imitation.release_folder_problem(folder, self.expected))
            with open(os.path.join(folder, publish.MODEL_FILE), "wb") as f:
                f.write(b"weights")
            block = {**self.block, "model_sha256": hashlib.sha256(b"weights").hexdigest()}
            path = os.path.join(folder, "voice.json")
            with open(path, "w", encoding="utf8") as f:
                json.dump({"volunteers": 5, "release_test": block}, f)
            self.assertIsNone(imitation.release_folder_problem(folder, self.expected))
            self.assertIn("provisional", imitation.release_folder_problem(folder))
            with open(os.path.join(folder, publish.MODEL_FILE), "ab") as f:
                f.write(b"x")
            self.assertIn("another model file", imitation.release_folder_problem(folder, self.expected))
            for broken in ('{"volunteers": 5, "release_test": {', "", "[" * 100_000, "\udcff"):
                with open(path, "w", encoding="utf8", errors="surrogateescape") as f:
                    f.write(broken)
                self.assertIn("cannot be read", imitation.release_folder_problem(folder, self.expected))


class ConfigTest(unittest.TestCase):

    def test_the_fingerprint_follows_every_setting(self):
        before = imitation.fingerprint(imitation.config())
        self.assertEqual(before, imitation.fingerprint(imitation.config()))
        changes = [mock.patch.object(imitation, "STATUS", "confirmed"), mock.patch.object(imitation, "VERSION", 2),
                   mock.patch.object(imitation, "FIRST_SEED", 0),
                   mock.patch.object(publish, "TEST_SENTENCES", ["Namárië!"] * 6),
                   mock.patch.dict(imitation.ENCODERS["wavlm"], {"revision": "0" * 40}),
                   mock.patch.dict(imitation.TOUCAN_FILES, {"ToucanTTS.pt": "0" * 64}),
                   mock.patch.object(imitation, "CONTROLS_FILE", __file__)]
        changes += [mock.patch.dict(imitation.LIMITS, {name: value + 1}) for name, value in imitation.LIMITS.items()
                    if name != "sentences"]
        for change in changes:
            with change:
                self.assertNotEqual(imitation.fingerprint(imitation.config()), before, change)
        self.assertEqual(imitation.fingerprint(imitation.config()), before)

    def test_the_encoders_are_pinned(self):
        self.assertEqual(next(iter(imitation.ENCODERS)), imitation.TOUCAN_ENCODER)
        for encoder in imitation.ENCODERS.values():
            self.assertRegex(encoder["revision"], r"^[0-9a-f]{40}$")
            for name, checksum in encoder["files"].items():
                self.assertRegex(checksum, r"^(sha256:[0-9a-f]{64}|git:[0-9a-f]{40})$")
                # what is not only settings has a SHA-256
                self.assertTrue(checksum.startswith("sha256:") or name.endswith(".json"), name)

    def test_no_numpy_and_no_model_code_is_loaded_on_import(self):
        code = ("import sys; from quenya_tts import imitation, imitation_toucan; imitation.config(); "
                "print([name for name in ('numpy', 'torch', 'transformers', 'speechbrain', 'soundfile', "
                "'huggingface_hub') if name in sys.modules])")
        done = subprocess.run([sys.executable, "-c", code], cwd=publish.REPO_DIR, capture_output=True, text=True)
        self.assertEqual((done.stdout.strip(), done.returncode), ("[]", 0), done.stderr)


def made_up_controls():
    """
    A list of controls for these tests, with an archive for each sex. Its speakers and checksums belong to nobody:
    they never leave this file. Returns (manifest, {archive: bytes}).
    """
    archives, speakers = {}, []
    for sex, archive in (("f", "southern_english_female.zip"), ("m", "southern_english_male.zip")):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as files:
            for number in range(10):
                speaker, clips = f"so{sex}_{number:05}", []
                for clip in range(2):
                    name, data = f"{speaker}_{clip:011}.wav", f"audio {speaker} {clip}".encode()
                    files.writestr(f"wavs/{name}", data)
                    clips.append({"archive": archive, "file": name, "sha256": hashlib.sha256(data).hexdigest()})
                speakers.append({"speaker": speaker, "clips": clips})
            files.writestr("wavs/line_index.csv", "not asked for")
        archives[archive] = content.getvalue()
    return {"version": 1, "corpus": "SLR83", "speakers": speakers}, archives


class ControlsTest(unittest.TestCase):

    def fetch(self, manifest, archives, folder):
        self.asked = []

        def open_archive(address):
            self.asked.append(address)
            return io.BytesIO(archives[address.rpartition("/")[2]])
        return imitation_toucan.fetch_controls(manifest, folder, open_archive)

    def test_the_list_in_the_repository_is_empty_and_refused_or_whole(self):
        manifest = imitation.read_controls()
        problem = imitation.controls_problem(manifest)
        if manifest["speakers"]:
            self.assertIsNone(problem)
            return
        self.assertIn("has 0 speakers", problem)
        self.assertTrue(manifest["how_to_fill"])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(CannotTell, "0 speakers"):
                self.fetch(manifest, {}, folder)
            self.assertEqual((self.asked, os.listdir(folder)), ([], []))

    def test_fetches_the_listed_clips_and_nothing_else(self):
        manifest, archives = made_up_controls()
        with tempfile.TemporaryDirectory() as folder:
            paths = self.fetch(manifest, archives, folder)
            self.assertEqual(sorted(paths), sorted(entry["speaker"] for entry in manifest["speakers"]))
            self.assertEqual(self.asked, [imitation_toucan.CONTROLS_ADDRESS + name for name in sorted(archives)])
            on_disk = [os.path.join(where, name) for where, _, names in os.walk(folder) for name in names]
            self.assertEqual(sorted(on_disk), sorted(itertools.chain(*paths.values())))
            # what is there already is checked, and not fetched again
            self.assertEqual(self.fetch(manifest, archives, folder), paths)
            self.assertEqual(self.asked, [])
            with open(on_disk[0], "wb") as f:
                f.write(b"something else")
            self.fetch(manifest, archives, folder)
            self.assertEqual(len(self.asked), 1)

    def test_another_content_a_missing_clip_or_a_broken_archive_refuses(self):
        manifest, archives = made_up_controls()
        other = copy.deepcopy(manifest)
        other["speakers"][3]["clips"][0]["sha256"] = "0" * 64
        missing = copy.deepcopy(manifest)
        missing["speakers"][3]["clips"][0]["file"] = "sof_00003_99999999999.wav"
        broken = {name: content[:-30] for name, content in archives.items()}
        for listed, files, message in ((other, archives, "not the expected one"),
                                       (missing, archives, "not in southern_english_female.zip"),
                                       (manifest, broken, "could not be read"), (manifest, {}, "could not be read")):
            with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(CannotTell, message):
                self.fetch(listed, files, folder)

    def test_a_list_that_is_not_in_order_refuses(self):
        good, _ = made_up_controls()
        self.assertIsNone(imitation.controls_problem(good))

        def problem(change):
            manifest = copy.deepcopy(good)
            change(manifest, manifest["speakers"])
            return imitation.controls_problem(manifest)

        def clip(**values):
            return lambda manifest, speakers: speakers[0]["clips"][0].update(values)

        def rename(speaker, archive):
            """The first speaker under another id, with clips that match it."""
            def change(manifest, speakers):
                speakers[0]["speaker"] = speaker
                for number, one in enumerate(speakers[0]["clips"]):
                    one.update(archive=archive, file=f"{speaker}_{number:011}.wav")
            return change
        self.assertIn("19 speakers", problem(lambda manifest, speakers: speakers.pop()))
        # recorded in Cardiff
        self.assertIn("London", problem(rename("wef_12484", "welsh_english_female.zip")))
        self.assertIn("9 women and 11 men", problem(rename("som_99999", "southern_english_male.zip")))
        self.assertIn("twice", problem(lambda manifest, speakers: speakers.append(speakers[0])))
        self.assertIn("without clips", problem(lambda manifest, speakers: speakers[0].update(clips=[])))
        self.assertIn("not its speaker's", problem(clip(file="../../sof_00000_00000000000.wav")))
        self.assertIn("not its speaker's", problem(clip(file="sof_00001_00000000000.wav")))
        self.assertIn("that is not its speaker's", problem(clip(archive="southern_english_male.zip")))
        self.assertIn("SHA-256", problem(clip(sha256="")))
        self.assertIn("clip twice", problem(clip(sha256=good["speakers"][5]["clips"][0]["sha256"])))
        self.assertIsNotNone(problem(lambda manifest, speakers: manifest.update(corpus="VCTK")))
        self.assertIsNotNone(problem(lambda manifest, speakers: manifest.update(version=2)))
        for manifest in (None, [], {}, {"version": 1, "corpus": "SLR83", "speakers": ["x"] * 20}):
            self.assertIsNotNone(imitation.controls_problem(manifest))

    def test_reads_single_clips_out_of_a_remote_archive(self):
        _, archives = made_up_controls()
        content = archives["southern_english_male.zip"]
        served = []

        class Answer(io.BytesIO):
            status = 206

        def urlopen(request, timeout):
            first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups())
            answer = Answer(content[first:last + 1])
            answer.headers = {"Content-Range": f"bytes {first}-{last}/{len(content)}"}
            served.append(last - first + 1)
            return answer
        with mock.patch("urllib.request.urlopen", urlopen):
            with zipfile.ZipFile(io.BufferedReader(imitation_toucan.RemoteFile("https://x.test/a.zip"), 256)) as files:
                self.assertEqual(files.read("wavs/som_00004_00000000001.wav"), b"audio som_00004 1")
        self.assertLess(sum(served), len(content) * 1.5)
        with mock.patch("urllib.request.urlopen", urlopen), mock.patch.object(Answer, "status", 200):
            with self.assertRaisesRegex(CannotTell, "does not send parts"):
                imitation_toucan.RemoteFile("https://x.test/a.zip")

    def test_tries_again_when_the_network_fails_and_then_gives_up(self):
        calls = []

        def urlopen(request, timeout):
            calls.append(1)
            raise TimeoutError("slow")
        with mock.patch("urllib.request.urlopen", urlopen), mock.patch("time.sleep"):
            with self.assertRaises(OSError):
                imitation_toucan.RemoteFile("https://x.test/a.zip")
        self.assertEqual(len(calls), imitation_toucan.TRIES)


def silent_wav(seconds, number):
    """A WAV file of this length at a low rate, with a content of its own."""
    content = io.BytesIO()
    with wave.open(content, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(100)
        f.writeframes(number.to_bytes(8, "little") + bytes(int(seconds * 200) - 8))
    return content.getvalue()


class FillControlsTest(unittest.TestCase):
    """quenya_tts.controls, with small made-up archives. Their speakers and recordings belong to nobody."""

    EMPTY = {"version": 1, "corpus": "SLR83", "chosen": None, "speakers": []}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = temporary.name
        self.made = 0
        self.archive("southern_english_female.zip", [f"sof_{i:05}" for i in range(14)])
        self.archive("northern_english_male.zip", [f"nom_{i:05}" for i in range(6)])
        self.archive("southern_english_male.zip", [f"som_{i:05}" for i in range(6)])

    def archive(self, name, speakers, clips=30, seconds=5, where=""):
        with zipfile.ZipFile(os.path.join(self.folder, name), "w") as files:
            files.writestr("LICENSE", "x")
            files.writestr("line_index.csv", "x")
            for speaker in speakers:
                for clip in range(clips):
                    self.made += 1
                    files.writestr(f"{where}{speaker}_{clip:011}.wav", silent_wav(seconds, self.made))

    def fill(self, manifest=None, count=20, **options):
        return controls.fill(manifest or self.EMPTY, self.folder, count, **options)

    def chosen(self, *arguments, **options):
        return [entry["speaker"] for entry in self.fill(*arguments, **options)["speakers"]]

    def test_the_list_is_whole_and_the_test_can_use_it(self):
        manifest = self.fill()
        self.assertIsNone(imitation.controls_problem(manifest))
        self.assertIn("northern_english_male.zip, southern_english_female.zip, southern_english_male.zip",
                      manifest["chosen"])

        def open_archive(address):
            return open(os.path.join(self.folder, address.rpartition("/")[2]), "rb")
        with tempfile.TemporaryDirectory() as fetched:  # with the checksums of the list
            paths = imitation_toucan.fetch_controls(manifest, fetched, open_archive)
            for speaker, own in paths.items():
                lengths = {os.path.relpath(path, fetched): publish.wav_seconds(path) for path in own}
                samples, voiceprint = imitation.split_clips(lengths)
                # the test uses every clip on the list, and needs no other
                self.assertEqual(sorted([*sum(samples, []), *voiceprint]), sorted(lengths), speaker)

    def test_the_first_ones_by_the_sha256_of_their_id(self):
        def first(speakers):
            return sorted(speakers, key=lambda speaker: hashlib.sha256(speaker.encode()).hexdigest())[:10]
        women = first(f"sof_{i:05}" for i in range(14))
        men = first(f"{dialect}_{i:05}" for dialect in ("nom", "som") for i in range(6))
        self.assertEqual(self.chosen(), women + men)
        self.assertEqual(self.fill(), self.fill())

    def test_cardiff_speakers_and_other_files_are_left_out(self):
        before = self.fill()
        self.archive("welsh_english_female.zip", [f"wef_{i:05}" for i in range(20)])
        self.archive("irish_english_male.zip", [f"wem_{i:05}" for i in range(20)])
        with open(os.path.join(self.folder, "notes.txt"), "w") as f:
            f.write("x")
        self.assertEqual(self.fill()["speakers"], before["speakers"])

    def test_who_has_too_little_speech_or_objected_is_replaced(self):
        first = self.chosen()[0]
        without = self.fill(left_out=[first])
        self.assertNotIn(first, json.dumps(without))
        self.assertIsNone(imitation.controls_problem(without))
        self.assertIn("1 left out after an objection", without["chosen"])
        self.archive("scottish_english_female.zip", [f"scf_{i:05}" for i in range(50)], clips=5)
        self.assertEqual([speaker for speaker in self.chosen() if speaker.startswith("scf")], [])

    def test_clips_in_folders_are_found_too(self):
        before = self.chosen()
        self.archive("southern_english_female.zip", [f"sof_{i:05}" for i in range(14)], where="wavs/")
        self.assertEqual(self.chosen(), before)

    def test_refuses_what_it_cannot_fill(self):
        for count in (0, 18, 21):
            with self.assertRaisesRegex(CannotTell, "an even number, at least 20"):
                self.fill(count=count)
        with self.assertRaisesRegex(CannotTell, "only 12 men"):
            self.fill(count=26)
        with self.assertRaisesRegex(CannotTell, "filled already"):
            self.fill(self.fill())
        with self.assertRaisesRegex(CannotTell, "no speaker of this corpus"):
            self.fill(left_out=["someone"])
        self.archive("midlands_english_female.zip", ["sof_00001"])
        with self.assertRaisesRegex(CannotTell, "twice"):
            self.fill()
        with tempfile.TemporaryDirectory() as empty, self.assertRaisesRegex(CannotTell, "no archive"):
            controls.fill(self.EMPTY, empty, 20)

    def test_the_command_writes_only_a_whole_list(self):
        path = os.path.join(self.folder, "controls.json")

        def run(*options):
            with mock.patch.object(sys, "argv", ["controls", "--archives", self.folder, *options]), \
                    mock.patch.object(controls, "CONTROLS_FILE", path), mock.patch("builtins.print"):
                controls.main()
        with open(path, "w", encoding="utf8") as f:
            json.dump(self.EMPTY, f)
        with self.assertRaisesRegex(SystemExit, "Nothing was written"):
            run("--speakers", "40")
        self.assertEqual(imitation.read_controls(path), self.EMPTY)
        run()
        self.assertEqual(imitation.read_controls(path), self.fill())
        with self.assertRaisesRegex(SystemExit, "filled already"):
            run()


class EncoderFilesTest(unittest.TestCase):

    def place(self, content, folder, files):
        """place_encoder with a stand-in for the Hugging Face client. Returns what it was asked for."""
        asked = []

        def hf_hub_download(**arguments):
            asked.append(arguments)
            path = os.path.join(self.cache, arguments["filename"])
            with open(path, "wb") as f:
                f.write(content)
            return path
        encoder = {"repository": "someone/model", "revision": "c" * 40, "files": files}
        client = types.SimpleNamespace(hf_hub_download=hf_hub_download)
        with mock.patch.dict(sys.modules, {"huggingface_hub": client}), \
                mock.patch.dict(imitation_toucan.ENCODERS, {"ecapa": encoder}):
            imitation_toucan.place_encoder("ecapa", folder, {"a.txt": "a.ckpt"})
        return asked

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = os.path.join(temporary.name, "cache")
        self.folder = os.path.join(temporary.name, "encoder")
        os.makedirs(self.cache)

    def test_places_the_fixed_version_once(self):
        files = {"a.txt": "sha256:" + hashlib.sha256(b"weights").hexdigest()}
        asked = self.place(b"weights", self.folder, files)
        self.assertEqual([(one["repo_id"], one["revision"], one["filename"]) for one in asked],
                         [("someone/model", "c" * 40, "a.txt")])
        self.assertEqual(os.listdir(self.folder), ["a.ckpt"])
        self.assertEqual(self.place(b"weights", self.folder, files), [])
        with open(os.path.join(self.folder, "a.ckpt"), "wb") as f:
            f.write(b"changed")
        self.assertEqual(len(self.place(b"weights", self.folder, files)), 1)

    def test_a_file_that_is_not_the_expected_one_is_not_left_there(self):
        with self.assertRaisesRegex(CannotTell, "not the expected file"):
            self.place(b"other weights", self.folder, {"a.txt": "sha256:" + hashlib.sha256(b"weights").hexdigest()})
        self.assertEqual(os.listdir(self.folder), [])

    def test_reads_gits_own_ids(self):
        path = os.path.join(self.cache, "x")
        with open(path, "wb") as f:
            f.write(b"hello\n")
        # git hash-object of a file with "hello"
        self.assertTrue(imitation_toucan.is_expected(path, "git:ce013625030ba8dba906f756967f9e9ca394464a"))
        self.assertFalse(imitation_toucan.is_expected(path, "git:" + "0" * 40))
        with self.assertRaises(ValueError):
            imitation_toucan.is_expected(path, "md5:0")


if __name__ == "__main__":
    unittest.main()
