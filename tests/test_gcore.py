"""Tests for quenya_tts.gcore, with a fake Gcore client: no account or machine needed."""

import base64
import datetime
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from quenya_tts import gcore, imitation

try:
    import yaml  # only to check that cloud-init can read the user data; not needed by gcore
except ImportError:
    yaml = None

PRIVATE = ("-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\nAAAAC3NzaC1lZDI1NTE5\n"
           "-----END OPENSSH PRIVATE KEY-----\n")
PUBLIC = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExample quenya-tts-machine"


def flavor(name, model, count, disabled=False):
    return NS(name=name, disabled=disabled, hardware_properties=NS(gpu_model=model, gpu_count=count))


def image(id, distro, version, driver="550", status="active", day=1):
    return NS(id=id, name=f"{distro}-{version}", os_distro=distro, os_version=version, gpu_driver=driver,
              status=status, created_at=datetime.datetime(2026, 1, day))


class FakeClusters:
    def __init__(self, fail_poll=False):
        self.created, self.deleted, self.fail_poll = [], [], fail_poll
        self.servers = NS(list=lambda cluster_id: [NS(ip_addresses=["2a03::1", "203.0.113.7"])])

    def create(self, **kwargs):
        self.created.append(kwargs)
        return NS(tasks=["task-1"])

    def list(self):
        return [NS(id="c-1", name=self.created[-1]["name"])] if self.created else []

    def delete_and_poll(self, cluster_id, **kwargs):
        self.deleted.append((cluster_id, kwargs))


class FakeClient:
    def __init__(self, fail_poll=False):
        self.clusters = FakeClusters()
        poll = (lambda task: (_ for _ in ()).throw(TimeoutError("still creating"))) if fail_poll else \
            (lambda task: NS(created_resources=NS(clusters=["c-1"])))
        self.cloud = NS(gpu_virtual=NS(clusters=self.clusters), tasks=NS(poll=poll))


class PickTest(unittest.TestCase):

    def test_flavor_with_one_enabled_gpu_of_the_model(self):
        flavors = [flavor("8xh100", "H100", 8), flavor("1xh100-off", "H100", 1, disabled=True),
                   flavor("1xl40s", "L40S", 1), flavor("1xh100", "NVIDIA H100", 1)]
        self.assertEqual(gcore.pick_flavor(flavors, "H100"), "1xh100")
        self.assertEqual(gcore.pick_flavor(flavors, "L40S"), "1xl40s")
        self.assertIsNone(gcore.pick_flavor(flavors, "A100"))

    def test_newest_ubuntu_image_with_a_gpu_driver(self):
        images = [image("old", "ubuntu", "22.04"), image("new", "ubuntu", "24.04"),
                  image("nodriver", "ubuntu", "26.04", driver=None), image("deb", "debian", "13")]
        self.assertEqual(gcore.pick_image(images), "new")
        self.assertIsNone(gcore.pick_image([image("deb", "debian", "13")]))


class RegionTest(unittest.TestCase):

    def test_only_eu_regions(self):
        for country in ("LU", "Luxembourg", "pt", "Finland"):
            self.assertTrue(gcore.in_eu(country), country)
        for country in ("GB", "United Kingdom", "KR", "South Korea", "", None):
            self.assertFalse(gcore.in_eu(country), country)


class ScriptsTest(unittest.TestCase):

    def test_machine_powers_off_at_the_limit_from_boot(self):
        text = gcore.user_data(6.5, PRIVATE, PUBLIC)
        self.assertTrue(text.startswith("#cloud-config\n"))
        self.assertIn('  - ["shutdown", "-P", "+390", "Quenya-TTS: time limit reached"]\n', text)

    def test_machine_gets_the_host_key_of_the_run(self):
        text = gcore.user_data(6, PRIVATE, PUBLIC + "\n")
        self.assertIn("ssh_deletekeys: true\n", text)
        self.assertIn("  ed25519_private: |\n    -----BEGIN OPENSSH PRIVATE KEY-----\n"
                      "    b3BlbnNzaC1rZXktdjEAAAAA\n", text)
        self.assertIn(f'  ed25519_public: "{PUBLIC}"\n', text)

    @unittest.skipUnless(yaml, "PyYAML is not installed")
    def test_user_data_is_valid_cloud_config(self):
        config = yaml.safe_load(gcore.user_data(6, PRIVATE, PUBLIC))
        self.assertEqual(config["runcmd"], [["shutdown", "-P", "+360", "Quenya-TTS: time limit reached"]])
        self.assertEqual(config["ssh_keys"], {"ed25519_private": PRIVATE, "ed25519_public": PUBLIC})
        self.assertIs(config["ssh_deletekeys"], True)
        self.assertEqual(config["ssh_genkeytypes"], [])

    def test_known_hosts_line(self):
        self.assertEqual(gcore.known_hosts_line("203.0.113.7", PUBLIC + "\n"),
                         "203.0.113.7 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExample\n")

    @unittest.skipUnless(shutil.which("ssh-keygen"), "ssh-keygen is not installed")
    def test_a_new_host_key_for_each_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            private, public = gcore.make_host_key(tmp)
            self.assertIn("BEGIN OPENSSH PRIVATE KEY", private)
            self.assertTrue(public.startswith("ssh-ed25519 "))
            with tempfile.TemporaryDirectory() as other:
                self.assertNotEqual(gcore.make_host_key(other)[1], public)
            # the known_hosts line names the key ssh-keygen made
            known_hosts = os.path.join(tmp, "known_hosts")
            with open(known_hosts, "w") as f:
                f.write(gcore.known_hosts_line("203.0.113.7", public))
            found = subprocess.run(["ssh-keygen", "-F", "203.0.113.7", "-f", known_hosts], capture_output=True,
                                   text=True)
            self.assertEqual(found.returncode, 0)
            self.assertIn(public.split()[1], found.stdout)

    def test_only_the_known_host_key_is_accepted(self):
        command = gcore.ssh_command("ubuntu", "203.0.113.7", "/tmp/k", "true")
        self.assertIn("StrictHostKeyChecking=yes", command)
        self.assertIn("UserKnownHostsFile=/tmp/k", command)
        self.assertIn("GlobalKnownHostsFile=/dev/null", command)
        self.assertNotIn("StrictHostKeyChecking=accept-new", command)
        self.assertEqual(command[-2:], ["ubuntu@203.0.113.7", "true"])

    def test_settings_are_quoted(self):
        text = gcore.run_input("echo run\n", {"STORAGE_SECRET_ACCESS_KEY": "a'b; rm -rf /", "STEPS": 10})
        self.assertIn("export STEPS=10\n", text)
        self.assertIn("export STORAGE_SECRET_ACCESS_KEY='a'\"'\"'b; rm -rf /'\n", text)
        self.assertTrue(text.endswith("run() {\necho run\n\n}\nrun < /dev/null\n"))

    def test_watchdog_deletes_the_machine_with_its_disk_and_ip(self):
        text = gcore.watchdog_script("key'1", 11, 22, "c-1", 3600)
        self.assertIn("/cloud/v3/gpu/virtual/11/22/clusters/c-1?all_floating_ips=true", text)
        self.assertIn("all_volumes=true", text)
        self.assertIn("--on-active=3600", text)
        self.assertNotIn("key'1 ", text)  # quoted, not bare

    def test_cleanup_only_touches_our_machines(self):
        clusters = [NS(name="quenya-tts-20261018-2200"), NS(name="other")]
        self.assertEqual([c.name for c in gcore.left_over(clusters)], ["quenya-tts-20261018-2200"])


class MachineTest(unittest.TestCase):

    def test_creates_and_always_deletes(self):
        client = FakeClient()
        with self.assertRaises(RuntimeError):
            with gcore.Machine(client, "1xh100", "img", "my-mac", 6, (PRIVATE, PUBLIC)) as machine:
                self.assertEqual(machine.ip, "203.0.113.7")
                raise RuntimeError("training failed")
        created = client.clusters.created[0]
        self.assertTrue(created["name"].startswith(gcore.NAME_PREFIX))
        self.assertEqual(created["tags"], gcore.TAGS)
        settings = created["servers_settings"]
        self.assertTrue(settings["volumes"][0]["delete_on_termination"])
        data = base64.b64decode(settings["user_data"]).decode()
        self.assertIn('"shutdown", "-P", "+360"', data)
        self.assertIn(PUBLIC, data)
        self.assertEqual(client.clusters.deleted,
                         [("c-1", {"all_floating_ips": True, "all_reserved_fixed_ips": True, "all_volumes": True})])

    def test_deletes_a_machine_that_failed_to_come_up(self):
        client = FakeClient(fail_poll=True)
        with self.assertRaises(TimeoutError):
            with gcore.Machine(client, "1xh100", "img", "my-mac", 6, (PRIVATE, PUBLIC)):
                self.fail("should not get here")
        self.assertEqual([cluster_id for cluster_id, _ in client.clusters.deleted], ["c-1"])


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class CommitTest(unittest.TestCase):

    def git(self, repo, *args):
        # not signed, whatever the settings of the person who runs the tests: a signature may wait for a password
        return subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.org",
                               "-c", "commit.gpgsign=false", *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def test_the_commit_of_the_checkout(self):
        with tempfile.TemporaryDirectory() as repo:
            self.git(repo, "init", "-q")
            with open(os.path.join(repo, "a.txt"), "w") as f:
                f.write("a\n")
            self.git(repo, "add", "a.txt")
            self.git(repo, "commit", "-q", "-m", "a")
            self.assertEqual(gcore.local_commit(repo), self.git(repo, "rev-parse", "HEAD"))
            self.assertRegex(gcore.local_commit(repo), "^[0-9a-f]{40}$")

    def test_not_a_checkout(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit):
            gcore.local_commit(folder)


class CopyBackTest(unittest.TestCase):

    def run_on(self, scp_result, no_release=False, hours=1, without_test=None):
        """What run_on returns when both sessions on the machine worked and scp ended with this exit code."""
        args = NS(user="ubuntu", watchdog=False, branch="b", steps=10, batch_size=1, keep_checkpoint=False,
                  no_release=no_release, series="s1", without_test=without_test)
        commands = []
        self.sent = []

        def run(command, **kwargs):
            commands.append(command[0])
            if command[0] == "ssh":
                self.sent.append(kwargs["input"])
            return NS(returncode=scp_result if command[0] == "scp" else 0)
        with tempfile.TemporaryDirectory() as tmp, mock.patch("quenya_tts.gcore.subprocess.run", run), \
                mock.patch("quenya_tts.gcore.wait_for_ssh"), mock.patch("sys.stderr"), \
                mock.patch.dict(os.environ, {name: "x" for name in gcore.STORAGE_SETTINGS}):
            worked = gcore.run_on(NS(ip="203.0.113.7", host_key=(PRIVATE, PUBLIC)), args, FakeClient(),
                                  time.time() + hours * 3600, os.path.join(tmp, "out"), tmp, "0123abcd" * 5)
        self.assertEqual(commands.count("scp"), 1)
        return worked

    def test_a_run_whose_results_were_not_copied_back_has_failed(self):
        self.assertTrue(self.run_on(0))
        self.assertFalse(self.run_on(1))

    def test_both_sessions_are_told_whether_a_release_is_made(self):
        for no_release, value in ((False, 0), (True, 1)):
            self.run_on(0, no_release)
            self.assertEqual([f"export NO_RELEASE={value}\n" in sent for sent in self.sent], [True, True])

    def test_the_machine_is_told_the_series_and_the_test_whose_training_is_repeated(self):
        for test in (None, "s1-1a2b3c4d"):
            self.run_on(0, without_test=test)
            for sent in self.sent:
                self.assertIn("export SERIES=s1\n", sent)
                self.assertIn(f"export WITHOUT_TEST={test or chr(39) * 2}\n", sent)

    def test_the_time_of_the_imitation_test_is_not_used_for_training(self):
        self.assertGreaterEqual(gcore.TEST_MINUTES * 60, imitation.BUDGET_SECONDS)
        for no_release, minutes in ((False, 360 - 30 - 60 - 20), (True, 360 - 30 - 20)):
            self.run_on(0, no_release, hours=6)
            seconds = int(self.sent[1].split("export TRAIN_SECONDS=")[1].split("\n")[0])
            self.assertAlmostEqual(seconds, minutes * 60, delta=5)


class TrainCommandTest(unittest.TestCase):

    def start(self, *options, licence="the licence is not complete", controls=None, series=None, command=("--series", "s1")):
        """
        Starts "train" and stops it where it asks Gcore for the region. licence, controls, series: the problem with
        the licence, with the list of the imitation test's outsiders, and with the series of trainings.
        """
        class Asked(Exception):
            pass

        def regions(region_id):
            raise Asked()
        client = NS(cloud=NS(regions=NS(get=regions)), cloud_region_id=1)
        command = ["gcore", "train", *command, "--ssh-key-name", "k", "-o", "unused", *options]
        self.asked = mock.Mock(return_value=series)
        with mock.patch("sys.argv", command), mock.patch.dict("sys.modules", {"gcore": NS(Gcore=lambda: client)}), \
                mock.patch.dict(os.environ, {name: "x" for name in gcore.STORAGE_SETTINGS}), \
                mock.patch.object(gcore, "local_commit", return_value="0123abcd" * 5), \
                mock.patch("quenya_tts.publish.licence_problem", return_value=licence), \
                mock.patch("quenya_tts.imitation.controls_file_problem", return_value=controls), \
                mock.patch("quenya_tts.volunteers.Bucket.from_environment", side_effect=lambda name: name), \
                mock.patch("quenya_tts.volunteers.training_problem", self.asked), \
                mock.patch("sys.stderr"):
            try:
                gcore.main()
            except Asked:
                return "went on"
            except SystemExit as stop:
                return stop.code

    def test_the_licence_is_needed_for_a_release_only(self):
        self.assertIn("No machine was created: the licence is not complete", self.start())
        self.assertEqual(self.start("--no-release"), "went on")

    def test_the_outsiders_of_the_imitation_test_are_needed_for_a_release_only(self):
        missing = "the list of controls has 0 speakers"
        self.assertIn(f"No machine was created: {missing}", self.start(licence=None, controls=missing))
        self.assertEqual(self.start("--no-release", licence=None, controls=missing), "went on")
        self.assertEqual(self.start(licence=None), "went on")

    def test_no_machine_without_a_closed_series_that_includes_enough_people(self):
        for options in ((), ("--no-release",)):
            self.assertIn("No machine was created: no training is allowed for the series s1: not closed",
                          self.start(*options, licence=None, series="not closed"))
            self.asked.assert_called_once_with("quenya-recordings", "s1", None, bool(options))
        self.assertEqual(self.start("--without-test", "t1", licence=None), "went on")
        self.asked.assert_called_once_with("quenya-recordings", "s1", "t1", False)
        self.assertEqual(self.start(command=(), licence=None), 2, "every training belongs to a series")
        self.assertEqual(self.start("--without-test", "t1", "--no-release", licence=None), 2)

    def test_a_time_limit_without_time_for_training_is_refused(self):
        for hours, options, result in (("1.8", (), 2), ("1.9", (), "went on"), ("nan", (), 2),
                                       ("0.8", ("--no-release",), 2), ("0.9", ("--no-release",), "went on")):
            self.assertEqual(self.start("--max-hours", hours, *options, licence=None), result, (hours, options))

    def test_nothing_lifts_the_smallest_group_or_asks_for_a_consent_to_publish(self):
        for option in ("--small-group-consent", "--for-models"):
            self.assertEqual(self.start(option), 2, "an unknown option")


class RunStartTest(unittest.TestCase):

    def test_the_start_of_a_run_is_noted_in_utc(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            output = os.path.join(folder, "20261207-110000")
            moment = datetime.datetime(2026, 12, 7, 11, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=1)))
            gcore.write_run_start(output, moment)
            with open(os.path.join(output, "run.json"), encoding="utf8") as f:
                self.assertEqual(json.load(f), {"started_at": "2026-12-07T10:00:00+00:00"})


class RunScriptTest(unittest.TestCase):

    def test_bash_syntax(self):
        with open(gcore.RUN_SCRIPT) as f:
            subprocess.run(["bash", "-n"], input=gcore.run_input(f.read(), {"STEPS": 1}), text=True, check=True)

    def test_keys_only_for_the_fetch(self):
        with open(gcore.RUN_SCRIPT) as f:
            script = f.read()
        mount = script.index('sudo mount "/dev/mapper/$DISK_NAME" "$RUN"')
        clone = script.index("git clone")
        checkout = script.index('checkout -q "$COMMIT"')
        fetch = script.index("--require-hashes")
        download = script.index("quenya_tts.volunteers download")
        unset = script.index("unset " + " ".join(gcore.STORAGE_SETTINGS))
        install = script.index('-r "$RUN/requirements.txt"')
        self.assertLess(script.index("swapoff -a"), mount)
        self.assertTrue(mount < clone < checkout < fetch < download < unset < install)
        self.assertIn("--key-file /dev/urandom", script)
        self.assertNotIn("--recurse-submodules", script)

    def test_only_the_first_session_gets_the_storage_keys(self):
        storage = {name: f"secret-{name}" for name in gcore.STORAGE_SETTINGS}
        runs = gcore.phases({"COMMIT": "0123abcd" * 5, "STEPS": 10}, storage)
        self.assertEqual([name for name, _ in runs], ["fetch", "train"])
        fetch, train = (gcore.run_input("echo run\n", settings) for _, settings in runs)
        self.assertIn("export PHASE=fetch", fetch)
        self.assertIn("export STORAGE_KEY=secret-STORAGE_KEY", fetch)
        self.assertIn("export PHASE=train", train)
        self.assertNotIn("secret-", train)
        self.assertNotIn("STORAGE_", train)

    def test_the_training_session_refuses_the_keys_and_needs_the_fetch_first(self):
        with open(gcore.RUN_SCRIPT) as f:
            script = f.read()
        # everything the fetch phase does comes before the other branch; what is not pinned comes after it
        fetch_ends = script.index("else # PHASE=train")
        for step in ("swapoff -a", "git clone", "--require-hashes", "quenya_tts.volunteers download",
                     "quenya_tts.publish --precheck", "== Giving up root"):
            self.assertLess(script.index(step), fetch_ends, step)
        # root is given up after the last step that needs it, and the training phase checks that it is gone
        self.assertGreater(script.index("== Giving up root"), script.index("quenya_tts.publish --precheck"))
        self.assertNotIn("sudo ", script[fetch_ends:].replace("sudo -n true", ""), "nothing after the fetch runs as root")
        self.assertLess(script.index("gpasswd -d"), fetch_ends, "groups that amount to root are left in the fetch phase")
        self.assertIn("amounts to root (lxd or docker)", script[fetch_ends:])
        # the user's own service manager keeps the groups it was started with: it is stopped while root is still
        # there, and the training phase looks at every process of the user
        stop = script.index('sudo systemctl stop "user@$(id -u).service"')
        self.assertLess(script.index("gpasswd -d"), stop)
        self.assertLess(stop, script.index("sudo -k"))
        self.assertIn("a process of this user is still in the group", script[fetch_ends:])
        self.assertIn("/proc/[0-9]*/status", script[fetch_ends:])
        # what the model heard is copied out right after the release, before anything else can stop the run
        self.assertLess(script.index('cp "$(dirname "$BEST")/training.json" "$OUT/training.json"'), script.index("quenya_tts.read"))
        self.assertIn("this session can become root", script[fetch_ends:])
        for step in ('-r "$RUN/requirements.txt"', "quenya_tts.train", 'quenya_tts.publish "$BEST"'):
            self.assertGreater(script.index(step), fetch_ends, step)
        # Only the checks at the start of each run are run here, never a command that changes this computer: the
        # script is cut right after the checks of the training phase.
        start = script[:script.index("if [ \"$PHASE\" = fetch ]; then")]
        checks = script[fetch_ends:script.index("export TMPDIR", fetch_ends)].replace("else # PHASE=train", "")
        self.assertNotIn("sudo", start + checks)
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home)
        base = {"COMMIT": "0123abcd" * 5, "PHASE": "train", "HOME": home, "SERIES": "s1"}
        result = subprocess.run(["bash", "-s"], input=gcore.run_input(start + checks, base), text=True,
                                capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("the fetch phase must run first", result.stderr)
        for phase in ("", "both"):
            result = subprocess.run(["bash", "-s"], input=gcore.run_input(start, {**base, "PHASE": phase}),
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 1, phase)
            self.assertIn("PHASE must be fetch or train", result.stderr)
        # with a mounted run folder, a storage key given to the training phase stops it
        mounted = checks.replace('mountpoint -q "$RUN"', "true")
        result = subprocess.run(["bash", "-s"], input=gcore.run_input(start + mounted, {**base, "STORAGE_KEY": "x"}),
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("STORAGE_KEY was given to the training phase", result.stderr)
        result = subprocess.run(["bash", "-s"], input=gcore.run_input(start + mounted, base), text=True,
                                capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_the_gone_options_are_nowhere_in_the_script(self):
        with open(gcore.RUN_SCRIPT) as f:
            script = f.read()
        for gone in ("small-group", "SMALL_GROUP", "for-models", "FOR_MODELS"):
            self.assertNotIn(gone, script)

    def run_part(self, first, last, no_release, files=(), works=True, without_test=""):
        """
        Runs the start of the script and then its part from the line that starts with `first` up to the one that
        starts with `last`, in a folder of its own, with stand-ins for the programs of the machine that only note how
        they were called (works: and whether they succeed). Returns (exit code, what was printed, the calls, the folder with the results).
        """
        with open(gcore.RUN_SCRIPT, encoding="utf8") as f:
            script = f.read()
        home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, home)
        run = os.path.join(home, "run")
        calls = os.path.join(home, "calls")
        for program in (os.path.join(run, "fetch", "bin", "python"), os.path.join(run, "py311", "bin", "python")):
            os.makedirs(os.path.dirname(program))
            with open(program, "w") as f:
                f.write(f'#!/bin/sh\necho "$@" >> {calls}\nexit {0 if works else 1}\n')
            os.chmod(program, 0o755)
        os.makedirs(os.path.join(run, "out"))
        for name, text in files:
            os.makedirs(os.path.dirname(os.path.join(run, name)), exist_ok=True)
            with open(os.path.join(run, name), "w") as f:
                f.write(text)
        start = script[:script.index('if [ "$PHASE" = fetch ]; then')]
        part = script[script.index(f"\n{first}") + 1:script.index(f"\n{last}") + 1]
        self.assertNotIn("sudo", start + part)
        settings = {"COMMIT": "0123abcd" * 5, "PHASE": "train", "HOME": home, "NO_RELEASE": no_release, "SERIES": "s1",
                    "WITHOUT_TEST": without_test, "STEPS": 10,
                    "BATCH_SIZE": 1, "TRAIN_SECONDS": 60, "KEEP_CHECKPOINT": 1}
        # "timeout" is not on every computer; the stand-in runs the command without a limit
        body = 'timeout() { shift 2; "$@"; }\ncd "$RUN"\n' + part
        result = subprocess.run(["bash", "-s"], input=gcore.run_input(start + body, settings), text=True,
                                capture_output=True)
        made = ""
        if os.path.exists(calls):
            with open(calls) as f:
                made = f.read()
        return result.returncode, result.stdout + result.stderr, made, os.path.join(run, "out")

    def test_before_the_training_the_download_is_checked_for_a_release_or_for_a_test(self):
        log = [("out/download.log", "python -m quenya_tts.prepare_corpus --audio x\n")]
        part = ('if [ "${NO_RELEASE:-0}" = 1 ]; then\n    echo "== No release', "# Nothing after this point needs root")
        code, _, calls, _ = self.run_part(*part, 0, log)
        self.assertEqual(code, 0)
        self.assertIn("quenya_tts.publish --precheck", calls)
        self.assertNotIn("--no-release", calls)
        code, said, calls, _ = self.run_part(*part, 1, log)
        self.assertEqual(code, 0)
        self.assertIn("quenya_tts.publish --precheck --no-release", calls, "whether it holds one volunteer only")
        self.assertIn("can never be published", said)
        code, said, _, _ = self.run_part(*part, 1, [("out/download.log", "0 accepted recordings\n")])
        self.assertEqual(code, 1, "a test without recordings stops before the hours of training too")
        self.assertIn("nothing to train on", said)
        code, _, _, _ = self.run_part(*part, 1, log, works=False)
        self.assertNotEqual(code, 0, "a refused test stops the run before the hours of training")

    def test_a_test_is_marked_and_makes_no_release(self):
        model = [("Models/ToucanTTS_Quenya/best.pt", "weights"), ("Models/ToucanTTS_Quenya/training.json", "{}")]
        part = ('if [ "${NO_RELEASE:-0}" != 1 ]; then\n    echo "== Fetching', "fi # PHASE")
        code, said, calls, out = self.run_part(*part, 0, model)
        self.assertEqual(code, 0, said)
        self.assertNotIn("--no-release", calls)
        # what the imitation test needs is fetched before the hours of training, to the encrypted disk and not to out/
        steps = [calls.index(f"quenya_tts.{tool}") for tool in ("imitation_toucan", "train", "publish", "read")]
        self.assertEqual(steps, sorted(steps))
        controls = os.path.join(os.path.dirname(out), "controls")
        self.assertIn(f"quenya_tts.imitation_toucan {controls}\n", calls)
        self.assertIn(f"-o {out}/release --controls {controls} --device cuda\n", calls)
        code, said, calls, out = self.run_part(*part, 1, model)
        self.assertEqual(code, 0, said)
        self.assertIn("--no-release", calls)
        for tool in ("quenya_tts.imitation_toucan", "quenya_tts.publish", "quenya_tts.read"):
            self.assertNotIn(tool, calls)
        self.assertEqual(sorted(os.listdir(out)), ["private", "train.log", "training.json"])
        self.assertIn("this model can never be published", said)

    def test_what_cannot_be_fetched_or_released_stops_the_run_and_the_notes_are_there(self):
        model = [("Models/ToucanTTS_Quenya/best.pt", "weights"), ("Models/ToucanTTS_Quenya/training.json", "{}")]
        code, _, calls, _ = self.run_part('if [ "${NO_RELEASE:-0}" != 1 ]; then\n    echo "== Fetching', "fi # PHASE", 0,
                                          model, works=False)
        self.assertNotEqual(code, 0)
        self.assertNotIn("quenya_tts.train", calls, "no training without the outsiders of the imitation test")
        code, _, calls, out = self.run_part('echo "== Training', "fi # PHASE", 0, model, works=False)
        self.assertNotEqual(code, 0)
        self.assertNotIn("quenya_tts.read", calls, "nothing reads with a refused model")
        self.assertEqual(sorted(os.listdir(out)), ["private", "train.log", "training.json"])

    def test_whether_to_release_is_said_as_0_or_1(self):
        with open(gcore.RUN_SCRIPT) as f:
            script = f.read()
        start = script[:script.index('if [ "$PHASE" = fetch ]; then')]
        for value, code in ((0, 0), (1, 0), ("yes", 1), ("true", 1)):
            result = subprocess.run(["bash", "-s"], text=True, capture_output=True, input=gcore.run_input(
                start, {"COMMIT": "0123abcd" * 5, "PHASE": "train", "NO_RELEASE": value, "SERIES": "s1"}))
            self.assertEqual(result.returncode, code, value)

    def test_the_series_and_the_repeated_test_are_checked_first(self):
        with open(gcore.RUN_SCRIPT) as f:
            script = f.read()
        start = script[:script.index('if [ "$PHASE" = fetch ]; then')]
        for settings, said in (({}, "SERIES must name"), ({"SERIES": ""}, "SERIES must name"),
                               ({"SERIES": "--runs"}, "SERIES must name"), ({"SERIES": "a b"}, "SERIES must name"),
                               ({"SERIES": "s1", "WITHOUT_TEST": "a/b"}, "WITHOUT_TEST must name"),
                               ({"SERIES": "s1", "WITHOUT_TEST": "t1", "NO_RELEASE": 1}, "does not go with NO_RELEASE"),
                               ({"SERIES": "2027-a", "WITHOUT_TEST": ""}, None),
                               ({"SERIES": "2027-a", "WITHOUT_TEST": "2027-a-1a2b3c4d"}, None)):
            result = subprocess.run(["bash", "-s"], text=True, capture_output=True, input=gcore.run_input(
                start, {"COMMIT": "0123abcd" * 5, "PHASE": "fetch", **settings}))
            self.assertEqual(result.returncode, 1 if said else 0, (settings, result.stderr))
            self.assertIn(said or "", result.stderr)

    def test_the_download_is_given_the_series_and_stops_the_run_when_it_refuses(self):
        part = ('"$RUN/fetch/bin/python" -m quenya_tts.volunteers download', "# The keys are not needed any more")
        code, _, calls, out = self.run_part(*part, 0)
        folder = os.path.join(os.path.dirname(out), "volunteers")
        self.assertEqual((code, calls), (0, f"-m quenya_tts.volunteers download -o {folder} --for-training --series s1\n"))
        code, _, calls, _ = self.run_part(*part, 0, without_test="s1-1a2b3c4d")
        self.assertEqual(code, 0)
        self.assertTrue(calls.endswith(" --for-training --series s1 --without-test s1-1a2b3c4d\n"))
        self.assertNotEqual(self.run_part(*part, 0, works=False)[0], 0)

    def test_commit_must_be_a_full_id(self):
        # the script stops before touching anything when COMMIT is missing or not a commit id. Only its start runs
        # here, up to that check, so that the test can never touch this computer.
        with open(gcore.RUN_SCRIPT) as f:
            script = f.read()
        check = script.index("[[ \"${COMMIT:-}\"")
        script = script[:script.index("\n", check) + 1]
        self.assertNotIn("sudo", script)
        for commit in ("", "main", "--upload-pack=x"):
            result = subprocess.run(["bash", "-s"], input=gcore.run_input(script, {"COMMIT": commit}), text=True,
                                    capture_output=True)
            self.assertEqual(result.returncode, 1, commit)
            self.assertIn("COMMIT must be a full commit id", result.stderr)
        result = subprocess.run(["bash", "-s"], input=gcore.run_input(script, {"COMMIT": "0123abcd" * 5}), text=True,
                                capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_command_reading_stdin_does_not_swallow_the_script(self):
        script = gcore.run_input("cat\necho after\n", {"X": 1})
        result = subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout, "after\n")


if __name__ == "__main__":
    unittest.main()
