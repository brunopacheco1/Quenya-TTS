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

from quenya_tts import gcore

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
        return subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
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

    def run_on(self, scp_result):
        """What run_on returns when both sessions on the machine worked and scp ended with this exit code."""
        args = NS(user="ubuntu", watchdog=False, branch="b", steps=10, batch_size=1, keep_checkpoint=False,
                  small_group_consent=False, for_models=False)
        commands = []

        def run(command, **kwargs):
            commands.append(command[0])
            return NS(returncode=scp_result if command[0] == "scp" else 0)
        with tempfile.TemporaryDirectory() as tmp, mock.patch("quenya_tts.gcore.subprocess.run", run), \
                mock.patch("quenya_tts.gcore.wait_for_ssh"), mock.patch("sys.stderr"), \
                mock.patch.dict(os.environ, {name: "x" for name in gcore.STORAGE_SETTINGS}):
            worked = gcore.run_on(NS(ip="203.0.113.7", host_key=(PRIVATE, PUBLIC)), args, FakeClient(),
                                  time.time() + 3600, os.path.join(tmp, "out"), tmp, "0123abcd" * 5)
        self.assertEqual(commands.count("scp"), 1)
        return worked

    def test_a_run_whose_results_were_not_copied_back_has_failed(self):
        self.assertTrue(self.run_on(0))
        self.assertFalse(self.run_on(1))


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
        base = {"COMMIT": "0123abcd" * 5, "PHASE": "train", "HOME": home}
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
