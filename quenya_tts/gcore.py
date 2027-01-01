"""
Trains the public model on a Gcore GPU machine in the EU, from your own computer, and makes sure the
machine never outlives the run: it is created for one training and deleted afterwards, with its disk and IP,
whether training worked, failed or was interrupted.

Every run has a time limit (--max-hours, 6 by default), enforced three times:
- here: when the limit is reached the run is stopped and the machine deleted;
- on the machine: it powers itself off at the limit, even if this computer sleeps or loses its connection;
- with --watchdog (a second Gcore API key kept only on the machine): the machine also deletes itself at the limit.
`cleanup` lists and deletes any Quenya-TTS machine that is still there, in case all of that failed.

The volunteer recordings go straight from the site's storage to the machine and are deleted with it. What comes
back here is the release (artificial voice), the totals of its imitation test (release-test.json, also when the release
is refused), watermarked samples, logs and training.json (which recordings the model heard, and whose they are), plus
the checkpoint with --keep-checkpoint. The logs and training.json hold
volunteers' ids: keep them private. (The checkpoint comes back also when the release is refused. It holds a volunteer's
voice: keep it on an encrypted disk, never publish it.)

--series names the series of trainings that was announced to the volunteers (quenya_tts.model_tests announce). No run
starts before its first day, and whoever left their recordings out of it, got no notice in time or is paused is not
used. When the model of a series did not get everyone's yes, --without-test <its model test> repeats the training without
those who said no, took a yes back, are gone, or let their own time run out. Both are checked here before a machine is
paid for, from the site's records (no recording is fetched for it), and again on the machine.

--no-release trains without making a release: for a test with the maintainer's own voice only. The model is marked as
never publishable, and volunteers agreed only to the training of models that can be published later. So the run stops
after the download, before any training, when that holds more than one volunteer. Only the logs and training.json come
back, plus the checkpoint with --keep-checkpoint. Nothing lifts the smallest group for a release itself.

On the machine, everything the run writes is on a disk encrypted with a key that exists only in its memory (see
cloud_run.sh). The power-off at the time limit is therefore enough to make the recordings unreadable, even if this
computer goes away and the machine is not deleted until `cleanup`. --watchdog is optional: it only saves the cost
of a stopped machine, and it puts a Gcore API key on a machine that runs downloaded software, so give it a key
with the fewest rights Gcore allows and an expiry date within a day.

The storage keys reach the machine only for the download: the run is two SSH sessions, and only the first, which
fetches the recordings with a few pinned packages, is given them. The second installs the large, unpinned
requirements and trains; by then no process on the machine holds the keys, and the user the run works as can no
longer become root. Use a read-only key pair of the
storage if Gcore gives you one: the download only reads. The machine trains with the commit this checkout is at
(git rev-parse HEAD), so push it first; uncommitted changes are not used. Its SSH host key is made here for each
run and given to it at creation, so the connection is checked from the first time, not trusted on first use.

    pip install gcore boto3 cryptography
    export GCORE_API_KEY=...  GCORE_CLOUD_PROJECT_ID=...  GCORE_CLOUD_REGION_ID=...   # an EU region
    export STORAGE_ENDPOINT=...  STORAGE_REGION=...  STORAGE_ACCESS_KEY_ID=...  STORAGE_SECRET_ACCESS_KEY=...
    export STORAGE_KEY=...                                    # the site's settings (quenya-voices README)
    python -m quenya_tts.gcore flavors                                  # GPU machines and prices in the region
    python -m quenya_tts.gcore train --series 2027-a --ssh-key-name my-mac -o ~/quenya-runs --max-hours 6
    python -m quenya_tts.gcore cleanup                                  # anything left? (--yes deletes it)
"""

import argparse
import base64
import datetime
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time

NAME_PREFIX = "quenya-tts-"
TAGS = {"project": "quenya-tts"}
DEFAULT_MAX_HOURS = 6.0
# Kept back from the time limit for starting the machine before training, and for the release and copying the
# results back after it.
SETUP_MINUTES = 30
WRAP_UP_MINUTES = 20
# ... and for the imitation test of the release, which may take quenya_tts.imitation.BUDGET_SECONDS. A test that does
# not fit is no pass, so this time is never used for more training.
TEST_MINUTES = 60
API = "https://api.gcore.com"
# What the machine needs to read and decrypt the recordings: the same settings as the site's server.
STORAGE_SETTINGS = ("STORAGE_ENDPOINT", "STORAGE_REGION", "STORAGE_ACCESS_KEY_ID", "STORAGE_SECRET_ACCESS_KEY",
                    "STORAGE_KEY")
RUN_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cloud_run.sh")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# The Privacy Notice promises volunteers that their recordings stay in the European Union: the script refuses
# any other region. ISO codes and English names, as Gcore may report either.
EU_COUNTRIES = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "HR": "Croatia", "CY": "Cyprus", "CZ": "Czechia",
    "DK": "Denmark", "EE": "Estonia", "FI": "Finland", "FR": "France", "DE": "Germany", "GR": "Greece",
    "HU": "Hungary", "IE": "Ireland", "IT": "Italy", "LV": "Latvia", "LT": "Lithuania", "LU": "Luxembourg",
    "MT": "Malta", "NL": "Netherlands", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "SK": "Slovakia",
    "SI": "Slovenia", "ES": "Spain", "SE": "Sweden",
}


def in_eu(country):
    """Whether a Gcore region's country (ISO code or English name) is in the European Union."""
    country = (country or "").strip().lower()
    return any(country in (code.lower(), name.lower()) for code, name in EU_COUNTRIES.items())


def pick_flavor(flavors, gpu="H100", count=1):
    """The name of the first enabled flavor with count GPUs of the given model, or None."""
    for flavor in flavors:
        hardware = flavor.hardware_properties
        if (not flavor.disabled and hardware.gpu_count == count
                and gpu.lower() in (hardware.gpu_model or "").lower()):
            return flavor.name
    return None


def pick_image(images):
    """The id of the newest Ubuntu image with a GPU driver, or None."""
    ubuntu = [image for image in images if "ubuntu" in (image.os_distro or image.name).lower()
              and image.status == "active" and image.gpu_driver]
    if not ubuntu:
        return None
    return max(ubuntu, key=lambda image: (image.os_version or "", image.created_at)).id


def user_data(max_hours, host_private_key, host_public_key):
    """
    cloud-init user data (a #cloud-config document) that:
    - powers the machine off at the time limit, from the moment it boots: the last line of defence if this computer
      goes away before it can delete the machine. Needs no key. After the power-off the run's encrypted disk cannot
      be read any more;
    - replaces the machine's SSH host keys with the given ed25519 pair, made on this computer for this run, so that
      the first connection can already be checked.
    JSON strings are valid YAML, so json.dumps quotes the values safely.
    """
    minutes = int(max_hours * 60)
    private = "".join(f"    {line}\n" for line in host_private_key.strip().splitlines())
    power_off = ["shutdown", "-P", f"+{minutes}", "Quenya-TTS: time limit reached"]
    return ("#cloud-config\n"
            "runcmd:\n"
            f"  - {json.dumps(power_off)}\n"
            "ssh_deletekeys: true\n"
            "ssh_genkeytypes: []\n"
            "ssh_keys:\n"
            "  ed25519_private: |\n"
            f"{private}"
            f"  ed25519_public: {json.dumps(host_public_key.strip())}\n")


def make_host_key(folder):
    """Makes a new ed25519 key pair for the machine's SSH server, in folder. Returns (private key, public key)."""
    path = os.path.join(folder, "host_ed25519")
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "quenya-tts-machine", "-f", path],
                   check=True, stdin=subprocess.DEVNULL)
    with open(path, encoding="ascii") as private, open(path + ".pub", encoding="ascii") as public:
        return private.read(), public.read().strip()


def known_hosts_line(ip, host_public_key):
    """The known_hosts line that makes ssh accept the machine at ip with this host key, and no other."""
    key_type, key = host_public_key.split()[:2]
    return f"{ip} {key_type} {key}\n"


def local_commit(repo=REPO_ROOT):
    """The commit this checkout is at: the machine trains with exactly that code. Warns about uncommitted changes."""
    try:
        commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], check=True, capture_output=True,
                                text=True).stdout.strip()
        changes = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], check=True,
                                 capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"Could not read the commit of {repo} (is it a git checkout?): {err}")
    if changes:
        print(f"Warning: uncommitted changes in {repo} are not used; the machine trains with {commit}.",
              file=sys.stderr)
    return commit


def watchdog_script(api_key, project_id, region_id, cluster_id, seconds):
    """Commands (run on the machine over SSH) that make it delete itself after seconds, with its disk and IP."""
    url = (f"{API}/cloud/v3/gpu/virtual/{project_id}/{region_id}/clusters/{cluster_id}"
           "?all_floating_ips=true&all_reserved_fixed_ips=true&all_volumes=true")
    delete = f"curl -sS -X DELETE -H @/root/.gcore-watchdog {shlex.quote(url)}"
    return (f"printf 'Authorization: APIKey %s\\n' {shlex.quote(api_key)} "
            "| sudo install -m 600 /dev/stdin /root/.gcore-watchdog\n"
            f"sudo systemd-run --unit quenya-watchdog --on-active={int(seconds)} /bin/sh -c {shlex.quote(delete)}\n")


def run_input(script, settings):
    """
    What is sent to the machine's shell: the settings as exports, then the run script. The script is wrapped in a
    function, so that the shell reads all of it before running anything, and runs it with stdin closed: a command
    reading stdin would otherwise swallow the rest of the script.
    """
    exports = "".join(f"export {name}={shlex.quote(str(value))}\n" for name, value in settings.items())
    return f"{exports}run() {{\n{script}\n}}\nrun < /dev/null\n"


def left_over(clusters):
    """The Quenya-TTS machines among the clusters."""
    return [cluster for cluster in clusters if cluster.name.startswith(NAME_PREFIX)]


class Machine:
    """One GPU machine for one run. Use as a context manager: leaving it deletes the machine, however it is left."""

    def __init__(self, client, flavor, image, ssh_key_name, max_hours, host_key, disk_gb=200):
        """host_key: the (private, public) SSH host key pair the machine is to use, from make_host_key."""
        self.client, self.flavor, self.image = client, flavor, image
        self.ssh_key_name, self.max_hours, self.disk_gb = ssh_key_name, max_hours, disk_gb
        self.host_key = host_key
        self.cluster_id = None
        self.ip = None

    def __enter__(self):
        name = NAME_PREFIX + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        print(f"Creating {name} ({self.flavor})...", flush=True)
        response = self.client.cloud.gpu_virtual.clusters.create(
            flavor=self.flavor, name=name, servers_count=1, tags=TAGS,
            servers_settings={
                "interfaces": [{"type": "external", "ip_family": "ipv4"}],
                "volumes": [{"source": "image", "image_id": self.image, "boot_index": 0, "name": f"{name}-boot",
                             "size": self.disk_gb, "type": "ssd_hiiops", "delete_on_termination": True}],
                "credentials": {"ssh_key_name": self.ssh_key_name},
                "user_data": base64.b64encode(user_data(self.max_hours, *self.host_key).encode()).decode(),
            })
        task = None
        try:
            task = self.client.cloud.tasks.poll(response.tasks[0])
            self.cluster_id = self._created_id(name, task)
            servers = list(self.client.cloud.gpu_virtual.clusters.servers.list(self.cluster_id))
            self.ip = next(ip for ip in servers[0].ip_addresses if ":" not in ip)
        except BaseException:
            # __exit__ does not run when __enter__ fails: find the machine and delete it here
            self.cluster_id = self.cluster_id or self._created_id(name, task)
            self.delete()
            raise
        print(f"Machine ready at {self.ip}", flush=True)
        return self

    def _created_id(self, name, task):
        if task is not None and task.created_resources and task.created_resources.clusters:
            return task.created_resources.clusters[0]
        for cluster in self.client.cloud.gpu_virtual.clusters.list():
            if cluster.name == name:
                return cluster.id
        return None

    def __exit__(self, *exc):
        self.delete()
        return False

    def delete(self):
        if self.cluster_id is None:
            return
        print(f"Deleting the machine {self.cluster_id}...", flush=True)
        try:
            self.client.cloud.gpu_virtual.clusters.delete_and_poll(
                self.cluster_id, all_floating_ips=True, all_reserved_fixed_ips=True, all_volumes=True)
            print("Machine deleted.", flush=True)
            self.cluster_id = None
        except Exception as err:
            print(f"\n!!! Could not delete the machine {self.cluster_id}: {err}\n"
                  "!!! It is still being billed. Run: python -m quenya_tts.gcore cleanup --yes\n", file=sys.stderr)
            raise


def ssh_options(known_hosts):
    """
    Options for ssh and scp: only the host key in known_hosts (the one this run made) is accepted, never a key
    seen for the first time, and the user's own known_hosts files are not used.
    """
    return ["-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known_hosts}",
            "-o", "GlobalKnownHostsFile=/dev/null", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15"]


def ssh_command(user, ip, known_hosts, *remote):
    return ["ssh", *ssh_options(known_hosts), f"{user}@{ip}", *remote]


def wait_for_ssh(user, ip, known_hosts, timeout=900):
    end = time.time() + timeout
    error = ""
    while time.time() < end:
        result = subprocess.run(ssh_command(user, ip, known_hosts, "true"), capture_output=True, text=True)
        if result.returncode == 0:
            return
        error = result.stderr.strip()
        time.sleep(10)
    raise TimeoutError(f"no SSH connection to {ip} after {timeout // 60} min (does the security group allow port 22? "
                       f"A host key error means the machine did not take this run's host key.) Last error: {error}")


def phases(settings, storage):
    """
    The two sessions of a run, in order, as [(name, settings)]: only "fetch" is given the storage keys. "train",
    which installs and runs software that is not pinned, gets none of them.
    """
    return [("fetch", {"PHASE": "fetch", **settings, **storage}), ("train", {"PHASE": "train", **settings})]


def write_run_start(output, now=None):
    """
    Notes in the run's folder when the run started, in UTC (run.json): quenya_tts.volunteers --runs compares it
    with the times volunteers left, on whatever computer and in whatever time zone it is run later.
    """
    os.makedirs(output, exist_ok=True)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    with open(os.path.join(output, "run.json"), "w", encoding="utf8") as f:
        json.dump({"started_at": now.astimezone(datetime.timezone.utc).isoformat(timespec="seconds")}, f)


def reserved_minutes(no_release):
    """How much of the time limit is not for training. Without a release there is no test of one."""
    return SETUP_MINUTES + WRAP_UP_MINUTES + (0 if no_release else TEST_MINUTES)


def stay_awake():
    """On a Mac, keeps it from sleeping while this process runs."""
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def train(args, client):
    for name in STORAGE_SETTINGS:
        if not os.environ.get(name):
            sys.exit(f"Set {name} (the recording site's storage settings, see the quenya-voices README).")
    if args.watchdog and not os.environ.get("GCORE_WATCHDOG_API_KEY"):
        sys.exit("--watchdog needs GCORE_WATCHDOG_API_KEY (a second API key, with the fewest rights Gcore "
                 "allows and an expiry date within a day).")
    commit = local_commit()
    if not args.no_release:
        # the run ends with a release, which is refused without the licence's text, and without the outsiders of the
        # imitation test: better to know before paying
        from quenya_tts.imitation import controls_file_problem
        from quenya_tts.publish import licence_problem
        problem = licence_problem() or controls_file_problem()
        if problem:
            sys.exit(f"No machine was created: {problem}. The run ends with a release, which would be refused.")
    # the same for the volunteers: the download on the machine asks all of this again
    from quenya_tts.volunteers import BUCKET, Bucket, training_problem
    problem = training_problem(Bucket.from_environment(BUCKET), args.series, args.without_test,
                               args.no_release)
    if problem:
        sys.exit(f"No machine was created: no training is allowed for the series {args.series}: {problem}.")
    region = client.cloud.regions.get(client.cloud_region_id)
    if not in_eu(region.country):
        sys.exit(f"{region.display_name} ({region.country}) is outside the European Union: volunteer recordings "
                 "may only be trained on in the EU. Set GCORE_CLOUD_REGION_ID to an EU region.")
    flavor = args.flavor or pick_flavor(list(client.cloud.gpu_virtual.clusters.flavors.list(hide_disabled=True)),
                                        args.gpu)
    image = args.image or pick_image(list(client.cloud.gpu_virtual.clusters.images.list()))
    if not flavor or not image:
        sys.exit(f"No {'flavor with one ' + args.gpu if not flavor else 'Ubuntu GPU image'} in this region; "
                 "see `python -m quenya_tts.gcore flavors`, or pass --flavor / --image.")
    started = time.time()
    deadline = started + args.max_hours * 3600
    output = os.path.join(os.path.expanduser(args.output), datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    write_run_start(output)
    stay_awake()
    # Stopping this script (Ctrl-C, closing the terminal, kill) must still delete the machine.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit("Stopped."))

    with tempfile.TemporaryDirectory() as tmp:
        host_key = make_host_key(tmp)
        with Machine(client, flavor, image, args.ssh_key_name, args.max_hours, host_key) as machine:
            ok = run_on(machine, args, client, deadline, output, tmp, commit)
    hours = (time.time() - started) / 3600
    print(f"{'Done' if ok else 'The run failed'} after {hours:.1f} h; results in {output}")
    if not ok:
        sys.exit(1)


def run_on(machine, args, client, deadline, output, tmp, commit):
    """Runs cloud_run.sh on the machine and copies the results back. Returns whether the run worked."""
    known_hosts = os.path.join(tmp, "known_hosts")
    with open(known_hosts, "w", encoding="ascii") as f:
        f.write(known_hosts_line(machine.ip, machine.host_key[1]))
    wait_for_ssh(args.user, machine.ip, known_hosts)
    if args.watchdog:
        script = watchdog_script(os.environ["GCORE_WATCHDOG_API_KEY"], client.cloud_project_id,
                                 client.cloud_region_id, machine.cluster_id, deadline - time.time())
        subprocess.run(ssh_command(args.user, machine.ip, known_hosts, "sh"), check=True, text=True, input=script)
    remaining = deadline - time.time()
    settings = {
        "BRANCH": args.branch, "COMMIT": commit, "STEPS": args.steps, "BATCH_SIZE": args.batch_size,
        "TRAIN_SECONDS": max(60, int(remaining - reserved_minutes(args.no_release) * 60)),
        "KEEP_CHECKPOINT": int(args.keep_checkpoint),
        "NO_RELEASE": int(args.no_release),
        "SERIES": args.series, "WITHOUT_TEST": args.without_test or "",
    }
    with open(RUN_SCRIPT, encoding="utf8") as f:
        script = f.read()
    ok = True
    try:
        for phase, phase_settings in phases(settings, {name: os.environ[name] for name in STORAGE_SETTINGS}):
            # the script arrives on stdin, so the storage keys are never in a file or on a command line on the
            # machine; each phase is a session of its own, and the session that trains never has them
            result = subprocess.run(ssh_command(args.user, machine.ip, known_hosts, "bash", "-s"), text=True,
                                    input=run_input(script, phase_settings),
                                    timeout=max(60, deadline - time.time() - WRAP_UP_MINUTES * 60 / 2))
            if result.returncode != 0:
                ok = False
                break
    except subprocess.TimeoutExpired:
        print("Time limit reached: stopping the run.", file=sys.stderr)
        ok = False
    os.makedirs(output, exist_ok=True)
    copied = subprocess.run(["scp", "-r", "-q", *ssh_options(known_hosts), f"{args.user}@{machine.ip}:run/out/.", output],
                            timeout=WRAP_UP_MINUTES * 60 / 2)
    if copied.returncode != 0:
        print("Could not copy all the results back from the machine.", file=sys.stderr)
    return ok and copied.returncode == 0


def flavors(args, client):
    for flavor in client.cloud.gpu_virtual.clusters.flavors.list(include_prices=True):
        hardware = flavor.hardware_properties
        price = getattr(flavor, "price", None)
        cost = f"{price.price_per_hour} {price.currency_code}/h" if price and price.price_per_hour else ""
        state = "disabled" if flavor.disabled else f"{flavor.capacity} free"
        print(f"{flavor.name:40} {hardware.gpu_count}x {hardware.gpu_model or '?':12} {cost:16} {state}")


def cleanup(args, client):
    machines = left_over(client.cloud.gpu_virtual.clusters.list())
    if not machines:
        print("No Quenya-TTS machine is running.")
        return
    for cluster in machines:
        hours = (datetime.datetime.now(datetime.timezone.utc) - cluster.created_at).total_seconds() / 3600
        print(f"{cluster.name} ({cluster.id}): {cluster.status}, created {hours:.1f} h ago")
    if not args.yes:
        print("Run again with --yes to delete them.")
        return
    for cluster in machines:
        client.cloud.gpu_virtual.clusters.delete_and_poll(
            cluster.id, all_floating_ips=True, all_reserved_fixed_ips=True, all_volumes=True)
        print(f"Deleted {cluster.name}.")


def main():
    parser = argparse.ArgumentParser(description="Train Quenya-TTS on a Gcore GPU machine that is deleted afterwards.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train", help="create a machine, train, copy the results back, delete the machine")
    run.add_argument("--ssh-key-name", required=True, help="the name of your SSH key in Gcore (Cloud > SSH keys)")
    run.add_argument("-o", "--output", required=True, help="where the results go (a dated folder inside it)")
    run.add_argument("--series", required=True, metavar="NAME",
                     help="the series of trainings that was announced to the volunteers (quenya_tts.model_tests announce): "
                          "refused before its first day, and without the recordings of those who left it")
    run.add_argument("--without-test", metavar="TEST",
                     help="repeat the training of this model test: the same recordings, without everyone who said no, "
                          "took their yes back or let their own time run out")
    run.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS,
                     help="hard time limit for the whole run, machine included")
    run.add_argument("--steps", type=int, default=20000)
    run.add_argument("--batch_size", type=int, default=16)
    run.add_argument("--gpu", default="H100", help="GPU model to look for when --flavor is not given")
    run.add_argument("--flavor", help="Gcore flavor name (see the flavors command)")
    run.add_argument("--image", help="Gcore image id (default: the newest Ubuntu image with a GPU driver)")
    run.add_argument("--user", default="ubuntu", help="SSH user of the image")
    run.add_argument("--branch", default="ToucanTTS",
                     help="Quenya-TTS branch to clone; the machine trains with this checkout's commit (push it first)")
    run.add_argument("--no-release", action="store_true",
                     help="a test with your own voice only: train without making a release. Refused when the "
                          "download holds more than one volunteer. The model is marked as never publishable, and no "
                          "reading of it is made. Only the logs and training.json come back, and the checkpoint "
                          "with --keep-checkpoint")
    run.add_argument("--keep-checkpoint", action="store_true",
                     help="also copy best.pt back, even when the release is refused (it holds a volunteer's voice: "
                          "keep it private, and never publish it)")
    run.add_argument("--watchdog", action="store_true",
                     help="let the machine also delete itself at the time limit (needs GCORE_WATCHDOG_API_KEY). "
                          "Optional: the power-off at the limit already makes the recordings unreadable. The key is "
                          "put on the machine, so give it the fewest rights Gcore allows and an expiry within a day")
    commands.add_parser("flavors", help="list the GPU machines of the region, with prices")
    clean = commands.add_parser("cleanup", help="list Quenya-TTS machines that are still there")
    clean.add_argument("--yes", action="store_true", help="delete them")
    args = parser.parse_args()
    if args.command == "train" and args.no_release and args.without_test:
        parser.error("--without-test repeats a training for a release: it does not go with --no-release")
    if args.command == "train" and not args.max_hours > reserved_minutes(args.no_release) / 60:
        kept = "the setup and the results" if args.no_release else "the setup, the imitation test and the results"
        parser.error("--max-hours must leave time for training: "
                     f"{reserved_minutes(args.no_release)} min are kept for {kept}")

    from gcore import Gcore
    client = Gcore()
    {"train": train, "flavors": flavors, "cleanup": cleanup}[args.command](args, client)


if __name__ == "__main__":
    main()
