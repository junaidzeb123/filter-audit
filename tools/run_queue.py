"""Run the whole study as a job graph on several GPUs (this machine plus ssh hosts listed in a hosts file).

Example: cp tools/hosts.example.json tools/hosts.json   # then edit host names, GPUs and paths
         python tools/run_queue.py --hosts tools/hosts.json list
         python tools/run_queue.py --hosts tools/hosts.json run
"""
import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

from synthaudit.config import DATASETS, DET_ITERS, LORA_STEPS, NS, ORACLE_A1, Q8B_MODEL, ROOT, SELECTORS
from synthaudit.subsets import oracle_lists, ratio_lists, selector_lists, write_lists

QUEUE = ROOT / "queue"
STATE_FILE = QUEUE / "state.json"
WORKERS_FILE = QUEUE / "workers.json"
COCO_READY_FLAG = "data/coco_ready.flag"
POLL_SECONDS = 30


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def sh(cmd, check=True, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        if check:
            raise RuntimeError(f"timeout: {cmd}")
        return ""
    if check and r.returncode:
        raise RuntimeError(f"{cmd}\n{r.stderr[-2000:]}")
    return r.stdout


def paths(ds, n, s):
    return {"split": rel(ds.split_dir / f"real_n{n}_s{s}"), "pool": rel(ds.synth_dir / f"n{n}_s{s}"),
            "loras": rel(ds.lora_dir / f"n{n}_s{s}"), "lists": rel(ds.lists_dir), "runs": rel(ds.runs_dir)}


def generation_jobs(ds, n, s, prefix):
    p = paths(ds, n, s)
    lora = " && ".join(
        f"([ -f {p['loras']}/{c}/lora.pt ] || {{py}} scripts/03_generate.py train-lora --dataset {ds.name} --split {p['split']} "
        f"--cls {c} --steps {LORA_STEPS} --seed {s} --out {p['loras']}/{c})" for c in ds.rare)
    gen = f"{prefix}gen_n{n}_s{s}"
    jobs = {gen: dict(ds=ds.name, kind="gen", where="remote", deps=[], pool=p["pool"], prio=0,
                      cmd=f"{lora} && {{py}} scripts/03_generate.py generate --dataset {ds.name} --split {p['split']} "
                          f"--lora-root {p['loras']} --out {p['pool']} --per-class {ds.pool_ratio(n) * n} --seed {s}")}
    jobs[f"{prefix}filt_n{n}_s{s}"] = dict(ds=ds.name, kind="filter", where="local", deps=[gen], prio=0, n=n, s=s,
                                           cmd=f"{{py}} scripts/04_score_vlm.py --dataset {ds.name} --pools {p['pool']} --controls")
    if ds.full_design:
        jobs[f"{prefix}clip_n{n}_s{s}"] = dict(ds=ds.name, kind="filter", where="local", deps=[gen], prio=0,
                                               cmd=f"{{py}} scripts/05_score_clip.py --dataset {ds.name} --pools {p['pool']}")
        jobs[f"{prefix}q8b_n{n}_s{s}"] = dict(ds=ds.name, kind="score", where="remote", deps=[gen], prio=0, pool=p["pool"],
                                              out=f"{p['pool']}/vlm_scores_q8b.jsonl",
                                              cmd=f"{{py}} scripts/04_score_vlm.py --dataset {ds.name} --pools {p['pool']} "
                                                  f"--model {Q8B_MODEL} --tag _q8b --present-only")
    return jobs


def detector_job(ds, args, deps, prio, sync=None):
    return dict(ds=ds.name, kind="det", where="any", deps=deps, prio=prio, sync=sync, cmd=args)


def detector_jobs(ds, s, prefix):
    runs = rel(ds.runs_dir)
    split_root = rel(ds.split_dir)
    jobs = {f"{prefix}det_full_s{s}": detector_job(ds, f"--data {split_root}/full_real --seed {s} --out {runs}/full_real_s{s}.json", [], 2)}
    for n in NS:
        p = paths(ds, n, s)
        jobs[f"{prefix}det_real_n{n}_s{s}"] = detector_job(ds, f"--data {p['split']} --seed {s} --out {runs}/real_n{n}_s{s}.json", [], 2)
        jobs[f"{prefix}det_cp_n{n}_s{s}"] = detector_job(
            ds, f"--data {p['split']} --seed {s} --copypaste 0.5 --out {runs}/cp_n{n}_s{s}.json", [], 2)
        ratio_names = [f"{k}{r}_n{n}_s{s}" for r in ds.ratios(n) for k in ["unf", "filt"] + (["match"] if r == 5 else [])]
        selector_names = [f"sel{k}_n{n}_s{s}" for k in SELECTORS] if ds.full_design else []
        oracle_names = [f"{k}_n{n}_s{s}" for k in ["oracle", "orand"]] if (n == 10 and ds.name == "voc") else []
        groups = ((ratio_names, [f"{prefix}filt_n{n}_s{s}"]),
                  (selector_names, [f"{prefix}filt_n{n}_s{s}", f"{prefix}clip_n{n}_s{s}", f"{prefix}q8b_n{n}_s{s}"]),
                  (oracle_names, ["oracle_labels"]))
        for names, deps in groups:
            for name in names:
                list_file = f"{p['lists']}/{name}.txt"
                jobs[f"{prefix}det_{name}"] = detector_job(
                    ds, f"--data {p['split']} --seed {s} --extra {p['pool']}:{list_file} --out {runs}/{name}.json", deps, 1,
                    sync=(list_file, p["pool"]))
    return jobs


def build_jobs():
    jobs = {}
    for ds in DATASETS.values():
        prefix = "c_" if ds.name == "coco" else ""
        for s in ds.seeds:
            for n in NS:
                jobs.update(generation_jobs(ds, n, s, prefix))
        for s in ds.seeds:
            jobs.update(detector_jobs(ds, s, prefix))
    jobs["oracle_labels"] = dict(ds="voc", kind="file", where="none", deps=[], prio=0, path=rel(ORACLE_A1), cmd="")
    jobs["coco_ready"] = dict(ds="coco", kind="file", where="none", deps=[], prio=0, path=COCO_READY_FLAG, cmd="")
    for j in jobs.values():
        if j["ds"] == "coco" and j["kind"] in ("gen", "det") and not j["deps"]:
            j["deps"] = ["coco_ready"]
    return jobs


def refresh_lists(job):
    list_file, pool = job["sync"]
    ds = DATASETS[job["ds"]]
    n, s = [int(x[1:]) for x in Path(pool).name.split("_")]
    name = Path(list_file).name
    if name.startswith("sel"):
        write_lists(selector_lists(ds, ROOT / pool, n, s), ds.lists_dir)
    if name.startswith(("oracle", "orand")):
        write_lists(oracle_lists(ds, ROOT / pool, n, s, ORACLE_A1), ds.lists_dir)


class Runner:
    def __init__(self, hosts: dict):
        self.local_py = hosts.get("local_python", "python")
        self.remote_py = hosts["remote_python"]
        self.remote_dir = hosts["remote_dir"]
        self.down = set(hosts.get("down", []))
        self.workers = [(w["host"], w["gpu"]) for w in hosts["workers"] if w["host"] not in self.down]
        self.gen_hosts = {w["host"] for w in hosts["workers"] if w.get("generate")}
        self.jobs = build_jobs()
        self.state = {k: "pending" for k in self.jobs}
        self.busy = {w: None for w in self.workers}
        self.restore()

    def restore(self):
        if STATE_FILE.exists():
            for k, v in json.loads(STATE_FILE.read_text()).items():
                if v == "done" and k in self.state:
                    self.state[k] = "done"
        if WORKERS_FILE.exists():
            for host, gpu, name in json.loads(WORKERS_FILE.read_text()):
                if host in self.down:
                    if name:
                        log("requeue (host down)", name, "from", host, gpu)
                    continue
                if name and self.state.get(name) == "pending" and (host, gpu) in self.busy:
                    self.state[name] = "running"
                    self.busy[(host, gpu)] = name
                    log("adopted", name, "on", host, gpu)

    def save(self):
        QUEUE.mkdir(exist_ok=True)
        STATE_FILE.write_text(json.dumps(self.state, indent=0))
        WORKERS_FILE.write_text(json.dumps([[h, g, n] for (h, g), n in self.busy.items()]))

    def ready_filter_jobs_exist(self):
        return any(self.state[k] == "pending" and all(self.state[d] == "done" for d in j["deps"])
                   for k, j in self.jobs.items() if j["kind"] == "filter")

    def fits(self, job, worker):
        host = worker[0]
        if job["where"] == "none":
            return False
        if job["where"] == "local":
            return host == "local"
        if job["where"] == "remote":
            return host in self.gen_hosts
        if host == "local":
            return not self.ready_filter_jobs_exist()
        return True

    def ssh(self, host, remote_cmd, check=True, timeout=600):
        return sh(f"ssh -n -o ConnectTimeout=8 {host} '{remote_cmd}'", check=check, timeout=timeout)

    def push(self, host, src, dest_dir, exclude=""):
        self.ssh(host, f"mkdir -p {self.remote_dir}/{dest_dir}")
        sh(f"cd {ROOT} && rsync -a {exclude} {src} {host}:{self.remote_dir}/{dest_dir}/")

    def pull(self, host, src, dest_dir, check=True):
        sh(f"cd {ROOT} && mkdir -p {dest_dir} && rsync -a {host}:{self.remote_dir}/{src} {dest_dir}/", check=check)

    def command(self, name, host):
        job = self.jobs[name]
        py = self.local_py if host == "local" else self.remote_py
        if job["kind"] != "det":
            return job["cmd"].replace("{py}", py)
        cmd = f"{py} scripts/07_train_detector.py --dataset {job['ds']} --iters {DET_ITERS} {job['cmd']}"
        if host == "local":
            cmd += f" && rm -f {job['cmd'].split('--out ')[1].split()[0][:-5]}.pt"
        return cmd

    def sync_inputs(self, job, host):
        if job["kind"] == "det" and job["sync"]:
            refresh_lists(job)
            if host != "local":
                list_file, pool = job["sync"]
                self.push(host, list_file, str(Path(list_file).parent))
                self.push(host, pool, str(Path(pool).parent), exclude="--exclude '*scores*.jsonl'")
        if job["kind"] == "score":
            self.push(host, job["pool"], str(Path(job["pool"]).parent), exclude="--exclude '*scores*.jsonl'")

    def launch(self, name, worker):
        host, gpu = worker
        job = self.jobs[name]
        self.sync_inputs(job, host)
        script = QUEUE / "jobs" / f"{name}.sh"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(f"mkdir -p queue/status queue/logs\nrm -f queue/status/{name}\n"
                          f"CUDA_VISIBLE_DEVICES={gpu} bash -c \"{self.command(name, host)}\" > queue/logs/{name}.log 2>&1\n"
                          f"echo $? > queue/status/{name}\n")
        if host == "local":
            subprocess.Popen(f"cd {ROOT} && setsid nohup bash queue/jobs/{name}.sh > /dev/null 2>&1 < /dev/null &", shell=True,
                             stdin=subprocess.DEVNULL)
        else:
            self.push(host, rel(script), "queue/jobs")
            sh(f"timeout 15 ssh -n {host} 'cd {self.remote_dir} && setsid nohup bash queue/jobs/{name}.sh > /dev/null 2>&1 < /dev/null &'",
               check=False)
        self.state[name] = "running"
        self.busy[worker] = name
        log("launch", name, "on", host, gpu)

    def exit_code(self, host, name):
        if host == "local":
            p = QUEUE / "status" / name
            return p.read_text().strip() if p.exists() else None
        out = self.ssh(host, f"cat {self.remote_dir}/queue/status/{name} 2>/dev/null", check=False, timeout=30).strip()
        return out or None

    def fetch_outputs(self, job, name, host):
        self.pull(host, f"queue/logs/{name}.log", "queue/logs")
        if job["kind"] == "gen":
            self.pull(host, job["pool"], str(Path(job["pool"]).parent))
        if job["kind"] == "score":
            self.pull(host, job["out"], job["pool"])
        if job["kind"] == "det":
            out = job["cmd"].split("--out ")[1].split()[0]
            self.pull(host, out, str(Path(out).parent))
            self.pull(host, f"{out[:-5]}.preds.npz", str(Path(out).parent))

    def finish(self, name, worker, code):
        host = worker[0]
        job = self.jobs[name]
        self.busy[worker] = None
        if code != "0":
            self.state[name] = "failed"
            if host != "local":
                self.pull(host, f"queue/logs/{name}.log", "queue/logs", check=False)
            log("FAILED", name, "on", host, "code", code)
            return
        if host != "local":
            self.fetch_outputs(job, name, host)
        if job["kind"] == "filter" and "n" in job:
            ds = DATASETS[job["ds"]]
            write_lists(ratio_lists(ds, ds.synth_dir / f"n{job['n']}_s{job['s']}", job["n"], job["s"]), ds.lists_dir)
        self.state[name] = "done"
        log("done", name, "on", host)

    def ready_jobs(self):
        ready = [k for k, v in self.state.items() if v == "pending" and all(self.state[d] == "done" for d in self.jobs[k]["deps"])]
        return sorted(ready, key=lambda k: (self.jobs[k]["prio"], k))

    def step(self):
        for worker, name in list(self.busy.items()):
            if name:
                code = self.exit_code(worker[0], name)
                if code is not None:
                    self.finish(name, worker, code)
        for k, j in self.jobs.items():
            if j["kind"] == "file" and self.state[k] == "pending" and (ROOT / j["path"]).exists():
                self.state[k] = "done"
                log("done", k)
        ready = self.ready_jobs()
        for worker in self.workers:
            if self.busy[worker]:
                continue
            for k in ready:
                if self.fits(self.jobs[k], worker):
                    try:
                        self.launch(k, worker)
                    except Exception as e:
                        log("launch error", k, worker, str(e)[:500])
                        self.state[k] = "failed"
                    ready.remove(k)
                    break
        self.save()

    def finished(self):
        left = [k for k, v in self.state.items() if v in ("pending", "running")]
        blocked = [k for k in left if self.state[k] == "pending" and any(self.state[d] == "failed" for d in self.jobs[k]["deps"])]
        return len(left) == len(blocked)

    def loop(self):
        while True:
            self.step()
            if self.finished():
                log("finished", sum(v == "done" for v in self.state.values()), "done",
                    [k for k, v in self.state.items() if v == "failed"], "failed")
                return
            time.sleep(POLL_SECONDS)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hosts", type=Path, default=ROOT / "tools/hosts.json", help="hosts file (see tools/hosts.example.json)")
    ap.add_argument("action", choices=["list", "run"], help="list: count jobs by state; run: schedule until everything is done")
    return ap.parse_args()


def main():
    a = parse_args()
    runner = Runner(json.loads(a.hosts.read_text()))
    if a.action == "list":
        print(Counter((j["ds"], j["kind"], runner.state[k]) for k, j in runner.jobs.items()))
        print(len(runner.jobs))
    else:
        runner.loop()


if __name__ == "__main__":
    main()
