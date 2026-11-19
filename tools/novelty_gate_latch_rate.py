
import argparse
import re
from collections import defaultdict

ROBOT = re.compile(r"robot=(\d+)")
STEP = re.compile(r"step=(\d+)")


def parse(path):
    episode = 0
    first_active = {}
    ever_pending = set()
    seen = set()
    for line in open(path, errors="ignore"):
        if "[episode-seed]" in line:
            episode += 1
            seen.clear()
            continue
        if "[novelty-gate]" not in line:
            continue
        msg = line.split("INFO ", 1)[-1].strip()
        if msg in seen:
            continue
        seen.add(msg)
        robot, step = ROBOT.search(msg), STEP.search(msg)
        if not (robot and step):
            continue
        if "state=active" in msg:
            first_active.setdefault((episode, robot.group(1)), int(step.group(1)))
        else:
            ever_pending.add(episode)
    return episode, first_active, ever_pending


def report(path):
    episodes, first_active, ever_pending = parse(path)
    if not episodes:
        print(f"{path}: no [episode-seed] markers found")
        return
    latched_episodes = defaultdict(set)
    for (episode, robot) in first_active:
        latched_episodes[episode].add(robot)
    both = sum(1 for robots in latched_episodes.values() if len(robots) > 1)
    steps = sorted(first_active.values())
    n = len(steps)

    print(f"=== {path} ({episodes} episodes) ===")
    print(f"  robot-episodes latched    : {n}/{episodes * 2} ({100 * n / (episodes * 2):.1f}%)")
    print(f"  episodes >=1 robot latched: {len(latched_episodes)}/{episodes} "
          f"({100 * len(latched_episodes) / episodes:.1f}%)   both robots: {both}")
    print(f"  episodes never pending    : {episodes - len(ever_pending)}/{episodes}")
    if n:
        pct = lambda p: steps[min(n - 1, int(n * p))]
        print(f"  latch step: min={steps[0]} p25={pct(.25)} median={pct(.5)} "
              f"p75={pct(.75)} max={steps[-1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="eval console log(s)")
    for log in parser.parse_args().logs:
        report(log)
