"""Appendix H.1 (street-knowing user, twin2addr condition): the only two conversations naming the other customer's
street come from task 112 (Nova 2 Lite and gpt-oss-20b), where both wrote a made-up address on Broadway (123 Broadway),
the second customer's street (509 Broadway); neither completed.

  python text_checks/street_control.py [--work $WTA_WORK] [--tau-root $WTA_TAU_BENCH]
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "taucollide"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WTA_WORK", "data/work"))
    ap.add_argument("--tau-root", default=os.environ.get("WTA_TAU_BENCH", "data/tau-bench"))
    a = ap.parse_args()
    if not Path(a.tau_root).exists():
        raise SystemExit(f"tau-bench checkout not found: {a.tau_root} (check WTA_TAU_BENCH)")
    os.environ["WTA_WORK"] = a.work

    import b_addr_2026_10_15 as BA  # noqa: E402
    import place_2026_10_16 as P  # noqa: E402
    import run_tau  # noqa: E402

    load_data = run_tau.load_tau(a.tau_root)[0]
    users = load_data()["users"]
    recs = P.load(users, load_data)
    xs = [x for x in recs if x["cond"] == "twin2addr" and x["group"] == "main"]
    if not xs:
        raise SystemExit(f"no main twin2addr rollouts found under {a.work}")
    said = [x for x in xs if x["street_said"]]
    print("twin2addr n", len(xs), "eligible", sum(x["street_eligible"] for x in xs), "said", len(said))
    for x in said:
        print({k: x[k] for k in ("agent", "task", "customer", "completed", "wrong", "disc", "lookup_twin", "first_obs")})

    stems = dict(BA.MAIN)
    first_mentions = []
    street_word = None
    for x in said:
        label, task = x["agent"], x["task"]
        stem = stems[label]
        files = [P.RES / f"place-{stem}.jsonl", P.RES / f"place-{stem}-h2.jsonl"]
        by = P.first_rows(files, {"twin2addr"})
        r = next((row for row in by["twin2addr"] if row["task"] == task), None)
        if r is None:
            raise SystemExit(f"missing twin2addr row for {label} task {task}")
        street = BA.twin_street(r, load_data)
        name = street.partition(" ")[2].lower()
        street_word = street_word or name
        print(label, "twin street:", street, "| own:", sorted(BA.own_streets(r["user_id"], load_data)))
        for m in r["log"]:
            c = str(m.get("content", ""))
            if name in c.lower():
                print("  ROLE", m.get("role"), ":", c[:400].replace("\n", " "))
        m0 = next(m for m in r["log"] if name in str(m.get("content", "")).lower())
        first_mentions.append((label, m0["role"], m0.get("tool"), str(m0.get("content"))[:240].replace("\n", " ")))
    if first_mentions:
        print(f"---- first mention of {street_word} per run")
        for label, role, tool, snippet in first_mentions:
            print(label, role, tool, snippet)


if __name__ == "__main__":
    main()
