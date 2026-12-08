"""Maintain the local course acceptance ledger."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

PATH = Path(__file__).with_name("progress.csv")
ROADMAP = PATH.with_name("roadmap.csv")
FIELDS = ("day", "status", "minutes", "evidence")
STATES = ("TODO", "IN_PROGRESS", "PARTIAL", "BLOCKED", "DONE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("show")
    edit = commands.add_parser("set")
    edit.add_argument("day", type=int)
    edit.add_argument("status", choices=STATES)
    edit.add_argument("--minutes", type=int)
    edit.add_argument("--evidence")
    edit.add_argument("--confirmed", action="store_true", help="学员已确认通过验收")
    args = parser.parse_args()

    if PATH.exists():
        with PATH.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = reader.fieldnames
    else:
        with ROADMAP.open(newline="", encoding="utf-8") as handle:
            rows = [
                dict(day=row["day"], status="TODO", minutes="0", evidence="")
                for row in csv.DictReader(handle)
            ]
        fields = FIELDS

    if args.command == "set":
        row = next((row for row in rows if int(row["day"]) == args.day), None)
        if row is None:
            edit.error("天数须为 1–112")
        if args.minutes is not None and args.minutes < 0:
            edit.error("分钟数须为非负整数")
        evidence = row["evidence"] if args.evidence is None else args.evidence.strip()
        if args.status == "DONE" and (not args.confirmed or not evidence):
            edit.error("DONE 需要学员验收确认（--confirmed）和证据（--evidence）")

        row.update(status=args.status, evidence=evidence)
        if args.minutes is not None:
            row["minutes"] = str(args.minutes)
        with NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                dir=PATH.parent, delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, PATH)

    for status in STATES:
        print(f"{status:12} {sum(row['status'] == status for row in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
