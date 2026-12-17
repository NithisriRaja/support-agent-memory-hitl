"""Command line. Every command is its own process; state is read back from disk."""

import argparse
import os
import sys

from dotenv import load_dotenv

from .ledger import money
from .llm import llm_from_env
from .service import SupportService


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m support_agent")
    parser.add_argument("--data", default="data", help="folder for saved state (default: data)")
    commands = parser.add_subparsers(dest="command", required=True)

    chat = commands.add_parser("chat", help="send one customer message")
    chat.add_argument("--customer", required=True)
    chat.add_argument("--thread", required=True)
    chat.add_argument("message")
    commands.add_parser("pending", help="list refunds waiting for approval")
    for name in ("approve", "reject"):
        decide = commands.add_parser(name, help=f"{name} a waiting refund")
        decide.add_argument("thread")
        decide.add_argument("--by", required=True, help="reviewer's name")
        decide.add_argument("--note", default="")
    commands.add_parser("refunds", help="list refunds actually issued")
    serve = commands.add_parser("serve", help="open the chat page in your browser")
    serve.add_argument("--port", type=int, default=8765)
    recover = commands.add_parser("recover", help="continue a run that crashed")
    recover.add_argument("thread")
    args = parser.parse_args()

    load_dotenv()
    try:
        llm = llm_from_env()
        with SupportService(args.data, llm) as service:
            print(f"[process {os.getpid()} | understanding: {llm.name}]", flush=True)
            run(args, service)
    except (LookupError, PermissionError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


def run(args: argparse.Namespace, service: SupportService) -> None:
    if args.command == "serve":
        from .web import serve

        serve(service, args.port)
    elif args.command == "chat":
        print("Agent:", service.send(args.customer, args.thread, args.message)["reply"])
    elif args.command in ("approve", "reject"):
        print("Agent:", service.decide(args.thread, args.command, args.by, args.note)["reply"])
    elif args.command == "recover":
        print("Agent:", service.recover(args.thread)["reply"])
    elif args.command == "pending":
        waiting = service.pending()
        for p in waiting:
            print(
                f"{p['thread_id']}: {money(p['amount_cents'])} for {p['order_id']} "
                f"({p['item']}), customer {p['customer_id']}"
            )
            print(f"  Customer said: {p['customer_message']}")
            for fact in p["customer_memory"]:
                print(f"  Memory: {fact}")
        if not waiting:
            print("No refunds waiting.")
    else:
        refunds = service.ledger.refunds()
        for r in refunds:
            print(
                f"{r['refund_id']}: {money(r['amount_cents'])} on {r['order_id']}, "
                f"approved by {r['approved_by']}"
            )
        if not refunds:
            print("No refunds issued.")


if __name__ == "__main__":
    raise SystemExit(main())
